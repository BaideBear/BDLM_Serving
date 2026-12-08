"""Launch one SDAR atlas/Optimus job under the registered n164 holder lease."""
import argparse
import fcntl
import importlib
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
HOLDER = Path("/data1/project_data/gx-megrez-20261122/gpu-holders")
HOLDER_PY = "/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python"
UUID = {0: "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb", 4: "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"}
ENTRIES = {
    "atlas": "atlas_sampler",
    "sglang-atlas": "sglang_atlas",
    "stock-w2": "sglang_stock_w2",
    "mixedq-fifo": "mixedq_cli",
    "optimus": "optimus_sdar_fifo",
    "optimus-fifo": "optimus_sdar_fifo",
    "native-smoke": "native_sdar_sglang",
    "native-fifo": "native_sdar_sglang",
}


def scoped_compute_pids(uuid):
    """Fail closed if the selected GPU's process roster cannot be observed."""
    if uuid not in UUID.values():
        raise ValueError("unknown SDAR GPU UUID")
    command = [
        "nvidia-smi", "-i", uuid,
        "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ]
    for attempt in range(2):
        try:
            text = subprocess.check_output(command, text=True, timeout=30)
            break
        except subprocess.TimeoutExpired:
            if attempt == 1:
                raise
    pids = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 2 or fields[0] != uuid or not fields[1].isdigit():
            raise ValueError(f"invalid GPU process roster for {uuid}")
        pids.append(int(fields[1]))
    return pids


def verify_device(gpu, *, torch_module=None, holder=HOLDER):
    uuid = UUID.get(gpu)
    if not uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("SDAR requires the physical GPU UUID selected by its holder guard")
    fd = int(os.environ.get("SDAR_HOLDER_FD", "-1"))
    path = holder / "state" / f"gpu-{gpu}.lock"
    if fd < 0 or not os.path.samestat(os.fstat(fd), path.stat()):
        raise ValueError("SDAR child did not inherit the registered holder lease")
    with path.open("a") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("SDAR holder lease was not locked before child startup")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch = torch_module or importlib.import_module("torch")
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") != uuid[4:].lower():
        raise ValueError("CUDA runtime device does not match the holder UUID")
    return uuid


def child_args(kind, gpu, run, args):
    protected = {"--gpu", "--device", "--allow-gpu", "--output", "--mode"}
    if any(arg == "--" or any(option.startswith(arg.split("=")[0]) for option in protected)
           for arg in args if arg.startswith("--")):
        raise ValueError("execution mode, device and output are owned by the guard")
    module = f"experiments.sdar-serving.{ENTRIES[kind]}"
    if kind in ("native-smoke", "native-fifo", "optimus-fifo"):
        mode = {"native-smoke": "smoke", "native-fifo": "fifo", "optimus-fifo": "run"}[kind]
        return ["-B", "-u", "-m", module, *args, "--allow-gpu", "--output",
                str(run / ("optimus.json" if kind == "optimus-fifo" else "native")),
                "--mode", mode, "--gpu", str(gpu)]
    target = run / ("mixedq-fifo" if kind == "mixedq-fifo" else
                    "stock-w2" if kind == "stock-w2" else
                    "atlas" if kind in ("atlas", "sglang-atlas") else "smoke.json")
    return ["-B", "-u", "-m", module, *args, "--allow-gpu", "--output", str(target),
            *(["--mode", "run", "--device", "cuda:0"]
              if kind in ("atlas", "sglang-atlas", "stock-w2", "mixedq-fifo")
              else ["--mode", "smoke", "--gpu", str(gpu)])]


def main(argv=None, *, holder_interval=1.0):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=ENTRIES)
    parser.add_argument("--gpu", type=int, choices=UUID, required=True)
    parser.add_argument("--python", required=True, help="workload interpreter")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--execute", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        parser.error("separate child input arguments with --")
    split = argv.index("--")
    a = parser.parse_args(argv[:split])
    run = a.run_dir.absolute()
    args = child_args(a.kind, a.gpu, run, argv[split+1:])
    if not a.execute or os.path.abspath(sys.executable) != HOLDER_PY or not 30 <= a.timeout <= 86400:
        parser.error("use holder Python with --execute and timeout in 30..86400 seconds")
    if not os.path.isabs(a.python) or not os.access(a.python, os.X_OK):
        parser.error("workload interpreter must be an executable absolute path")
    sys.path.insert(0, str(HERE.parent / "gemma-serving"))
    guard = importlib.import_module("optimus_gemma_smoke_handoff")
    spec = importlib.util.spec_from_file_location("_sdar_holder", HOLDER / "gpu_hold.py")
    holder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holder)
    holder.compute_pids = scoped_compute_pids
    run.mkdir(parents=True, exist_ok=False)
    journal = guard.Journal(run / "handoff.json", dict(kind=a.kind, gpu=a.gpu, uuid=UUID[a.gpu],
                            gpu_started=False, holder_restored=False, restoration_required=False))
    proc, start = None, None
    with (holder.STATE / f"gpu-{a.gpu}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard.enable_subreaper()
        tx = guard.Handoff(holder, a.gpu, UUID[a.gpu], journal, interval=holder_interval)

        def interrupt(sig, _frame):
            raise InterruptedError(f"guard received signal {sig}")

        def work():
            nonlocal proc, start
            if holder.compute_pids(UUID[a.gpu]):
                raise RuntimeError("GPU acquired by another process")
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=UUID[a.gpu],
                       SDAR_HOLDER_FD=str(lock.fileno()), SDAR_PHYSICAL_GPU=str(a.gpu),
                       HF_HUB_OFFLINE="1")
            start = guard.process_info(os.getpid())["start"]
            with (run / "run.log").open("x") as log:
                proc = subprocess.Popen([a.python, *args], env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True, pass_fds=(lock.fileno(),))
                journal.update(gpu_started=True, pid=proc.pid, command=proc.args)
                previous, deadline = {}, time.monotonic() + a.timeout
                while proc.poll() is None:
                    foreign, previous = guard.foreign_compute(holder, UUID[a.gpu], proc, start, previous)
                    if foreign or time.monotonic() >= deadline:
                        raise RuntimeError(f"foreign GPU processes {sorted(foreign)} or timeout")
                    time.sleep(1)
                journal["exit_code"] = proc.returncode
                if proc.returncode:
                    raise RuntimeError(f"{a.kind} child exited {proc.returncode}")

        signals = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            guard.atomic_run(tx, work, lambda: guard.stop_child(proc, start),
                             lambda: guard.assert_quiescent(proc, start, journal))
        except BaseException as exc:
            journal.update(ok=False, error=str(exc))
            raise
        finally:
            for s, handler in signals.items():
                signal.signal(s, handler)
        journal["ok"] = True


if __name__ == "__main__":
    main()
