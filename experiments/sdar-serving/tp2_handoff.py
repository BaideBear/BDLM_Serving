"""Launch one workload on both n164 NVLink GPUs (0 and 4) under the registered holder lease.

This is the two-card counterpart of ``gpu_handoff``. Both per-GPU holder locks are held for
the whole transaction, so neither holder can be stopped or started by another client while
the workload owns the cards. The workload sees exactly ``GPU 0 UUID, GPU 4 UUID`` in
``CUDA_VISIBLE_DEVICES`` and inherits both lease descriptors. Restoration of both holders
takes priority over the outcome of the workload: a failure on one card never skips the other.
"""
import argparse
from contextlib import ExitStack
import fcntl
import importlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
GPUS = (0, 4)


def modules():
    """The single-card handoff module, its guard and the live holder API."""
    sys.path.insert(0, str(HERE.parent / "gemma-serving"))
    handoff = importlib.import_module("experiments.sdar-serving.gpu_handoff")
    guard = importlib.import_module("optimus_gemma_smoke_handoff")
    return guard, handoff


def holder_module(handoff):
    spec = importlib.util.spec_from_file_location("_sdar_tp2_holder", handoff.HOLDER / "gpu_hold.py")
    holder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(holder)
    return holder


def verify_devices(gpus=GPUS, *, torch_module=None):
    """Fail closed unless this process inherited both leases and sees exactly the two GPUs."""
    _, handoff = modules()
    if tuple(gpus) != GPUS:
        raise ValueError("the two-card lease covers physical GPUs 0 and 4 only")
    # Physical indices ("0,4") let SGLang's NVLink custom all-reduce resolve the device ids;
    # the UUID list is accepted for single-GPU style launches. Either way the CUDA runtime
    # below must report exactly the two registered UUIDs in this order.
    named = ",".join(handoff.UUID[gpu] for gpu in gpus)
    indexed = ",".join(str(gpu) for gpu in gpus)
    allowed = {named, indexed} | {handoff.UUID[gpu] for gpu in gpus} | {str(gpu) for gpu in gpus}
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in allowed:
        raise ValueError("the two-card workload must see physical GPUs 0 and 4 (both or one rank's own)")
    descriptors = [int(value) for value in os.environ.get("SDAR_HOLDER_FDS", "").split(",") if value]
    if len(descriptors) != len(gpus) or len(set(descriptors)) != len(descriptors) or min(descriptors) < 0:
        raise ValueError("the two-card workload did not inherit one holder lease per GPU")
    for gpu, descriptor in zip(gpus, descriptors):
        path = handoff.HOLDER / "state" / f"gpu-{gpu}.lock"
        if not os.path.samestat(os.fstat(descriptor), path.stat()):
            raise ValueError(f"lease descriptor for GPU {gpu} is not the registered holder lock")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch = torch_module or importlib.import_module("torch")
    count = torch.cuda.device_count()
    registered = [handoff.UUID[gpu][4:].lower() for gpu in gpus]
    seen = [str(torch.cuda.get_device_properties(i).uuid).lower().removeprefix("gpu-") for i in range(count)]
    if count == len(gpus):
        # The launching process (native engine, guard) sees the whole pair in order.
        if seen != registered:
            raise ValueError("CUDA devices are not the registered GPU 0 and GPU 4 in order")
    elif count == 1:
        # A tensor parallel rank process sees only its own card, which must be one of the pair.
        if seen[0] not in registered:
            raise ValueError("this rank's CUDA device is not one of the registered pair")
    else:
        raise ValueError(f"the two-card workload sees {count} CUDA devices")
    return tuple(handoff.UUID[gpu] for gpu in gpus)


class _Section(dict):
    """One GPU's part of the shared recovery journal."""

    def __init__(self, parent, gpu):
        # The section is the very dict stored in the parent, so saving the parent saves it.
        super().__init__()
        parent.setdefault("holders", {})[str(gpu)] = self
        self._parent = parent

    def save(self):
        self._parent.save()

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.save()

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        self.save()


class HandoffPair:
    """Acquire both holders in index order and restore both, whatever happened in between."""

    def __init__(self, holder, journal):
        guard, handoff = modules()
        self.parts = [guard.Handoff(holder, gpu, handoff.UUID[gpu], _Section(journal, gpu))
                      for gpu in GPUS]

    def _wait_ready(self, part, timeout=90.0):
        """A holder that was restored seconds ago may need a moment before its loop advances."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                part.verify_progress()
                return
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1.5)

    def acquire(self):
        originals = [self._wait_ready(part) for part in self.parts]
        for part, original in zip(self.parts, originals, strict=True):
            # _wait_ready just proved forward progress; do not immediately
            # demand a second heartbeat interval before stopping the holder.
            part.acquire(original)

    def restore(self):
        errors = []
        for part in self.parts:
            try:
                part.restore()
            except Exception as error:  # the other card must still be restored
                errors.append(f"GPU {part.gpu}: {error}")
        if errors:
            raise RuntimeError(f"holder restoration failed: {errors}")


def main(argv=None):
    guard, handoff = modules()
    holder = holder_module(handoff)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, help="workload interpreter")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--execute", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        parser.error("separate the workload command with --")
    split = argv.index("--")
    a = parser.parse_args(argv[:split])
    command = argv[split + 1:]
    run = a.run_dir.absolute()
    if (not a.execute or os.path.abspath(sys.executable) != os.path.abspath(handoff.HOLDER_PY)
            or not 30 <= a.timeout <= 86400):
        parser.error("use holder Python with --execute and timeout in 30..86400 seconds")
    if not command or not os.path.isabs(a.python) or not os.access(a.python, os.X_OK):
        parser.error("give an executable absolute workload interpreter and a command")
    holder.compute_pids = handoff.scoped_compute_pids
    run.mkdir(parents=True, exist_ok=False)
    uuids = [handoff.UUID[gpu] for gpu in GPUS]
    journal = guard.Journal(run / "handoff.json", dict(
        schema="sdar-tp2-handoff-v1", gpus=list(GPUS), uuids=uuids, gpu_started=False,
        holder_restored=False, restoration_required=False, workload_command=command))
    proc, start = None, None
    code = 1
    with ExitStack() as stack:
        locks = [stack.enter_context((holder.STATE / f"gpu-{gpu}.lock").open("a")) for gpu in GPUS]
        for lock in locks:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard.enable_subreaper()
        pair = HandoffPair(holder, journal)

        def interrupt(sig, _frame):
            raise InterruptedError(f"guard received signal {sig}")

        def work():
            nonlocal proc, start
            for gpu in GPUS:
                if holder.compute_pids(handoff.UUID[gpu]):
                    raise RuntimeError(f"GPU {gpu} acquired by another process")
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       CUDA_VISIBLE_DEVICES=",".join(str(gpu) for gpu in GPUS),
                       MIXEDQ_TP_DEVICES=",".join(uuids), MIXEDQ_TP_VISIBLE=",".join(str(gpu) for gpu in GPUS),
                       SDAR_HOLDER_FDS=",".join(str(lock.fileno()) for lock in locks),
                       SDAR_PHYSICAL_GPUS=",".join(str(gpu) for gpu in GPUS), HF_HUB_OFFLINE="1")
            start = guard.process_info(os.getpid())["start"]
            with (run / "run.log").open("x") as log:
                proc = subprocess.Popen([a.python, *command], env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True,
                                        pass_fds=tuple(lock.fileno() for lock in locks))
                journal.update(gpu_started=True, pid=proc.pid, command=proc.args)
                previous = {gpu: {} for gpu in GPUS}
                deadline = time.monotonic() + a.timeout
                while proc.poll() is None:
                    for gpu in GPUS:
                        foreign, previous[gpu] = guard.foreign_compute(
                            holder, handoff.UUID[gpu], proc, start, previous[gpu])
                        if foreign:
                            raise RuntimeError(f"foreign GPU processes {sorted(foreign)} on GPU {gpu}")
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(proc.args, a.timeout)
                    time.sleep(1)
                journal["exit_code"] = proc.returncode
                if proc.returncode:
                    raise RuntimeError(f"two-card workload exited {proc.returncode}")

        signals = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            guard.atomic_run(pair, work, lambda: guard.stop_child(proc, start),
                             lambda: guard.assert_quiescent(proc, start, journal))
            journal.update(ok=True)
            code = 0
        except BaseException as error:
            journal.update(ok=False, error=f"{type(error).__name__}: {error}")
        finally:
            # The outcome of the transaction is read back from the two holder sections.
            sections = journal.get("holders", {})
            pending = [gpu for gpu in GPUS if sections.get(str(gpu), {}).get("restoration_required")]
            restored = [gpu for gpu in GPUS if sections.get(str(gpu), {}).get("holder_restored")]
            journal.update(restoration_required=bool(pending), holder_restored=restored == list(GPUS))
            if code:
                code = 92 if pending else 1
            for s, handler in signals.items():
                signal.signal(s, handler)
    print(json.dumps(journal, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
