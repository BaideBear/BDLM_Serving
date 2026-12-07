"""Serial native GPU0 matrix after an existing BS8 guard; no GPU4 operations.

Only mixedq_run.sh 0 BS formal UNIQUE_LABEL native may launch GPU work.
Guard exit and a verified, exclusive, advancing holder are required between
runs. Foreign compute stops the queue without killing any process. OOM is
recorded once and skipped, never retried. audit_speed runs with CUDA hidden.
This controller does not modify serving code, native v4 configuration or inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .native_handoff import HOLDER


class QueueStopped(RuntimeError):
    pass


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    started: int


def process(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None
    fields = text[text.rfind(")") + 2:].split()
    if fields[0] == "Z":
        return None
    return Process(pid, int(fields[1]), int(fields[19]))


def descendant(pid, guard):
    seen = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        row = process(pid)
        if row is None:
            return False
        if row.pid == guard.pid:
            return row.started == guard.started
        pid = row.parent
    return False


def checked(argv, *, env=None, timeout=30):
    return subprocess.check_output(argv, text=True, env=env, timeout=timeout).strip()


def clean_env():
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}


def gpu_pids():
    raw = checked(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                   "--format=csv,noheader,nounits"])
    return tuple(int(x) for x in raw.splitlines() if x.strip())


def holder_snapshot(uuid):
    raw = json.loads(checked([HOLDER, "status", "0"], env=clean_env()))
    row, = raw
    h, instance = row.get("heartbeat") or {}, row.get("instance") or {}
    if (not row.get("running") or row.get("phase") != "running" or
            h.get("phase") != "running" or h.get("pid") != row.get("pid") or
            h.get("gpu_uuid") != uuid or instance.get("gpu_uuid") != uuid or
            not 0 <= time.time() - h.get("updated_at", 0) <= 15 or
            gpu_pids() != (row["pid"],)):
        return None
    return row


def registered_holder_pid(uuid):
    """Recognize an authentic holder during startup without declaring ready."""
    raw = json.loads(checked([HOLDER, "status", "0"], env=clean_env()))
    row, = raw
    instance = row.get("instance") or {}
    pid = instance.get("pid")
    live = process(pid) if isinstance(pid, int) else None
    if (live is None or instance.get("gpu") != 0 or instance.get("gpu_uuid") != uuid or
            instance.get("uid") != os.getuid() or instance.get("start_ticks") != live.started or
            row.get("pid") not in (None, pid)):
        return None
    return pid


def check_compute(observed, guard, uuid):
    """Never erase an observed foreign PID with a newer, clean GPU sample."""
    foreign = tuple(pid for pid in observed if guard is None or not descendant(pid, guard))
    if not foreign:
        return
    if len(foreign) == 1 and registered_holder_pid(uuid) == foreign[0]:
        return
    raise QueueStopped(f"GPU0 third-party compute detected: {observed}; queue stopped")


def wrapper_runtime(repo):
    """Read the existing wrapper's simple root bindings without executing it."""
    text = (repo / "experiments/gemma-serving/mixedq_run.sh").read_text()
    roots = re.findall(r"^r=([^\s]+)$", text, re.MULTILINE)
    destinations = re.findall(r"^d=([^\s]+)$", text, re.MULTILINE)
    if len(roots) != 1 or len(destinations) != 1 or "$" in roots[0]:
        raise QueueStopped("cannot verify wrapper runtime root")
    destination = destinations[0].replace("${r}", roots[0]).replace("$r", roots[0])
    if "$" in destination:
        raise QueueStopped("unresolved wrapper runtime root")
    return Path(destination).resolve()


def validate_guard(pid, run):
    row = process(pid)
    if row is None:
        return None
    environment = dict(
        field.split(b"=", 1) for field in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        if b"=" in field)
    command = Path(f"/proc/{pid}/cmdline").read_bytes()
    if (environment.get(b"GPU") != b"0" or
            environment.get(b"RESULT_DIR") != os.fsencode(run) or
            environment.get(b"MIXEDQ_ENTRY") != b"experiments.gemma-serving.native_cli" or
            b"mixedq_h800_screen.sh" not in command):
        raise QueueStopped("existing PID is not the authorized native GPU0 guard")
    return row


def wait_for_handoff(guard, uuid, *, poll=10):
    while guard is not None and process(guard.pid) == guard:
        pids = gpu_pids()
        # A restored holder may appear just before the guard exits.
        check_compute(pids, guard, uuid)
        time.sleep(poll)
    first = holder_snapshot(uuid)
    if first is None:
        raise QueueStopped(f"guard exited without an exclusive verified GPU0 holder: {gpu_pids()}")
    for _ in range(10):
        time.sleep(0.5)
        second = holder_snapshot(uuid)
        if second is None or second["pid"] != first["pid"]:
            raise QueueStopped("GPU0 holder changed or another process appeared")
        if second["heartbeat"]["iterations"] > first["heartbeat"]["iterations"]:
            return dict(physical_gpu=0, pid=second["pid"], uuid=uuid,
                        iterations=second["heartbeat"]["iterations"], verified_at=time.time())
    raise QueueStopped("GPU0 holder heartbeat did not advance")


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def previous_oom(root, bs):
    pattern = re.compile(rf"(?:bs|fifo)-?{bs}(?:-|_|$)")
    for run in sorted(root.iterdir()):
        if "native" not in run.name or not pattern.search(run.name) or not run.is_dir():
            continue
        for path in (run / "fifo/failure.json", run / "failure.json"):
            if path.exists() and json.loads(path.read_text()).get("status") in ("oom", "oom_excluded"):
                return path
    return None


def run_command(bs, label):
    if bs not in (16, 32, 4, 2) or not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError("matrix only permits BS16,32,4,2 with a unique label")
    return ["bash", "experiments/gemma-serving/mixedq_run.sh", "0", str(bs),
            "formal", label, "native"]


def audit_run(args, bs, run):
    failure = run / "fifo/failure.json"
    if failure.exists():
        data = json.loads(failure.read_text())
        return dict(batch_size=bs, run=run.name, status=data["status"],
                    stage=data["stage"], performance_metrics=None,
                    failure_sha256=sha256(failure.read_bytes()).hexdigest())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-m", "experiments.gemma-serving.audit_speed", "native",
               str(bs), str(run), str(args.corpus), str(args.checkpoint)]
    completed = subprocess.run(command, env=env, cwd=args.repo, capture_output=True,
                               text=True, timeout=180)
    (run / "native-audit.stderr.log").write_text(completed.stderr)
    if completed.returncode:
        raise QueueStopped(f"audit_speed rejected {run.name}: {completed.stderr[-1000:]}")
    data = json.loads(completed.stdout)
    if data.get("method") != "native" or data.get("batch_size") != bs:
        raise QueueStopped("audit returned a different method or batch size")
    write_json(run / "native-audit.json", data)
    return dict(data, status="measured", audit_speed_source_sha256=sha256(
        (args.repo / "experiments/gemma-serving/audit_speed.py").read_bytes()).hexdigest())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--initial-guard", type=int, required=True)
    p.add_argument("--initial-label", default="gm-native-fifo-bs8-formal-v1")
    p.add_argument("--label-suffix", default="formal-v1")
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args(argv)
    args.repo, args.runtime = args.repo.resolve(), args.runtime.resolve()
    args.receipt.mkdir(parents=True, exist_ok=False)
    state = dict(status="waiting_bs8_guard", physical_gpu=0, memory_mode="v4",
                 order=[16, 32, 4, 2], no_retries=True, runs=[])
    lock = (args.runtime / "native-matrix-gpu0.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(args.receipt / "matrix.json", state)
        if args.runtime != wrapper_runtime(args.repo):
            raise QueueStopped("configured runtime differs from mixedq_run.sh; refusing GPU work")
        actual_uuid = checked(["nvidia-smi", "-i", "0", "--query-gpu=uuid",
                               "--format=csv,noheader"])
        if actual_uuid != args.gpu_uuid:
            raise QueueStopped("physical GPU0 UUID differs from the authorized device")
        initial = args.runtime / args.initial_label
        guard = validate_guard(args.initial_guard, initial)
        state["holder"] = wait_for_handoff(guard, args.gpu_uuid)
        state["runs"].append(audit_run(args, 8, initial))
        write_json(args.receipt / "matrix.json", state)
        for bs in state["order"]:
            prior = previous_oom(args.runtime, bs)
            if prior is not None:
                state["runs"].append(dict(batch_size=bs, status="prior_oom_not_retried",
                                          run=prior.parent.parent.name, performance_metrics=None))
                write_json(args.receipt / "matrix.json", state)
                continue
            label = f"gm-native-fifo-bs{bs}-{args.label_suffix}"
            command = run_command(bs, label)
            run = args.runtime / label
            if run.exists():
                raise QueueStopped(f"run label already exists; refusing retry: {label}")
            state["holder"] = wait_for_handoff(None, args.gpu_uuid)
            state.update(status="running", active_batch_size=bs, command=command)
            write_json(args.receipt / "matrix.json", state)
            with (args.receipt / f"bs{bs}-guard.log").open("x") as log:
                child = subprocess.Popen(command, cwd=args.repo, stdout=log,
                                         stderr=subprocess.STDOUT, env=dict(os.environ))
                state["guard_pid"] = child.pid
                write_json(args.receipt / "matrix.json", state)
                # Popen may precede shell exec/env export. This is our own
                # process; its PID/start ticks establish descendant ownership.
                guard = process(child.pid)
                while child.poll() is None:
                    pids = gpu_pids()
                    check_compute(pids, guard, args.gpu_uuid)
                    time.sleep(10)
                code = child.returncode
            state["holder"] = wait_for_handoff(None, args.gpu_uuid)
            record = audit_run(args, bs, run)
            record["guard_exit_code"] = code
            state["runs"].append(record)
            write_json(args.receipt / "matrix.json", state)
            if code and record["status"] not in ("oom", "oom_excluded"):
                raise QueueStopped(f"non-OOM BS{bs} failure; no retry")
        state.update(status="complete", active_batch_size=None, guard_pid=None)
        write_json(args.receipt / "matrix.json", state)
        return 0
    except (QueueStopped, BlockingIOError) as exc:
        state.update(status="stopped_waiting", reason=str(exc), performance_metrics=None)
        write_json(args.receipt / "matrix.json", state)
        print(str(exc), flush=True)
        return 20
    except Exception as exc:
        state.update(status="controller_failed", reason=repr(exc), performance_metrics=None)
        write_json(args.receipt / "matrix.json", state)
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
