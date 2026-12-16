"""Atomic n164 holder -> qualification smoke or gated formal -> holder handoff.

Default smoke qualifies packed BS2. Formal BS2/4/8/16/32/64 requires a verified
smoke-receipt.json from exactly this release, and never installs a packed probe.
Every invocation requires a new run directory; failures/OOM are never retried.

No GPU operation without --execute. Run with the EXISTING holder's Python.
Uses the holder's real per-GPU flock for the whole transaction, so its CLI
cannot concurrently stop/start that holder. Never kills a foreign process.
SIGINT/TERM/HUP, child failure and timeout all enter restoration. SIGKILL,
machine loss and uncooperative foreign tasks cannot be repaired by a process;
an incomplete journal must be reconciled before a later handoff.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from optimus_gemma_smoke_bootstrap import controlled_env, read_release
from optimus_gemma_smoke_deploy import sha
import optimus_gemma_formal as formal


class Journal(dict):
    """Persist the recovery state before every destructive handoff step."""
    def __init__(self, path, values):
        self.path = Path(path)
        super().__init__(values)
        self.save()

    def save(self):
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self, indent=2) + "\n")
        temp.replace(self.path)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.save()

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        self.save()


def holder_identity(snapshot, gpu, uuid, *, now=None):
    """Validate the real gpu_hold.snapshot schema, not a matching PID string."""
    now = time.time() if now is None else now
    h, instance = snapshot.get("heartbeat") or {}, snapshot.get("instance") or {}
    pid = snapshot.get("pid")
    if not (
        snapshot.get("gpu") == gpu and snapshot.get("running") is True
        and snapshot.get("phase") == h.get("phase") == "running"
        and type(pid) is int and pid > 1 and h.get("pid") == pid
        and instance.get("pid") == pid
        and h.get("gpu_uuid") == instance.get("gpu_uuid") == uuid
        and snapshot.get("gpu_status", {}).get("uuid") == uuid
        and h.get("token") == instance.get("token") and bool(h.get("token"))
        and 0 <= now - h.get("updated_at", 0) <= 15
    ):
        raise RuntimeError("holder UUID/identity/phase/heartbeat mismatch")
    return (pid, instance["start_ticks"], instance["token"])


class Handoff:
    def __init__(self, holder, gpu, uuid, journal, *, interval=1.0):
        self.holder, self.gpu, self.uuid = holder, gpu, uuid
        self.journal, self.interval = journal, interval
        self.original = None

    def sole_holder(self):
        snapshot = self.holder.snapshot(self.gpu)
        identity = holder_identity(snapshot, self.gpu, self.uuid)
        if set(self.holder.compute_pids(self.uuid)) != {identity[0]}:
            raise RuntimeError("external compute process present; holder is not sole owner")
        return snapshot, identity

    def verify_progress(self, expected=None):
        first, first_id = self.sole_holder()
        time.sleep(self.interval)
        second, second_id = self.sole_holder()
        # Compare identities observed while fresh, not the current age of old evidence.
        if first_id != second_id:
            raise RuntimeError("holder identity changed while observing progress")
        if second["heartbeat"]["iterations"] <= first["heartbeat"]["iterations"]:
            raise RuntimeError("holder iterations did not advance")
        if expected:
            for key in ("memory_gib", "duty", "matrix_size"):
                if second["instance"][key] != expected["instance"][key]:
                    raise RuntimeError(f"restored holder changed {key}")
        return second

    def acquire(self, original=None):
        self.original = original if original is not None else self.verify_progress()
        self.journal["initial_holder"] = {
            k: self.original["instance"][k]
            for k in ("pid", "gpu_uuid", "start_ticks", "memory_gib", "duty", "matrix_size")
        }
        # Set BEFORE stop: a partial/failed stop must also run restoration.
        self.journal["restoration_required"] = True
        self.holder.stop(self.gpu, SimpleNamespace(timeout=60, force=False))
        deadline = time.monotonic() + 30
        while self.holder.compute_pids(self.uuid):
            if time.monotonic() >= deadline:
                raise RuntimeError("GPU did not become empty after holder stop")
            time.sleep(.25)
        # Catch a physical-index remap immediately before the child can start.
        if self.holder.query_gpu(self.gpu)["uuid"] != self.uuid:
            raise RuntimeError("physical GPU UUID changed after handoff")
        self.journal["holder_released"] = True

    def restore(self):
        if not self.journal.get("restoration_required"):
            return
        deadline = time.monotonic() + 30
        while True:
            if self.holder.query_gpu(self.gpu)["uuid"] != self.uuid:
                raise RuntimeError("refusing restoration on remapped GPU index")
            pids = set(self.holder.compute_pids(self.uuid))
            snapshot = self.holder.snapshot(self.gpu)
            if not pids:
                break
            if snapshot.get("running") and pids == {snapshot.get("pid")}:
                self.verify_progress(self.original)
                self.journal.update(holder_restored=True, restoration_required=False)
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("restore blocked by remaining processes; none were killed")
            time.sleep(.5)
        old = self.original["instance"]
        args = SimpleNamespace(
            memory_gib=old["memory_gib"], duty=old["duty"],
            matrix_size=old["matrix_size"], timeout=90, force=False,
        )
        last_error = None
        for attempt in range(2):
            try:
                # Do not use 'gpu-hold start' here: its nested flock would
                # deadlock. This is the same native start() under its real lock.
                if self.holder.query_gpu(self.gpu)["uuid"] != self.uuid:
                    raise RuntimeError("refusing restoration on remapped GPU index")
                if not self.holder.compute_pids(self.uuid):
                    self.holder.start(self.gpu, args)
                restored = self.verify_progress(self.original)
                self.journal.update(
                    holder_restored=True, restoration_required=False,
                    restored_holder_pid=restored["pid"],
                    restored_holder_iterations=restored["heartbeat"]["iterations"],
                )
                return
            except Exception as error:
                last_error = error
                self.journal["restore_attempt_errors"] = [
                    *self.journal.get("restore_attempt_errors", []), str(error),
                ]
                # Never retry a start against an occupied device, except to
                # verify a holder which the first start actually established.
                if self.holder.compute_pids(self.uuid):
                    snapshot = self.holder.snapshot(self.gpu)
                    if not snapshot.get("running"):
                        break
        raise RuntimeError(f"holder restoration failed: {last_error}")


def validate_smoke(run_dir):
    run_dir = Path(run_dir).resolve()
    entry = json.loads((run_dir / "smoke-entry.json").read_text())
    output_path = Path(entry["output"]).resolve(strict=True)
    if entry["cli_exit_code"] != 0 or not output_path.is_relative_to(run_dir):
        raise RuntimeError("smoke receipt exit/path mismatch")
    output = json.loads(output_path.read_text())
    packed = json.loads((run_dir / "packed-observation.json").read_text())
    phase = output["phase"]
    requested = output.get("smoke_requests", [])
    finished = phase.get("finished", [])
    n = formal.REFILL_SMOKE_REQUESTS
    if not (
        output.get("status") == "smoke" and output.get("formal_result") is False
        and output.get("batch_size") == 2 and output.get("identity_ok") is True
        and len(set(requested)) == len(requested) == n
        and phase.get("reconciliation", {}).get("ok") is True
        and phase.get("fifo_admission_ok") is True
        and len(finished) == n and set(finished) == set(requested) and not phase.get("runner_errors")
        and phase.get("lifecycle_glue", {}).get("status") == "bound"
        and phase["lifecycle_glue"].get("prefill_events", 0) >= n
        and phase["lifecycle_glue"].get("unmask_events", 0) > 0
    ):
        raise RuntimeError("native smoke identity/prefill/unmask/completion evidence incomplete")
    hooks = phase.get("hooks", {})
    for key in ("batch_tap_errors", "forward_tap_errors", "unmask_errors"):
        if hooks.get(key):
            raise RuntimeError(f"smoke hooks reported {key}")
    if not any(
        w.get("active") == 2 and w.get("physical_forward") == 1 and w.get("decoder_q", 0) > 0
        and w.get("rows_agree") is True for w in phase.get("waves", [])
    ):
        raise RuntimeError("no physical packed BS2 wave in native ledger")
    if not any(
        e.get("requests") == 2 and e["stats"].get("mode") == "packed_varlen"
        and e["stats"].get("batch") == 2
        and e["stats"].get("physical_compute_rows") == sum(e["q_lengths"])
        and e["stats"].get("padded_rows") == 0 for e in packed.get("calls", [])
    ):
        raise RuntimeError("no completed real adapter packed BS2 call observed")
    return {"packed_bs2_verified": True, "formal_result": False,
            "physical_forwards": phase["physical_forwards"]}


def enable_subreaper():
    """Keep orphan smoke workers attached to this private Linux guard."""
    import ctypes
    if sys.platform != "linux":
        raise RuntimeError("GPU handoff requires Linux /proc and pidfd")
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise RuntimeError("cannot enable child subreaper; refusing GPU handoff")


def process_info(pid):
    try:
        path = Path("/proc") / str(pid)
        fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
        return dict(pid=pid, state=fields[0], ppid=int(fields[1]), group=int(fields[2]),
                    session=int(fields[3]), start=int(fields[19]), uid=path.stat().st_uid)
    except (FileNotFoundError, ProcessLookupError):
        return None


def owned_children(child, start):
    processes = [
        process_info(int(p.name)) for p in Path("/proc").iterdir() if p.name.isdigit()
    ]
    processes = {
        row["pid"]: row for row in processes
        if row and row["uid"] == os.getuid() and row["start"] >= start
        and row["pid"] != os.getpid()
    }
    # The guard has no other live subprocess at this point. The subreaper
    # adopts orphan descendants, including workers which call setsid().
    parents = {os.getpid()}
    owned = {}
    while True:
        found = {
            pid: row for pid, row in processes.items()
            if pid not in owned and row["ppid"] in parents
        }
        if not found:
            return owned
        owned.update(found)
        parents.update(found)


def foreign_compute(holder, uuid, child, start, previous):
    """Account for a known child exiting between the driver and /proc reads."""
    def visible_now():
        try:
            return set(holder.compute_pids(uuid))
        except subprocess.TimeoutExpired:
            # A timeout is not a PID list. Require a fresh successful observation.
            return set(holder.compute_pids(uuid))

    visible = visible_now()
    owned = owned_children(child, start)
    unknown = visible - set(owned)
    if unknown:
        # Never whitelist a PID just because it appeared in our tree once.
        # A vanished, known worker must also disappear from the fresh GPU list.
        retired = {pid for pid in unknown if pid in previous and process_info(pid) is None}
        if retired:
            unknown -= retired - visible_now()
    return unknown, owned


def stop_child(child, start=None):
    if child is None and start is None:
        return
    if start is None:
        raise RuntimeError("missing smoke process birth time; refusing unsafe cleanup")
    # start is published BEFORE Popen. A signal may interrupt Popen after
    # fork/exec but before `child = ...` completes; the subreaper/PPID walk
    # must still discover and stop that untracked child.
    for sig, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        deadline = time.monotonic() + seconds
        while True:
            if child is not None:
                child.poll()
            children = owned_children(child, start)
            for pid, before in children.items():
                if before["state"] == "Z":
                    try:
                        os.waitpid(pid, os.WNOHANG)
                    except ChildProcessError:
                        pass
                    continue
                try:
                    fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    continue
                try:
                    after = process_info(pid)
                    if after and (after["start"], after["uid"]) == (before["start"], before["uid"]):
                        signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    pass
                finally:
                    os.close(fd)
            remaining = [v for v in owned_children(child, start).values() if v["state"] != "Z"]
            if not remaining:
                if child is not None:
                    child.poll()
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(.1)
    raise RuntimeError("owned smoke descendants survived SIGKILL; holder restoration must wait")


def assert_quiescent(child, start, journal):
    if child is None and start is None:
        return
    if start is None:
        raise RuntimeError("missing process identity; holder restoration must wait")
    remaining = [v["pid"] for v in owned_children(child, start).values() if v["state"] != "Z"]
    if remaining:
        journal["surviving_owned_pids"] = sorted(remaining)
        raise RuntimeError("owned descendants still alive; holder restoration must wait")


def atomic_run(handoff, work, cleanup, quiescent=None):
    """Restoration takes priority over smoke success, errors, or interrupts."""
    result = None
    try:
        handoff.acquire()
        result = work()
    finally:
        # Restoration must not itself be interrupted by a second Ctrl-C/HUP.
        previous = {}
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, signal.SIG_IGN)
        try:
            try:
                cleanup()
            finally:
                if quiescent is not None:
                    quiescent()
                handoff.restore()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--gpu", type=int, choices=(0, 4), required=True)
    p.add_argument("--expected-uuid", required=True)
    p.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    p.add_argument("--batch-size", type=int, choices=formal.BATCH_SIZES, default=2)
    p.add_argument("--smoke-receipt", type=Path)
    p.add_argument("--timeout-seconds", type=int)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    if a.timeout_seconds is None:
        a.timeout_seconds = 600 if a.mode == "smoke" else 7200
    maximum = 1800 if a.mode == "smoke" else 86400
    if not a.execute or not a.expected_uuid.startswith("GPU-") or not 30 <= a.timeout_seconds <= maximum:
        p.error(f"--execute, an exact GPU UUID, and a 30..{maximum} second timeout are required")
    if a.mode == "smoke" and a.batch_size != 2:
        p.error("qualification smoke requires BS2")
    release = a.release.resolve(strict=True)
    data = read_release(release)
    formal.matching_launcher(release, __file__)
    run_binding = formal.binding(release, a.batch_size, a.mode)
    gate = None
    if a.mode == "formal":
        if a.smoke_receipt is None:
            p.error("--smoke-receipt required for formal")
        # Gate before importing/querying the holder or creating any run files.
        gate = formal.verify_smoke(release, a.smoke_receipt)
    r = data["runtime"]
    if os.path.abspath(sys.executable) != os.path.abspath(r["holder_python"]):
        p.error("run this guard with the configured holder_python")
    # Match the existing gpu-hold wrapper's clean interpreter environment.
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    a.run_dir.mkdir(parents=True, exist_ok=False)
    run_dir = a.run_dir.resolve()
    bootstrap = release / "repo/experiments/gemma-serving/optimus_gemma_smoke_bootstrap.py"
    check_report = run_dir / "deployment.json"
    journal = Journal(run_dir / "handoff.json", {
        "schema": "optimus-gemma-smoke-handoff-v1", "gpu": a.gpu,
        "uuid": a.expected_uuid, "holder_restored": False, "gpu_started": False,
        **run_binding, "smoke_gate": gate,
    })
    child = None
    child_start = None
    lock = None
    rc = 1
    cancellation_seen = False

    def interrupted(sig, _frame):
        nonlocal cancellation_seen
        if cancellation_seen:
            return
        cancellation_seen = True
        raise InterruptedError(f"received signal {sig}")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        with (run_dir / "preflight.log").open("w") as log:
            subprocess.run(
                [r["native_python"], "-B", str(bootstrap), "--release", str(release),
                 "--mode", "check", "--batch-size", str(a.batch_size),
                 "--controlled-child", "--report", str(check_report)],
                env=controlled_env(release), cwd=r["native_root"], stdout=log, stderr=log,
                check=True, timeout=180,
            )
        check_result = json.loads(check_report.read_text())
        if not check_result["deployment_ok"] or not check_result["gpu_smoke_ready"]:
            raise RuntimeError("CPU preflight blocks handoff: " + "; ".join(check_result["blockers"]))
        if sha(r["holder_api"]) != check_result["holder_api_sha256"]:
            raise RuntimeError("holder source changed since preflight")
        read_release(release)
        if (formal.binding(release, a.batch_size, a.mode) != run_binding
                or check_result.get("release_sha256") != run_binding["release_sha256"]
                or check_result.get("batch_size") != a.batch_size):
            raise RuntimeError("release or batch changed during preflight")
        if gate is not None and formal.verify_smoke(release, a.smoke_receipt) != gate:
            raise RuntimeError("smoke evidence changed during preflight")
        spec = importlib.util.spec_from_file_location("_gemma_existing_holder", r["holder_api"])
        holder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(holder)  # stdlib only; native worker is not invoked.
        lock = (holder.STATE / f"gpu-{a.gpu}.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        transaction = Handoff(holder, a.gpu, a.expected_uuid, journal)
        enable_subreaper()

        def work():
            nonlocal child, child_start
            env = controlled_env(release, visible=a.expected_uuid)
            env["OPTIMUS_SMOKE_PHYSICAL_GPU"] = str(a.gpu)
            if holder.compute_pids(a.expected_uuid):
                raise RuntimeError(f"new compute process appeared before {a.mode} launch")
            child_start = process_info(os.getpid())["start"]
            command = [
                r["native_python"], "-B", "-u", str(bootstrap), "--release", str(release),
                "--mode", a.mode, "--batch-size", str(a.batch_size),
                "--controlled-child", "--run-dir", str(run_dir),
                "--uuid", a.expected_uuid, "--lease-fd", str(lock.fileno()),
            ]
            if gate is not None:
                command += ["--smoke-receipt", gate["path"]]
            with (run_dir / f"{a.mode}.log").open("w") as log:
                child = subprocess.Popen(
                    command,
                    env=env, cwd=r["native_root"], stdout=log, stderr=log,
                    start_new_session=True, pass_fds=(lock.fileno(),),
                )
                process = process_info(child.pid)
                if process is not None:
                    child_start = process["start"]
                journal["gpu_started"] = True
                journal[f"{a.mode}_pid"] = child.pid
                deadline = time.monotonic() + a.timeout_seconds
                previous = {}
                while child.poll() is None:
                    foreign, previous = foreign_compute(
                        holder, a.expected_uuid, child, child_start, previous,
                    )
                    if foreign:
                        journal["foreign_compute_pids"] = sorted(foreign)
                        raise RuntimeError(f"external compute appeared during {a.mode}; stopping our child")
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(child.args, a.timeout_seconds)
                    time.sleep(.5)
                code = child.returncode
            journal[f"{a.mode}_exit_code"] = code
            if code:
                raise RuntimeError(f"{a.mode} child failed with {code}")
            device = json.loads((run_dir / "device.json").read_text())
            normalized = lambda value: value.lower().removeprefix("gpu-")
            if (normalized(device["actual_uuid"]) != normalized(a.expected_uuid)
                    or device["physical_index"] != a.gpu):
                raise RuntimeError("smoke CUDA runtime device receipt differs from handoff")
            journal["actual_cuda_device"] = device
            if a.mode == "formal":
                return formal.validate_outcome(run_dir, run_binding)
            return validate_smoke(run_dir)

        journal.update(atomic_run(
            transaction, work, lambda: stop_child(child, child_start),
            lambda: assert_quiescent(child, child_start, journal),
        ))
        journal["ok"] = True
        if a.mode == "smoke":
            formal.seal_smoke(release, run_dir)
        rc = 0
    except BaseException as error:
        journal.update(ok=False, error=f"{type(error).__name__}: {error}",
                       error_type=type(error).__name__)
        rc = 92 if journal.get("restoration_required") else 1
    finally:
        if lock is not None:
            lock.close()
        journal.save()
        if a.mode == "formal":
            formal.finalize_guard(run_dir, run_binding, journal)
    print(json.dumps(journal, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
