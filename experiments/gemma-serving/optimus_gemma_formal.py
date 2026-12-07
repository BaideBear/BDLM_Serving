"""Formal-run receipt integrity and phase-boundary recording (stdlib only).

These receipts attest local execution evidence, not a cryptographic signature.
Only a newly successful guard smoke on the identical release can seal a gate.
No model/forward/sampling method is patched by the formal recorder.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from optimus_gemma_smoke_deploy import sha

BATCH_SIZES = (2, 4, 8, 16, 32, 64)
REFILL_SMOKE_REQUESTS = 8


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temp, path)


def binding(release, batch_size, mode):
    return dict(release_sha256=sha(Path(release) / "release.json"),
                mode=mode, batch_size=batch_size)


def matching_launcher(release, path):
    """Reject a live worktree launcher that differs from the staged launcher."""
    from optimus_gemma_smoke_bootstrap import read_release
    data = read_release(release)
    for source in (Path(path), Path(__file__)):
        rel = "repo/experiments/gemma-serving/" + source.name
        if data["files"].get(rel) != sha(source):
            raise ValueError(f"launcher differs from immutable release: {source.name}")


def _smoke_files(run_dir):
    run_dir = Path(run_dir).resolve(strict=True)
    output = Path(read(run_dir / "smoke-entry.json")["output"]).resolve(strict=True)
    output.relative_to(run_dir)
    paths = [run_dir / name for name in (
        "handoff.json", "deployment.json", "device.json", "smoke-entry.json",
        "packed-observation.json",
    )] + [output]
    return {str(p.relative_to(run_dir)): sha(p) for p in paths}


def _smoke_evidence(release, run_dir):
    # Lazy import avoids a bootstrap/guard import cycle; no holder APIs run.
    from optimus_gemma_smoke_bootstrap import read_release
    from optimus_gemma_smoke_handoff import validate_smoke
    read_release(release)
    run_dir = Path(run_dir)
    journal = read(run_dir / "handoff.json")
    expected = binding(release, 2, "smoke")
    if any(journal.get(k) != v for k, v in expected.items()):
        raise ValueError("smoke release/mode/batch binding mismatch")
    if not (
        journal.get("ok") is True and journal.get("holder_restored") is True
        and journal.get("restoration_required") is False
        and journal.get("gpu_started") is True and journal.get("smoke_exit_code") == 0
        and journal.get("packed_bs2_verified") is True
    ):
        raise ValueError("smoke must succeed and finish verified holder restoration")
    deployment = read(run_dir / "deployment.json")
    if (deployment.get("release_sha256") != expected["release_sha256"]
            or deployment.get("deployment_ok") is not True
            or deployment.get("gpu_smoke_ready") is not True
            or deployment.get("cuda_initialized") is not False
            or deployment.get("blockers")):
        raise ValueError("smoke deployment receipt mismatch")
    device = read(run_dir / "device.json")
    normalize = lambda v: str(v).lower().removeprefix("gpu-")
    if (not str(journal.get("uuid", "")).startswith("GPU-")
            or device != journal.get("actual_cuda_device")
            or normalize(device.get("actual_uuid")) != normalize(journal["uuid"])
            or device.get("expected_uuid") != journal["uuid"]
            or device.get("physical_index") != journal.get("gpu")):
        raise ValueError("smoke device evidence mismatch")
    validate_smoke(run_dir)
    return expected


def seal_smoke(release, run_dir):
    """Called only after the smoke guard records successful recovery."""
    expected = _smoke_evidence(release, run_dir)
    path = Path(run_dir) / "smoke-receipt.json"
    if path.exists():
        raise ValueError("smoke seal already exists")
    write(path, dict(schema="optimus-gemma-verified-smoke-v1", **expected,
                     files=_smoke_files(run_dir), packed_bs2_verified=True,
                     holder_restored=True))
    return path


def verify_smoke(release, receipt):
    path = Path(receipt).resolve(strict=True)
    seal = read(path)
    expected = _smoke_evidence(release, path.parent)
    if (path.name != "smoke-receipt.json"
            or seal.get("schema") != "optimus-gemma-verified-smoke-v1"
            or any(seal.get(k) != v for k, v in expected.items())
            or seal.get("files") != _smoke_files(path.parent)
            or seal.get("packed_bs2_verified") is not True
            or seal.get("holder_restored") is not True):
        raise ValueError("smoke seal changed, incomplete or for another release")
    return dict(path=str(path), sha256=sha(path), **expected)


def cli_args(release, runtime, report, run_dir, gpu, batch_size, *, mode):
    if batch_size not in BATCH_SIZES or (mode == "smoke" and batch_size != 2):
        raise ValueError("invalid batch size")
    if mode not in ("smoke", "formal"):
        raise ValueError("invalid mode")
    args = [
        "--mode", "run" if mode == "formal" else "smoke",
        "--allow-gpu", "--allow-gpu-0-4", "--gpu", str(gpu),
        "--batch-size", str(batch_size),
        "--block-length", "256", "--chunk-size", "256",
        "--model-path", runtime["checkpoint"], "--corpus", runtime["corpus"],
        "--optimus-source", runtime["native_root"],
        "--controls", str(Path(release) / "repo/third_party/controls.json"),
        "--calibration", report["calibration_data_directory"],
        "--output", str(Path(run_dir) / "result.json"),
    ]
    if mode == "smoke":
        args += ["--smoke-requests", str(REFILL_SMOKE_REQUESTS)]
    return args


class PhaseRecorder:
    """Write outside native phase clocks, keeping the exact returned ledger."""
    def __init__(self, run_dir, run_binding, oom_types):
        self.run_dir, self.binding = Path(run_dir), run_binding
        self.oom_types = tuple(oom_types)
        self.stage, self.completed = "setup", []
        for name in ("warmup-receipt.json", "measurement-receipt.json",
                     "formal-outcome.json", "result.json", "packed-observation.json"):
            if (self.run_dir / name).exists():
                raise ValueError("formal artifacts already exist; use a fresh run directory")
        for phase in ("warmup", "measurement"):
            path = self.run_dir / f"{phase}-receipt.json"
            write(path, dict(**run_binding, phase=phase, status="not_started"))

    def error(self, exc):
        return dict(status="oom" if isinstance(exc, self.oom_types) else "error",
                    exception_type=type(exc).__module__ + "." + type(exc).__qualname__,
                    exception=str(exc),
                    oom_witnessed=isinstance(exc, self.oom_types))

    @contextmanager
    def attach(self, cli):
        original = cli.run_phase

        def observed(engine, requests, *args, **kwargs):
            phase = kwargs.get("phase")
            expected = ("warmup", "measurement")[len(self.completed)] if len(self.completed) < 2 else None
            if phase != expected or kwargs.get("batch_size") != self.binding["batch_size"]:
                raise ValueError("unexpected phase order or batch size")
            self.stage = phase
            path = self.run_dir / f"{phase}-receipt.json"
            receipt = dict(**self.binding, phase=phase, status="started",
                           expected_rids=[str(r.rid) for r in requests],
                           observed_start_ns=time.monotonic_ns())
            write(path, receipt)
            try:
                snapshot = original(engine, requests, *args, **kwargs)
            except BaseException as exc:
                write(path, dict(receipt, **self.error(exc),
                                 observed_end_ns=time.monotonic_ns()))
                raise
            write(path, dict(receipt, status="returned", snapshot=snapshot,
                             observed_end_ns=time.monotonic_ns()))
            validate_phase(snapshot, receipt)
            self.completed.append(phase)
            self.stage = "between_phases" if phase == "warmup" else "finalization"
            return snapshot

        cli.run_phase = observed
        try:
            yield
        finally:
            cli.run_phase = original


def validate_phase(snapshot, recorded):
    phase = recorded["phase"]
    native = snapshot.get("receipt", {})
    hooks = snapshot.get("hooks", {})
    expected = recorded["expected_rids"]
    if not (
        snapshot.get("phase") == phase
        and native.get("status") == "complete" and native.get("separate") is True
        and native.get("rids") == expected
        and len(set(expected)) == len(expected) > 0
        and snapshot.get("planned") == snapshot.get("admitted") == expected
        and len(snapshot.get("finished", [])) == len(expected)
        and set(snapshot["finished"]) == set(expected)
        and snapshot.get("reconciliation", {}).get("ok") is True
        and snapshot.get("fifo_admission_ok") is True and not snapshot.get("runner_errors")
        and not any(hooks.get(k) for k in (
            "batch_tap_errors", "forward_tap_errors", "unmask_errors", "admission_errors"))
        and snapshot.get("window", {}).get("ended_ns", 0)
        > snapshot.get("window", {}).get("started_ns", 0) > 0
    ):
        raise ValueError(f"{phase} native completion/clock/FIFO evidence incomplete")


def validate_formal(run_dir, run_binding):
    run_dir = Path(run_dir)
    payload = read(run_dir / "result.json")
    if not (
        payload.get("formal_result") is True and payload.get("status") == "complete"
        and payload.get("batch_size") == run_binding["batch_size"]
        and isinstance(payload.get("summary"), dict)
        and payload["summary"].get("accepted") is True
        and payload["summary"].get("status") == "accepted"
        and payload["summary"].get("batch_size") == run_binding["batch_size"]
        and not payload.get("summary_error")
    ):
        raise ValueError("native formal CLI did not produce an accepted summary")
    for phase in ("warmup", "measurement"):
        recorded = read(run_dir / f"{phase}-receipt.json")
        snapshot = payload.get(phase)
        if (any(recorded.get(k) != v for k, v in run_binding.items())
                or recorded.get("status") != "returned"
                or recorded.get("snapshot") != snapshot or not isinstance(snapshot, dict)):
            raise ValueError(f"{phase} differs from actual returned phase evidence")
        validate_phase(snapshot, recorded)
    if payload["warmup"]["window"]["ended_ns"] > payload["measurement"]["window"]["started_ns"]:
        raise ValueError("warmup and measurement clocks overlap")
    if (run_dir / "packed-observation.json").exists():
        raise ValueError("packed observation probe evidence forbidden in formal directory")
    return dict(formal_result=True, summary=payload["summary"],
                result_sha256=sha(run_dir / "result.json"))


def execute_formal(cli, args, run_dir, run_binding, oom_types, *, prepare=None):
    """One real CLI invocation; never retry or synthesize unobserved OOM."""
    recorder = PhaseRecorder(run_dir, run_binding, oom_types)
    outcome = dict(schema="optimus-gemma-formal-outcome-v1", **run_binding,
                   status="started", formal_result=False, packed_observer=False)
    path = Path(run_dir) / "formal-outcome.json"
    write(path, outcome)
    try:
        with recorder.attach(cli):
            if prepare is not None:
                recorder.stage = "device_initialization"
                prepare()
                recorder.stage = "setup"
            rc = cli.main(args)
        outcome["cli_exit_code"] = rc
        if rc != 0:
            raise RuntimeError(f"formal CLI returned {rc}; no typed OOM witnessed")
        accepted = validate_formal(run_dir, run_binding)
        outcome.update(accepted, status="complete", stage="complete", oom_witnessed=False)
    except BaseException as exc:
        outcome.update(recorder.error(exc), stage=recorder.stage, formal_result=False)
        write(path, outcome)
        raise
    write(path, outcome)
    return outcome


def validate_outcome(run_dir, run_binding):
    outcome = read(Path(run_dir) / "formal-outcome.json")
    if (any(outcome.get(k) != v for k, v in run_binding.items())
            or outcome.get("status") != "complete" or outcome.get("cli_exit_code") != 0
            or outcome.get("packed_observer") is not False):
        raise ValueError("formal outcome is not complete for this release/batch")
    accepted = validate_formal(run_dir, run_binding)
    if any(outcome.get(k) != v for k, v in accepted.items()):
        raise ValueError("formal outcome differs from validated result")
    return accepted


def finalize_guard(run_dir, run_binding, journal):
    """Authoritative terminal receipt after cleanup, even for SIGTERM/timeout.

    Preserve child files byte-for-byte, including interrupted 'started' evidence.
    Never invent a native clock endpoint, completed phase, or OOM witness.
    """
    run_dir = Path(run_dir)
    observed = {}
    files = {}
    for phase in ("warmup", "measurement"):
        name = f"{phase}-receipt.json"
        path = run_dir / name
        status = "not_observed"
        if path.exists():
            files[name] = sha(path)
            try:
                value = read(path)
                if any(value.get(k) != v for k, v in run_binding.items()):
                    status = "invalid_binding"
                else:
                    status = value.get("status", "unknown")
            except (ValueError, OSError):
                status = "unreadable"
        observed[phase] = dict(child_status=status,
                               terminal_status="interrupted" if status == "started" else status)
    for name in ("formal-outcome.json", "result.json", "handoff.json"):
        path = run_dir / name
        if path.exists():
            files[name] = sha(path)
    success = (journal.get("ok") is True and journal.get("holder_restored") is True
               and journal.get("restoration_required") is False)
    status = "complete" if success else "failed"
    if journal.get("error_type") == "TimeoutExpired":
        status = "timeout"
    elif journal.get("error_type") == "InterruptedError":
        status = "interrupted"
    if journal.get("restoration_required"):
        status = "recovery_required"
    receipt = dict(schema="optimus-gemma-formal-guard-v1", **run_binding,
                   status=status, backend_launched=journal.get("gpu_started", False),
                   formal_result=success, phases=observed, files=files,
                   holder_restored=journal.get("holder_restored", False),
                   # Any typed OOM remains in the original child's outcome;
                   # the guard makes no new inference from signals/exit codes.
                   oom_classification="see_child_evidence_only")
    write(run_dir / "formal-guard-receipt.json", receipt)
    return receipt
