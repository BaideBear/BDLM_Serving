"""Plan (default), or explicitly execute, six guarded native formal CLI runs.

All six use the same immutable release and verified smoke receipt. Each batch
gets a new guard directory/lease/restoration. Stop at the first failed attempt;
unattempted batches have no metrics or OOM classification. No automatic retry.

Run with the configured holder Python. Planning never queries a GPU/holder.
An updated release, including any script change, needs its own successful
guard smoke; a receipt from an earlier release cannot authorize these runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys

from optimus_gemma_smoke_bootstrap import read_release
import optimus_gemma_formal as formal


def commands(release, run_root, runtime, gpu, uuid, receipt, timeout, batches=formal.BATCH_SIZES):
    script = Path(release) / "repo/experiments/gemma-serving/optimus_gemma_smoke_handoff.py"
    return [(bs, [
        runtime["holder_python"], "-B", str(script), "--release", str(release),
        "--mode", "formal", "--batch-size", str(bs),
        "--smoke-receipt", str(receipt), "--run-dir", str(Path(run_root) / f"bs{bs}"),
        "--gpu", str(gpu), "--expected-uuid", uuid,
        "--timeout-seconds", str(timeout), "--execute",
    ]) for bs in batches]


def run_guard(command):
    """Relay cancellation, then wait for the guard's cleanup and restoration."""
    child, received = None, []
    forwarded = False

    def forward_once():
        nonlocal forwarded
        if not forwarded and received and child is not None and child.poll() is None:
            forwarded = True
            try:
                child.send_signal(received[0])
            except ProcessLookupError:
                pass

    def relay(sig, _frame):
        if not received:
            received.append(sig)
        forward_once()

    previous = {sig: signal.signal(sig, relay)
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        # Terminal signals reach only the matrix. A single relayed signal
        # cannot re-enter the guard while it is entering protected recovery.
        child = subprocess.Popen(command, start_new_session=True)
        # Signals received between fork and publication still reach the guard.
        forward_once()
        return child.wait(), bool(received)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def verify_guard(run_dir, release, bs, gpu, uuid):
    binding = formal.binding(release, bs, "formal")
    journal = formal.read(Path(run_dir) / "handoff.json")
    if (any(journal.get(k) != v for k, v in binding.items())
            or journal.get("ok") is not True or journal.get("holder_restored") is not True
            or journal.get("restoration_required") is not False
            or journal.get("gpu") != gpu or journal.get("uuid") != uuid
            or journal.get("formal_exit_code") != 0):
        raise ValueError("formal guard did not verify successful restoration")
    terminal = formal.read(Path(run_dir) / "formal-guard-receipt.json")
    if (any(terminal.get(k) != v for k, v in binding.items())
            or terminal.get("status") != "complete" or terminal.get("formal_result") is not True
            or terminal.get("holder_restored") is not True
            or terminal.get("files", {}).get("handoff.json") != formal.sha(Path(run_dir) / "handoff.json")):
        raise ValueError("formal guard termination receipt mismatch")
    return formal.validate_outcome(run_dir, binding)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--smoke-receipt", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=(0, 4), required=True)
    parser.add_argument("--expected-uuid", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--batches", nargs="+", type=int, choices=formal.BATCH_SIZES,
                        default=list(formal.BATCH_SIZES))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.batches)) != len(args.batches):
        parser.error("each batch size must occur only once")
    if not args.expected_uuid.startswith("GPU-") or not 30 <= args.timeout_seconds <= 86400:
        parser.error("exact UUID and 30..86400 second per-BS timeout required")
    release = args.release.resolve(strict=True)
    data = read_release(release)
    formal.matching_launcher(release, __file__)
    gate = formal.verify_smoke(release, args.smoke_receipt)
    root = args.run_root.absolute()
    if root.exists():
        parser.error("matrix run root must be new")
    plan = commands(release, root, data["runtime"], args.gpu, args.expected_uuid,
                    gate["path"], args.timeout_seconds, args.batches)
    if not args.execute:
        print(json.dumps(dict(executed=False, smoke_gate=gate, commands=plan), indent=2))
        return 0
    root.mkdir(parents=True, exist_ok=False)
    journal = dict(schema="optimus-gemma-formal-matrix-v1",
                   release_sha256=gate["release_sha256"], smoke_gate=gate,
                   planned_batch_sizes=args.batches, attempts=[], status="running")
    formal.write(root / "matrix.json", journal)
    try:
        for bs, command in plan:
            if formal.verify_smoke(release, gate["path"]) != gate:
                raise ValueError("smoke evidence changed during matrix")
            attempt = dict(batch_size=bs, run_dir=str(root / f"bs{bs}"), status="launching")
            journal["attempts"].append(attempt)
            formal.write(root / "matrix.json", journal)
            code, cancelled = run_guard(command)
            attempt.update(exit_code=code, status="guard_returned")
            # Do not reinterpret stderr, nonzero exit or a timeout as OOM.
            if code == 0:
                verify_guard(root / f"bs{bs}", release, bs, args.gpu, args.expected_uuid)
                attempt["status"] = "verified"
            journal["status"] = "running" if code == 0 and not cancelled else "stopped"
            formal.write(root / "matrix.json", journal)
            if code or cancelled:
                return code or 1
        journal["status"] = "complete"
        formal.write(root / "matrix.json", journal)
        return 0
    except BaseException as exc:
        journal.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        formal.write(root / "matrix.json", journal)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
