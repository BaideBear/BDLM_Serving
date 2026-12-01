"""Stream and validate A2 full2b cases to n164 while the 90-case job runs.

This is an observer only.  It never edits a case, never re-runs a question and
never deletes A2 tmpfs state.  Each completed JSON is copied atomically to the
n164 archive and validated against the full2b receipt schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ssh(host_args, command: str, *, input_bytes=None, check=True):
    return subprocess.run(
        [*host_args, command],
        input=input_bytes,
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _hash(ids) -> str:
    return hashlib.sha256(
        json.dumps(list(ids), separators=(",", ":")).encode()
    ).hexdigest()


def _validate_case(name: str, doc: dict) -> list[str]:
    errors = []
    if not name.endswith(".json") or len(name) != 7 or not name[:2].isdigit():
        return [f"unexpected case filename {name!r}"]
    index = int(name[:2])
    if doc.get("index") != index:
        errors.append(f"index {doc.get('index')!r} != filename {index}")
    if doc.get("model") != "llada21":
        errors.append(f"model {doc.get('model')!r}")
    if doc.get("offer") != 64:
        errors.append(f"offer {doc.get('offer')!r}")
    for key in ("correct", "attention_mask_verified"):
        if not isinstance(doc.get(key), bool):
            errors.append(f"{key} is not bool")
    for key in ("N", "F", "Q", "decoder_Q"):
        if not isinstance(doc.get(key), int) or doc[key] < 0:
            errors.append(f"{key} is not a non-negative int")
    ids = doc.get("output_ids")
    if not isinstance(ids, list) or not ids:
        errors.append("empty output_ids")
    elif doc.get("output_ids_sha256") != _hash(ids):
        errors.append("output_ids_sha256 mismatch")
    probe = doc.get("probe") or {}
    if probe.get("ok") is not True:
        errors.append("probe.ok is not true")
    if probe.get("violations"):
        errors.append("probe violations present")
    layer = probe.get("layer_mask") or {}
    if layer.get("ok") is not True:
        errors.append("layer_mask.ok is not true")
    if len(layer.get("layers") or []) != 20:
        errors.append("not all 20 layers observed")
    if doc.get("attention_mask_verified") is not True:
        errors.append("attention_mask_verified is not true")
    logits = doc.get("logits_equality") or {}
    if logits.get("checked") is True:
        # This run is mask-only by design; a checked logits claim needs its own
        # receipt and must not be silently mixed in.
        errors.append("unexpected logits_equality claim in mask-only case")
    return errors


def _validate_run(doc: dict) -> list[str]:
    errors = []
    if doc.get("schema") != "full2b-v1":
        errors.append("run schema")
    if doc.get("model") != "llada21" or doc.get("offer") != 64:
        errors.append("run model/offer")
    if doc.get("indices") != list(range(90)):
        errors.append("run indices are not 0-89")
    if doc.get("no_push") is not True:
        errors.append("run no_push is not true")
    return errors


def _validate_complete(doc: dict, cases: set[int]) -> list[str]:
    errors = []
    if doc.get("schema") != "full2b-v1":
        errors.append("complete schema")
    if doc.get("status") != "complete":
        errors.append(f"complete status {doc.get('status')!r}")
    if len(cases) != 90 or cases != set(range(90)):
        errors.append(f"complete cases {sorted(cases)}")
    summary = doc.get("summary") or {}
    full = summary.get("full90") or {}
    if full.get("requests") != 90:
        errors.append("full90 requests")
    if full.get("probe_ok") is not True:
        errors.append("full90 probe_ok")
    if doc.get("claim") != (
        "attention-mask verified; full-model logits bitwise equality is not claimed"
    ):
        errors.append("complete claim is not mask-only")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", required=True)
    parser.add_argument("--remote-dir", default="A2-90")
    parser.add_argument("--a2-host", default="A800-80g-2")
    parser.add_argument("--a2-socket", required=True)
    parser.add_argument("--archive-host", default="n164")
    parser.add_argument("--archive-run", required=True)
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--timeout", type=float, default=6 * 3600)
    parser.add_argument("--expected", type=int, default=90)
    args = parser.parse_args(argv)

    a2 = ["ssh", "-o", "BatchMode=yes", "-S", args.a2_socket, args.a2_host]
    n = ["ssh", "-o", "BatchMode=yes", args.archive_host]
    remote = f"{args.stage_root.rstrip('/')}/{args.remote_dir}"
    archive = args.archive_run.rstrip("/")
    stream_path = f"{archive}/stream.ndjson"
    _ssh(n, f"umask 077; mkdir -p '{archive}/run'")

    seen = set()
    valid_indices: set[int] = set()
    invalid = {}
    complete_ok = False
    started = time.monotonic()
    while True:
        listing = _ssh(
            a2,
            f"find '{remote}' -maxdepth 1 -type f -name '*.json' -printf '%f\\n' 2>/dev/null | sort",
        ).stdout.decode().split()
        for name in listing:
            if name in seen:
                continue
            if name == "complete.json" and len(valid_indices) != args.expected:
                # The runner writes complete.json after all cases.  If the
                # observer has not yet validated every case, wait one poll
                # instead of freezing a premature "complete" verdict.
                continue
            data = _ssh(a2, f"cat '{remote}/{name}'").stdout
            try:
                doc = json.loads(data)
            except Exception as exc:
                record = dict(kind="case", file=name, valid=False, at=_now(),
                              errors=[f"json parse: {exc}"])
                invalid[name] = record
                seen.add(name)
                _ssh(n, f"umask 077; cat >> '{stream_path}'", input_bytes=(
                    json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
                ).encode())
                continue
            if name == "run.json":
                errors = _validate_run(doc)
                kind = "run"
            elif name == "complete.json":
                errors = _validate_complete(doc, valid_indices)
                kind = "complete"
            else:
                errors = _validate_case(name, doc)
                kind = "case"
                if not errors:
                    valid_indices.add(int(name[:2]))
            record = dict(
                kind=kind,
                file=name,
                valid=not errors,
                errors=errors,
                sha256=hashlib.sha256(data).hexdigest(),
                at=_now(),
            )
            if kind == "case":
                record.update(
                    index=int(name[:2]),
                    correct=bool(doc.get("correct")),
                    N=doc.get("N"),
                    F=doc.get("F"),
                    Q=doc.get("Q"),
                    attention_mask_verified=bool(doc.get("attention_mask_verified")),
                )
            # Atomic copy to n164: temp then rename.
            target = f"{archive}/run/{name}"
            _ssh(
                n,
                f"umask 077; cat > '{target}.tmp' && mv '{target}.tmp' '{target}'",
                input_bytes=data,
            )
            _ssh(
                n,
                f"umask 077; cat >> '{stream_path}'",
                input_bytes=(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode(),
            )
            print(json.dumps(record, sort_keys=True, separators=(",", ":")), flush=True)
            seen.add(name)
            if not errors and kind == "complete":
                complete_ok = True
        if complete_ok and len(valid_indices) == args.expected and not invalid:
            print(json.dumps(dict(kind="done", valid=len(valid_indices), invalid=len(invalid),
                                  at=_now()), separators=(",", ":")), flush=True)
            return 0
        if time.monotonic() - started > args.timeout:
            print(json.dumps(dict(kind="timeout", valid=len(valid_indices),
                                  invalid=len(invalid), at=_now()),
                             separators=(",", ":")), file=sys.stderr, flush=True)
            return 1
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
