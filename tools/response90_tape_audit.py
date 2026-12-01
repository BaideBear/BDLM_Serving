"""Audit one-step history on the archive node; never print IDs or answers.

Run as `python -m tools.response90_tape_audit file.jsonl [...]` from the repo.
"""
import argparse
from collections import Counter
from glob import glob
import json
from pathlib import Path

from experiments.t2t.serving_slots.response90.block_tape import BlockReplay, FIELDS


def audit(path, *, include_partial=False):
    out = Counter()
    seen_header = seen_terminal = False
    replay = None
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row["kind"]
            if kind in {"header", "start", "source"}:
                seen_header = True
                mask = row.get("mask_id", row.get("mask_token_id"))
                if mask is not None:
                    if replay is not None and replay.mask_id != mask:
                        raise ValueError("mask token changed")
                    if replay is None:
                        replay = BlockReplay(mask)
            if kind in {"end", "terminal"}:
                seen_terminal = True
            if kind != "decision" or row.get("terminal") or row.get("skip"):
                continue
            anchors = row.get("block_tape") or row.get("state", {}).get("block_tape")
            if replay is None or not anchors or "head" not in anchors or anchors.keys() - {"head", "tail"}:
                raise ValueError("missing mask ID or physical block tape")
            out["anchors"] += 1
            for role, packet in anchors.items():
                _, ids, flags = replay.read(packet, role)
                out[role + "_frames"] += 1
                out["rows"] += len(ids)
                out["encoded_bytes"] += len(packet)
                out["repeat_frames"] += packet == "="
                for j, k in enumerate(FIELDS):
                    if flags[j] is not None:
                        out[k + "_known_frames"] += 1
    if not seen_header or not seen_terminal and not include_partial:
        raise ValueError("unfinished path")
    out["files"] = 1
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", help="paths or quoted globs on archive node")
    p.add_argument("--include-partial", action="store_true")
    args = p.parse_args()
    totals = Counter()
    issues = []
    paths = sorted({Path(s) for pattern in args.paths for s in glob(pattern)})
    for path in paths:
        try:
            totals.update(audit(path, include_partial=args.include_partial))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            issues.append(dict(file=str(path), error=str(exc)))
    print(json.dumps(dict(counts=totals, errors=issues, input_files=len(paths)), sort_keys=True))
    raise SystemExit(int(not paths or bool(issues)))
