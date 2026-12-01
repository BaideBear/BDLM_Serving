"""Stream numeric features from a response90 JSONL; never output answer IDs.

Run on the archive node: python -m tools.response90_state_features <path>
"""
import argparse
import json
from pathlib import Path

from experiments.t2t.serving_slots.response90.block_tape import BlockReplay


def features(frame, previous, mask_id, *, random_canvas):
    start, ids, (accepted, dirty, eligible, initialized) = frame
    if random_canvas and accepted is None:
        raise ValueError("random canvas has no observed acceptance mask")
    active = None if eligible is None else [j for j in range(len(ids)) if (eligible >> j) & 1]
    result = dict(start=start, n=len(ids), n_eligible=None, n_unresolved=None,
                  resolved_prefix=None, longest_unresolved_run=None, n_runs=None,
                  kv_initialized=None, kv_dirty=None, changed_since_previous=None,
                  resolved_ids_changed_since_previous=None)
    if active is None:
        return result
    def is_resolved(tokens, flag, i):
        return bool(flag & (1 << i)) if random_canvas else tokens[i] != mask_id
    resolved = [is_resolved(ids, accepted, j) for j in active]
    streak = largest = runs = 0
    last = None
    for i, done in zip(active, resolved):
        if last != i - 1:
            streak = 0
        if not done:
            runs += streak == 0
            streak += 1
            largest = max(streak, largest)
        else:
            streak = 0
        last = i
    result.update(n_eligible=len(active), n_unresolved=resolved.count(False),
                  resolved_prefix=next((k for k, x in enumerate(resolved) if not x), len(active)),
                  longest_unresolved_run=largest, n_runs=runs,
                  kv_dirty=None if dirty is None else sum((dirty >> j) & 1 for j in active),
                  kv_initialized=None if initialized is None else sum((initialized >> j) & 1 for j in active))
    if previous is not None and (start, len(ids)) == (previous[0], len(previous[1])):
        old, old_flags = previous[1:]
        result["changed_since_previous"] = sum(old[j] != ids[j] for j in active)
        if not random_canvas or old_flags[0] is not None:
            # Endpoint differences, not the number of intervening sampler events.
            result["resolved_ids_changed_since_previous"] = sum(
                x and is_resolved(old, old_flags[0], j) and old[j] != ids[j]
                for j, x in zip(active, resolved))
    return result


def stream_features(rows):
    tape = path = None
    previous = {}
    random_canvas = False
    for r in rows:
        if r["kind"] in ("header", "start"):
            mask_id = r.get("mask_id", r.get("mask_token_id"))
            if mask_id is None:
                raise ValueError("path lacks a mask ID")
            tape = BlockReplay(mask_id)
            path = r["path"]
            random_canvas = r["kind"] == "header" and r["cap"] == 1024
            previous.clear()
        elif r["kind"] == "decision" and not r.get("terminal") and not r.get("skip"):
            blocks = r.get("block_tape") or r.get("state", {}).get("block_tape")
            if not blocks or "head" not in blocks:
                raise ValueError("missing head block")
            now, record = {}, {}
            for role, packet in blocks.items():
                frame = tape.read(packet, role)
                now[frame[0]] = frame
                record[role] = features(frame, previous.get(frame[0]), tape.mask_id,
                                        random_canvas=random_canvas)
            previous = now
            yield dict(path=path, decision=r.get("decision", r.get("index")), blocks=record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    with args.receipt.open("rb") as fh:
        for record in stream_features(map(json.loads, fh)):
            print(json.dumps(record, separators=(",", ":")))
