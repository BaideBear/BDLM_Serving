"""Count recorded LLaDA two-block treatments without exporting any raw tokens."""
import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.t2t.serving_slots.response90 import llada_joint_audit as joint


def delivery_event(row, mask):
    """Return observed evidence for unequal B/2B delivery. Never export token IDs."""
    arms = {a["offer"]: a for a in row["scan"]}
    lo, hi = arms[32], arms[64]
    if hi["dN"] == lo["dN"]:
        return None
    head, masks = joint.head_mark(row)
    state = row["state"]
    block = state["head"] if isinstance(state["head"], dict) else state
    def bill(arm):
        paid = set(arm["dirty_paid"])
        writes = [(r, old) for r, old, new in arm["updates"] if old != new]
        return dict(dN=arm["dN"], f=arm["F"], q=arm["Q"], phase=arm["phase"],
            head_sampled=sum(head <= r < head+32 for r in arm["sampled_rows"]),
            head_m2t=sum(head <= r < head+32 and old == mask for r, old in writes),
            head_t2t=sum(head <= r < head+32 and old != mask for r, old in writes),
            head_t2t_on_paid_dirty=sum(head <= r < head+32 and old != mask and r in paid for r, old in writes),
            tail_m2t=sum(r >= head+32 and old == mask for r, old in writes),
            tail_t2t=sum(r >= head+32 and old != mask for r, old in writes),
            head_retired=head in arm["retired"], tail_retired=head+32 in arm["retired"])
    return dict(index=row["index"], decision=row["decision"], head_M=masks, head_D=block["D"],
                tail_resident=state.get("succ_resident"), b=bill(lo), two_b=bill(hi))


def census(directory, *, delivery_events=False):
    counts, problems = Counter(), Counter()
    events = []
    for f in sorted(directory.glob("[0-9][0-9].jsonl")):
        with f.open() as stream:
            header = json.loads(next(stream))
            previous = None
            local, failures = Counter(), Counter()
            trace = []
            end = False
            for line in stream:
                row = json.loads(line)
                if row["kind"] == "end":
                    end = True
                if row["kind"] != "decision" or not row.get("menu"):
                    previous = None
                    continue
                local["anchors"] += 1
                why = joint.issues(row, header["prompt_rows"], header["cap"], previous)
                previous = joint.head_mark(row)
                if 64 in row["menu"]:
                    local["offered_64"] += 1
                    if not why:
                        local["witnessed_joint_64"] += 1
                        if delivery_events:
                            case = delivery_event(row, header["mask_id"])
                            if case is not None:
                                trace.append(case)
                failures.update(why)
            if not end:
                counts["not_closed"] += 1
                continue
            counts.update(local)
            problems.update(failures)
            counts["closed_paths"] += 1
            counts["paths_with_issues"] += bool(failures)
            if not failures:
                events.extend(trace)
    result = {"counts": dict(counts), "issues": dict(problems),
            "note": "Issue counts can overlap within a single arm. This is a treatment audit, not a TPF estimate."}
    if delivery_events:
        result["unequal_delivery"] = events
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--delivery-events", action="store_true", help="include differences from sealed issue-free paths")
    a = p.parse_args()
    if not a.directory.is_dir():
        p.error("record directory not found")
    print(json.dumps(census(a.directory, delivery_events=a.delivery_events), sort_keys=True))
