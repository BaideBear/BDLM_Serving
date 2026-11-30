"""Count recorded LLaDA two-block treatments without exporting any raw tokens."""
import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.t2t.serving_slots.response90 import llada_joint_audit as joint


def census(directory):
    counts, problems = Counter(), Counter()
    for f in sorted(directory.glob("[0-9][0-9].jsonl")):
        with f.open() as stream:
            header = json.loads(next(stream))
            previous = None
            local, failures = Counter(), Counter()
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
                failures.update(why)
            if not end:
                counts["not_closed"] += 1
                continue
            counts.update(local)
            problems.update(failures)
            counts["closed_paths"] += 1
            counts["paths_with_issues"] += bool(failures)
    return {"counts": dict(counts), "issues": dict(problems),
            "note": "Issue counts can overlap within a single arm. This is a treatment audit, not a TPF estimate."}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    if not a.directory.is_dir():
        p.error("record directory not found")
    print(json.dumps(census(a.directory), sort_keys=True))
