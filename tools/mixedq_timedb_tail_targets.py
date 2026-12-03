"""Identify exact Gemma TimeDB shapes that need a long-tail retest."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path


FAILURE = {"oom", "boundary_skip", "discontinuity", "measurement_failure"}


def rows(path):
    with path.open() as source:
        for line in source:
            if line.endswith("\n"):
                yield json.loads(line)


def collect(sources, threshold_ms, *, include_unmeasured):
    selected = []
    seen = set()
    for index, source in enumerate(sources):
        grouped = defaultdict(list)
        for record in rows(source/"raw_iterations.jsonl"):
            grouped[record["case_id"]].append(record)
        for case in rows(source/"shape_manifest.jsonl"):
            case_id = case["case_id"]
            data = grouped[case_id]
            measured = [r for r in data if r["status"] == "measured"]
            counts = Counter(r["status"] for r in data if r["status"] in FAILURE)
            reasons = sorted(counts)
            slow = [r for r in measured if r["T_iter_ms"] >= threshold_ms]
            if slow:
                reasons.append("first_shape_long_tail" if all(r["repeat_id"] == 0 for r in slow)
                               else "repeated_long_tail")
            if (include_unmeasured and index == len(sources)-1
                    and sum(not r["warmup"] for r in measured) < 10 and not reasons):
                reasons.append("no_complete_timing")
            if not reasons or "quoted_S" not in case:
                continue
            signature = case["target_n"], case["target_phase"], tuple(case["q_offers"])
            if signature in seen:
                continue
            seen.add(signature)
            witnesses = sorted({r["transition_sha256"] for r in measured})
            selected.append(dict(case, case_id=f"run{index+1}-{case_id}", retests_source=source.parent.name,
                                 retests_case=case_id, retest_reasons=reasons,
                                 source_transitions=witnesses, source_repeats=len(measured),
                                 source_max_ms=max((r["T_iter_ms"] for r in measured), default=None)))
    # Preserve each source's ordering within a batch so one resident anchor
    # can serve all affected shapes before the physical request pool is reset.
    return sorted(selected, key=lambda case: (case["target_n"], case["split"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="+")
    parser.add_argument("--over-ms", type=float, default=5000)
    parser.add_argument("--include-unmeasured", action="store_true")
    parser.add_argument("--workspace-bucket", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.over_ms <= 0 or args.workspace_bucket < 0:
        parser.error("--over-ms must be positive and --workspace-bucket nonnegative")
    selected = collect(args.source, args.over_ms, include_unmeasured=args.include_unmeasured)
    if args.workspace_bucket:
        width = args.workspace_bucket
        for case in selected:
            rows = case["quoted_S"]
            case["replay_conditioning_capacity"] = (rows+width-1)//width*width
        selected.sort(key=lambda c: (c["target_n"], c["split"], c["replay_conditioning_capacity"], c["quoted_S"]))
    with args.out.open("x") as output:
        for case in selected:
            print(json.dumps(case, allow_nan=False, separators=(",", ":")), file=output)
    print(json.dumps(dict(affected=len(selected), by_batch=Counter(c["target_n"] for c in selected),
                          reasons=Counter(r for c in selected for r in c["retest_reasons"]))))


if __name__ == "__main__":
    main()
