"""Validate the first-forward probe against the independent full replays."""
import json
from pathlib import Path
import sys

from gemma_q128_flip_report import PANEL, require, stream


ARMS = ("default", "math", "fallback", "both")


def report(stage, replay, same_source):
    lanes = {}
    dispatch = {}
    for lane, path, old in (
        ("A2", stage/"a2-retry.ndjson", replay/"a2.ndjson"),
        ("H0", stage/"H0/events.ndjson", same_source/"H0/events.ndjson"),
    ):
        raw = stream(path)
        snapshots = {(r["index"], r["arm"]): r for r in raw}
        expected = {(i, arm) for i in PANEL for arm in ARMS}
        require(len(raw) == len(expected) and set(snapshots) == expected, f"incomplete {lane}")
        archived = {r["index"]: r for r in stream(old)}
        for i, arm in expected:
            r, ref = snapshots[i, arm], archived[i]
            require(r["input"] == ref["input_sha256"] and r["seed"] == ref["seed"], "input mismatch")
            require(len(r["top"]) == len(r["positions"]) == 128, "wrong physical width")
            require(r["positions"] == snapshots[i, "default"]["positions"], "changed Q rows")
            if arm == "default":
                require(r["top"] == ref["first3"][0]["top"], f"historical {lane} mismatch {i}")
        lanes[lane] = snapshots
        dispatch[lane] = {arm: dict(moe=snapshots[24, arm]["experts_calls"],
                                    ops=snapshots[24, arm]["ops"]) for arm in ARMS}

    a, h = lanes["A2"], lanes["H0"]
    def distance(x, y):
        require(x["positions"] == y["positions"], "mismatched physical rows")
        return sum(p != q for p, q in zip(x["top"], y["top"]))

    rows = {arm: [distance(a[i, arm], h[i, arm]) for i in PANEL] for arm in ARMS}
    stage24 = {}
    for arm in ARMS:
        x, y = a[24, arm]["stage"], h[24, arm]["stage"]
        require(tuple(x) == tuple(y) and x, "missing or reordered hooks")
        stage24[arm] = {k: x[k] == y[k] for k in x}
    return dict(
        scope="One physical decoder step after prefill. No new quality scores.", panel=PANEL,
        matched_default_rows_per_lane=len(PANEL)*128, disagreement_by_case=rows,
        disagreement_total={k: sum(v) for k, v in rows.items()},
        same_lane_difference_from_default={lane: {
            arm: sum(distance(s[i, "default"], s[i, arm]) for i in PANEL) for arm in ARMS
        } for lane, s in lanes.items()}, dispatch_24=dispatch, bitwise_equal_24=stage24)


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2))
