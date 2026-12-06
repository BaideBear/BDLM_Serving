"""Compare a registered Gemma TimeDB replay to the same GPU's archived rows."""

import argparse
import json
from pathlib import Path
from statistics import median


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(old, new, shapes):
    def require(ok, label):
        if not ok:
            raise ValueError(label)

    expected = [r["case_id"] for r in read_rows(shapes)]
    require(len(expected) == len(set(expected)) > 0, "invalid case manifest")
    before, after = (json.loads((root / "environment.json").read_text()) for root in (old, new))
    require({k: v for k, v in before["config"].items() if k != "project_sources"} ==
            {k: v for k, v in after["config"].items() if k != "project_sources"}, "runtime config")
    for k in ("warmup", "repeats", "seed", "profile_row_limit", "suite"):
        require(before[k] == after[k], k)
    require((old / "input_manifest.jsonl").read_bytes() == (new / "input_manifest.jsonl").read_bytes(),
            "inputs or sampler seeds")
    a, b = (read_rows(root / "raw_iterations.jsonl") for root in (old, new))
    require({r["case_id"] for r in b} == set(expected), "missing or extra cases")
    result = []
    for case in expected:
        left, right = ([r for r in rows if r["case_id"] == case] for rows in (a, b))
        require(len(left) == len(right) == 13 and sum(r["warmup"] for r in right) == 3, case)
        for x, y in zip(left, right):
            require(x["status"] == y["status"] == "measured", case)
            for k in ("repeat_id", "warmup", "state_ids", "phase", "phase_flags", "q_offers",
                      "quoted_tail", "actual_q", "S_phys", "transition_sha256", "physical_f",
                      "visible", "group_kinds", "encoder_calls", "sample", "admission_count",
                      "expert_calls"):
                require(x[k] == y[k], f"{case} repeat={y['repeat_id']} field={k}")
        result.append(dict(case=case, physical_q=right[0]["S_phys"], phase=right[0]["phase"],
                           median_ms={k: [round(median(r[k] for r in rows if not r["warmup"]), 2)
                                          for rows in (left, right)] for k in ("T_fwd_ms", "T_iter_ms")}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "new", "shapes"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(check(**vars(parser.parse_args())), indent=2))
