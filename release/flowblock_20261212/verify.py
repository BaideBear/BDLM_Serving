"""Validate the released FlowBlock and Mixed-Q archive without a GPU."""

import csv
import hashlib
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EVIDENCE = ROOT / "evidence"
BATCHES = tuple(map(str, (1, 2, 4, 8, 16, 32, 64, 128, 256)))
MODELS = ("llada", "sdar")
TASKS = {"gsm8k": 1319, "humaneval": 164, "mbpp": 500, "ifeval": 541}


def csv_index(file, keys, expected):
    with (RESULTS / file).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {tuple(row[key] for key in keys): row for row in rows}
    if len(rows) != len(result) or result.keys() != set(expected):
        raise ValueError(f"Unexpected archive coverage: {file}")
    return result


def check_files():
    listed = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in listed or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid digest or duplicate: {name}")
        listed.add(name)
    archived = {path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*") if path.is_file()}
    if archived - {"SHA256SUMS"} != listed:
        raise ValueError("SHA256SUMS does not cover the archive")


def check_results():
    snapshot = json.loads((EVIDENCE / "latest.json").read_bytes())
    assert (snapshot["preset"], snapshot["completed"], len(snapshot["references"])) == ("physical", 54, 4)
    assert not snapshot["failures"] and all(row["exit"] == 0 for row in snapshot["references"].values())
    serving = csv_index("bdlm-flowblock-serving.csv", ("dataset", "model", "batch"),
                        product(("sharegpt", "wildchat", "longbench"),
                                ("LLaDA 2.1-mini", "SDAR-8B-Chat-b32"), BATCHES))
    assert all(float(row["flowblock_two_block_participation_pct"]) == 100 for row in serving.values())
    assert all(int(row["measurement_requests"]) == (256 if int(row["batch"]) < 16 else 1024)
               for row in serving.values())

    stage2 = json.loads((EVIDENCE / "stage2-accepted.json").read_bytes())
    assert stage2["status"] == "complete" and len(stage2["scores"]) == 16
    with (RESULTS / "bdlm-flowblock-quality.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 28 and len({(r["model"], r["dataset"], r["method"], r["metric"]) for r in rows}) == 28

    keys = ("model", "dataset", "batch")
    matrix = set(product(MODELS, TASKS, BATCHES))
    methods = set(product(MODELS, TASKS, BATCHES, ("flowblock", "mixedq", "focus")))
    throughput = csv_index("bdlm-quality-workload-throughput.csv", (*keys, "arm"), methods)
    csv_index("bdlm-quality-workload-throughput-large.csv", (*keys, "arm"),
              (key for key in methods if int(key[2]) >= 16))
    mixedq = csv_index("bdlm-quality-workload-mixedq.csv", keys, matrix)
    scores = csv_index("bdlm-quality-workload-mixedq-scores.csv", keys, matrix)
    historical = csv_index("bdlm-mixedq-historical-quality-comparison.csv", keys,
                           (key for key in matrix if int(key[2]) >= 16))
    assert len([row for row in mixedq.values() if row["archived_native_count_and_warmup_match"] == "True"]) == 6
    for key, row in mixedq.items():
        score = scores[key]
        unique = TASKS[key[1]]
        assert int(score["scored_requests"]) == unique
        assert int(score["measured_requests"]) == (unique if int(key[2]) < 16 else max(unique, 512))
        assert row["count"] == score["measured_requests"] and row["warmup"] == score["warmup_requests"]
        assert row["input_file_sha256"] == score["manifest_sha256"]
        assert all(row[name] == score[name] == throughput[(*key, "mixedq")][name]
                   for name in ("global_tok_s", "decode_cuda_tok_s"))
        if key in historical:
            past = historical[key]
            assert past["manifest_sha256"] == score["manifest_sha256"]
            assert past["current_secondary_passed"] == score["secondary_passed"]

    soft = csv_index("bdlm-mixedq-soft-budget.csv", ("model", "batch"), product(MODELS, BATCHES[:6]))
    for row in soft.values():
        assert int(row["warmup_requests"]) == 4 * int(row["batch"])
        assert len(row["queue_sha256"]) == 64 and row["gpu_uuid"].startswith("GPU-")
        for arm in ("baseline", "candidate"):
            assert 0 <= int(row[f"{arm}_q64_physical_requests"]) <= int(row[f"{arm}_q64_selected_requests"])


if __name__ == "__main__":
    check_files()
    check_results()
    print("Verified: 54 serving points, 4 original references, 16 quality runs, "
          "216 quality-load measurements, 72 Mixed-Q scores, 40 historical comparisons, 12 soft-budget pairs.")
