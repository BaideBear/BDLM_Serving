"""Freeze the GSM8K arm of the threshold-plateau matrix at a 2048-token cap.

The prompts, task IDs, seeds and raw upstream references are copied unchanged
from the frozen five-shot workload that produced the archived GSM8K results.
Only the generation cap differs.
"""
import hashlib
import json
from pathlib import Path
import sys

from protocol import COUNTS, SCHEMA, TASK_LABELS, checked_manifest, digest, encoded

HERE = Path(__file__).resolve().parent
WORKLOAD_SHA256 = "ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67"
SOURCE = HERE.parent / "sources" / "gsm8k-workload.json"
TARGET = HERE / "manifests" / "gsm8k.json"


def main():
    raw = SOURCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == WORKLOAD_SHA256
    workload = json.loads(raw)
    assert workload["schema"] == "gsm8k-workload/v1" and workload["unique_count"] == COUNTS["gsm8k"] == 1319
    assert workload["fewshot"] == {"count": 5, "seed": 1234, "selection": "random.Random(seed).sample per test item in source order",
                                   "split": "train"}
    samples = [dict(task_id=row["task_id"], prompt=row["prompt"], reference=row["reference"], seed=row["seed"])
               for row in workload["samples"]]
    document = dict(schema=SCHEMA, task="gsm8k", count=len(samples), max_new_tokens=2048, sampling="greedy",
                    source=dict(sha256=WORKLOAD_SHA256,
                                origin="frozen five-shot GSM8K workload (gsm8k-workload/v1), upstream revision "
                                       + workload["upstream_revision"],
                                scorer_sha256=workload["scorer"]["sha256"]),
                    samples_sha256=hashlib.sha256(encoded(samples)).hexdigest(), samples=samples)
    if TARGET.exists():
        # Refuse to move a manifest that the runs already used.
        assert json.loads(TARGET.read_bytes())["samples_sha256"] == document["samples_sha256"], "manifest drifted"
    else:
        TARGET.write_bytes(encoded(document))
        TARGET.with_suffix(".sha256").write_text(f"{digest(TARGET)}  manifests/gsm8k.json\n")
    checked_manifest(TARGET, digest(TARGET))
    print(TASK_LABELS["gsm8k"], digest(TARGET), len(samples))


if __name__ == "__main__":
    sys.exit(main())
