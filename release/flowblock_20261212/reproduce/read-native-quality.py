"""Extract already completed archived native SGLang quality-load baselines."""
import json
from pathlib import Path

ROOT = Path("/data1/project_data/gx-erqw-20261123/runtime")
DATASETS = ("gsm8k", "humaneval", "mbpp", "ifeval")


def receipt_path(model, dataset, batch):
    if model == "llada":
        path = ROOT / (f"other-eval-llada-T60sGQ3P/{dataset}-native" if dataset != "gsm8k"
                       else "gsm8k-llada-native-6OF3s8e7/native")
        return path / f"bs{batch}/native-gsm/summary.json"
    if dataset == "gsm8k":
        run = "gsm8k-sdar-r2-ikjKfMjb" if batch < 128 else "gsm8k-sdar-native-ws2g-GNqXhEbA"
        return ROOT / f"{run}/native/bs{batch}/sdar-gsm/receipt.json"
    if dataset == "mbpp" and batch >= 128:
        run = ("realbench-missing-LxikE4QS/mbpp-native-bs128" if batch == 128
               else "realbench-sdar-mbpp-bs256-6lKbvxbP/native")
        return ROOT / f"{run}/bs{batch}/sdar-gsm/receipt.json"
    return ROOT / f"other-eval-sdar-LIk9JJFs/{dataset}-native/bs{batch}/sdar-gsm/receipt.json"


def extract(path, model, dataset, batch):
    whole = json.loads(path.read_bytes())
    if whole["status"] != "complete" or whole["arm"] != "native" or whole["batch"] != batch:
        raise ValueError(f"archived SGLang receipt is not complete: {path}")
    common = dict(path=str(path), model=model, dataset=dataset, batch=batch,
                  queue_sha256=whole["queue_sha256"], unique_questions=whole["unique_count"])
    if model == "llada":
        metrics = whole["measurement"]
        return dict(common, audited_samples_sha256=whole["manifest_samples_sha256"],
                    measured_requests=metrics["request_count"], warmup_requests=whole["warmup_count"],
                    delivered_tokens=metrics["delivered_non_special"], wall_seconds=metrics["wall_seconds"])
    metrics = whole["summary"]["measurement"]
    warmup = whole["summary"]["warmup"]["completed_requests"]
    return dict(common, audited_samples_sha256=whole["caliber"].get("source_samples_sha256"),
                bridge_samples_sha256=whole["caliber"]["samples_sha256"],
                measured_requests=metrics["completed_requests"], warmup_requests=warmup,
                delivered_tokens=metrics["delivered_non_special"], wall_seconds=metrics["wall_seconds"])


rows = []
for dataset in DATASETS:
    for model in ("llada", "sdar"):
        for batch in (16, 32, 64, 128, 256):
            path = receipt_path(model, dataset, batch)
            if path.is_file():
                baseline = extract(path, model, dataset, batch)
                baseline["global_tok_s"] = baseline["delivered_tokens"] / baseline["wall_seconds"]
                rows.append(baseline)
print(json.dumps(rows))
