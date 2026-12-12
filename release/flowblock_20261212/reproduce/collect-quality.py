"""Accept actual scores only after all four Stage 2 generation lanes succeed."""

import argparse
import csv
import json
from pathlib import Path
import subprocess


DATASETS = {
    "gsm8k": (1319, "ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67"),
    "humaneval": (164, "4f4ab2c0b81f07a052e48020d7afb9402df89cae337d83786e92ac5a50bb331f"),
    "mbpp": (500, "3a5982a2f4308b392eae4336006b3611c296303b9dc026f7335e7ae603a8d621"),
    "ifeval": (541, "dfee736950f4e5193ce6b5db3968ef9d2949a92c5179c1b9c935074937c70f11"),
}
MODELS = {"llada": "LLaDA 2.1-mini", "sdar": "SDAR-8B-Chat-b32"}
ARMS = {"flowblock-original": "FlowBlock", "focus": "FOCUS"}
IMPLEMENTATIONS = {
    ("flowblock-original", "llada"): "Upstream dInfer executor",
    ("flowblock-original", "sdar"): "Upstream packed controller, SDAR Transformers bridge with prefill microbatches of 8",
    ("focus", "llada"): "Upstream FOCUS executor, frozen LLaDA profile",
    ("focus", "sdar"): "Upstream FOCUS executor, frozen SDAR profile",
}
ROOT = "/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-20261211"
READ_SCORES = """
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
keys = ('dataset', 'samples', 'manifest_sha256', 'first_pass_outputs_sha256',
        'correct', 'raw_pass', 'audit_pass', 'prompt_strict', 'prompt_loose',
        'scorer_sha256', 'samples_sha256', 'scorer')
scores = {}
for model in ('llada', 'sdar'):
    assert (root / f'{model}-focus-quality.exit').read_text().strip() == '0'
    for dataset in ('gsm8k', 'humaneval', 'mbpp', 'ifeval'):
        for arm in ('flowblock-original', 'focus'):
            tag = f'{arm}-{model}-{dataset}'
            score_path = root / 'quality-scoring' / tag / 'score.json'
            if arm == 'focus':
                outputs = root / 'focus-quality' / f'{model}-{dataset}' / 'outputs.jsonl'
            else:
                outputs = root / 'quality-scoring' / 'first-pass' / f'{tag}.jsonl'
            raw = score_path.read_bytes()
            score = json.loads(raw)
            assert score['first_pass_outputs_sha256'] == sha256(outputs.read_bytes()).hexdigest()
            scores[tag] = {k: score[k] for k in keys if k in score}
            scores[tag]['score_receipt_sha256'] = sha256(raw).hexdigest()
print(json.dumps(scores))
"""


def rows_from(scores):
    for model, label in MODELS.items():
        for dataset, (count, manifest_hash) in DATASETS.items():
            if dataset == "gsm8k":
                metrics = {"accuracy": "correct"}
            elif dataset == "ifeval":
                metrics = {"prompt_strict": "prompt_strict", "prompt_loose": "prompt_loose"}
            else:
                metrics = {"raw_pass_at_1": "raw_pass", "audit_pass_at_1": "audit_pass"}
            for arm, method in ARMS.items():
                score = scores[f"{arm}-{model}-{dataset}"]
                if (score["samples"], score["dataset"], score["manifest_sha256"]) != (
                    count, dataset, manifest_hash,
                ):
                    raise ValueError(f"Unexpected frozen workload for {arm}/{model}/{dataset}")
                implementation = IMPLEMENTATIONS[arm, model]
                if (arm, model, dataset) == ("flowblock-original", "llada", "mbpp"):
                    implementation = "Upstream dInfer executor with long-attention tiling and compact KV writeback"
                for metric, key in metrics.items():
                    passed = score[key]
                    if type(passed) is not int or not 0 <= passed <= count:
                        raise ValueError(f"Bad {metric} for {arm}/{model}/{dataset}")
                    yield {
                        "model": label, "dataset": dataset, "method": method,
                        "implementation": implementation, "metric": metric,
                        "passed": passed, "total": count, "score_pct": round(100 * passed / count, 6),
                        "manifest_sha256": manifest_hash,
                        "first_pass_outputs_sha256": score["first_pass_outputs_sha256"],
                        "score_receipt_sha256": score["score_receipt_sha256"],
                    }


def write_new(path, contents):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(contents)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--witness", required=True, type=Path)
    args = parser.parse_args()
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "n33", "python3", "-", ROOT]
    scores = json.loads(subprocess.check_output(cmd, input=READ_SCORES, text=True))
    rows = list(rows_from(scores))
    if len(scores) != 16 or len(rows) != 28:
        raise ValueError("Expected sixteen complete scoring receipts containing twenty-eight metrics")
    tmp = args.csv.with_suffix(args.csv.suffix + ".tmp")
    with tmp.open("w", newline="") as handle:
        csv_out = csv.DictWriter(handle, rows[0])
        csv_out.writeheader()
        csv_out.writerows(rows)
    tmp.replace(args.csv)
    write_new(args.witness, json.dumps({"status": "complete", "scores": scores}, indent=2) + "\n")
    for row in rows:
        print(row["model"], row["dataset"], row["method"], row["metric"],
              f"{row['passed']}/{row['total']} ({row['score_pct']:.2f}%)")


if __name__ == "__main__":
    main()
