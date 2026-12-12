"""Compare current Mixed-Q with identically scored historical Mixed-Q and native outputs."""

import argparse
import csv
import json
from pathlib import Path
import subprocess


READ_HISTORICAL = r"""
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
inputs = root / 'first-pass'
runs = json.loads((inputs / 'receipts.json').read_bytes())
assert len(runs) == 80
records = {}
for tag, run in runs.items():
    path = root / 'scores' / tag / 'score.json'
    if not path.is_file():
        continue
    raw = path.read_bytes()
    score = json.loads(raw)
    for key in ('dataset', 'manifest_sha256', 'first_pass_outputs_sha256'):
        assert score[key] == run[key], tag
    assert score['samples'] == run['scored_requests'], tag
    assert score['first_pass_outputs_sha256'] == sha256((inputs / f'{tag}.jsonl').read_bytes()).hexdigest(), tag
    metrics = ('correct', 'raw_pass', 'audit_pass', 'prompt_strict', 'prompt_loose')
    records[tag] = dict(run, **{key: score[key] for key in metrics if key in score},
                        score_receipt_sha256=sha256(raw).hexdigest())
exit_path = root / 'score.exit'
print(json.dumps(dict(scores=records, exit=int(exit_path.read_text()) if exit_path.is_file() else None)))
"""

READ_AUDIT = r"""
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
audits = {}
for model in ('llada', 'sdar'):
    for arm in ('native', 'mixedq'):
        for index, batch in enumerate((16, 32, 64, 128, 256)):
            raw = (root / f'{model}-{arm}' / f'{index}-summary.json').read_bytes()
            result = json.loads(raw)
            assert result['script_sha256'] == '396c068108722cd32b10ccc3e845a700c6f51a444861d71ee1443f1b5127d80d'
            tag = f'historical-{arm}-{model}-gsm8k-bs{batch}'
            audits[tag] = dict(result['counts'], source_sha256=result['input_sha256'],
                               audit_receipt_sha256=sha256(raw).hexdigest())
print(json.dumps(audits))
"""

SCORE_KEYS = {
    "gsm8k": ("correct", "normalized"),
    "humaneval": ("raw_pass", "audit_pass"),
    "mbpp": ("raw_pass", "audit_pass"),
    "ifeval": ("prompt_strict", "prompt_loose"),
}


def remote_json(host, code, root):
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, "python3", "-", root]
    return json.loads(subprocess.check_output(cmd, input=code, text=True))


def compare(current, scores, audits):
    for row in current:
        model, dataset, batch = (row[key] for key in ("model", "dataset", "batch"))
        if int(batch) < 16:
            continue
        tags = {arm: f"historical-{arm}-{model}-{dataset}-bs{batch}" for arm in ("native", "mixedq")}
        if not all(tag in scores for tag in tags.values()):
            continue
        total = int(row["scored_requests"])
        result = {key: row[key] for key in ("model", "dataset", "batch", "scored_requests",
                                            "primary_metric", "secondary_metric")}
        current_scores = {metric: int(row[f"{metric}_passed"]) for metric in ("primary", "secondary")}
        result.update({f"current_{metric}_passed": score for metric, score in current_scores.items()})
        for arm, tag in tags.items():
            old = scores[tag]
            assert old["manifest_sha256"] == row["manifest_sha256"] and old["scored_requests"] == total, tag
            if dataset == "gsm8k":
                audit = audits[tag]
                assert audit["source_sha256"] == old["measurement_outputs_sha256"], tag
                assert audit["strict"] == old["correct"] and audit["total"] == total, tag
                old = dict(old, normalized=audit["normalized"])
            for metric, key in zip(("primary", "secondary"), SCORE_KEYS[dataset]):
                score = old[key]
                delta = current_scores[metric] - score
                result.update({f"historical_{arm}_{metric}_passed": score,
                               f"delta_vs_historical_{arm}_{metric}_passed": delta,
                               f"delta_vs_historical_{arm}_{metric}_pp": round(100 * delta / total, 4)})
            result.update({f"historical_{arm}_measured_requests": old["measured_requests"],
                           f"historical_{arm}_outputs_sha256": old["measurement_outputs_sha256"],
                           f"historical_{arm}_source": old["source"]})
        result.update(manifest_sha256=row["manifest_sha256"], current_measured_requests=row["measured_requests"],
                      current_outputs_sha256=row["measurement_outputs_sha256"])
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_root")
    parser.add_argument("audit_root")
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()
    historical = remote_json("n33", READ_HISTORICAL, args.historical_root)
    audits = remote_json("n164", READ_AUDIT, args.audit_root)
    with args.current.open(newline="") as stream:
        rows = list(compare(csv.DictReader(stream), historical["scores"], audits))
    print(f"{len(historical['scores'])}/80 historical runs scored; {len(rows)}/40 matched rows; exit={historical['exit']}")
    for row in rows:
        if row["batch"] == "64":
            print(row["model"], row["dataset"], *[tuple(row[f"{arm}_{metric}_passed"] for metric in ("primary", "secondary"))
                                                  for arm in ("historical_native", "historical_mixedq", "current")])
    if len(rows) == 40 and historical["exit"] == 0:
        tmp = args.csv.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(args.csv)


if __name__ == "__main__":
    main()
