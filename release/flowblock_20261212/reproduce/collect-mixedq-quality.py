"""Join the 72 Mixed-Q first-pass score receipts to their measured throughput."""

import argparse
import csv
import json
from pathlib import Path
import subprocess


REMOTE = r"""
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
inputs = root / 'first-pass'
runs = json.loads((inputs / 'receipts.json').read_bytes())
assert len(runs) == 72
data = {}
for tag, run in runs.items():
    score_path = root / 'scores' / tag / 'score.json'
    if not score_path.is_file():
        continue
    raw = score_path.read_bytes()
    score = json.loads(raw)
    for key in ('dataset', 'manifest_sha256', 'first_pass_outputs_sha256'):
        assert score[key] == run[key], tag
    assert run['first_pass_outputs_sha256'] == sha256((inputs / f'{tag}.jsonl').read_bytes()).hexdigest(), tag
    assert score['samples'] == run['scored_requests'], tag
    metrics = ('correct', 'raw_pass', 'audit_pass', 'prompt_strict', 'prompt_loose')
    data[tag] = dict(run, **{key: score[key] for key in metrics if key in score},
                     score_receipt_sha256=sha256(raw).hexdigest())
exit_path = root / 'score.exit'
print(json.dumps({'data': data, 'exit': int(exit_path.read_text()) if exit_path.exists() else None}))
"""

READ_NUMERIC_AUDITS = r"""
from hashlib import sha256
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
llada_witness = json.loads((root / 'llada-source-witness.json').read_bytes())
data = {}
for model in ('llada', 'sdar'):
    for path in sorted((root / model).glob('*-summary.json')):
        raw = path.read_bytes()
        audit = json.loads(raw)
        assert audit['script_sha256'] == '396c068108722cd32b10ccc3e845a700c6f51a444861d71ee1443f1b5127d80d'
        if model == 'llada':
            tag = Path(audit['input']).stem
            assert llada_witness[tag]['adapted'] == audit['input_sha256'], tag
            source_hash = llada_witness[tag]['raw']
        else:
            tag = Path(audit['input']).parents[1].name
            source_hash = audit['input_sha256']
        assert tag.startswith(f'mixedq-{model}-gsm8k-bs') and tag not in data, tag
        data[tag] = dict(audit['counts'], source_sha256=source_hash,
                         audit_receipt_sha256=sha256(raw).hexdigest())
print(json.dumps(data))
"""

METRICS = {
    "gsm8k": (("official_strict_accuracy", "correct"), ("numeric_audit_v1_accuracy", "normalized")),
    "humaneval": (("raw_pass_at_1", "raw_pass"), ("audit_pass_at_1", "audit_pass")),
    "mbpp": (("raw_pass_at_1", "raw_pass"), ("audit_pass_at_1", "audit_pass")),
    "ifeval": (("prompt_strict", "prompt_strict"), ("prompt_loose", "prompt_loose")),
}


def join(throughput, scores, gsm_audits):
    with throughput.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 72
    for row in rows:
        model, dataset, batch = (row[key] for key in ("model", "dataset", "batch"))
        tag = f"mixedq-{model}-{dataset}-bs{batch}"
        if tag not in scores:
            continue
        score = scores[tag]
        assert (score["model"], score["dataset"], score["batch"]) == (model, dataset, int(batch)), tag
        assert score["measured_requests"] == int(row["count"]), tag
        assert score["manifest_sha256"] == row["input_file_sha256"], tag
        n = score["scored_requests"]
        audit_receipt_hash = ""
        if dataset == "gsm8k":
            audit = gsm_audits[tag]
            assert audit["source_sha256"] == score["measurement_outputs_sha256"], tag
            assert (audit["total"], audit["strict"]) == (n, score["correct"]), tag
            score = dict(score, normalized=audit["normalized"])
            audit_receipt_hash = audit["audit_receipt_sha256"]
        result = {key: row[key] for key in ("model", "dataset", "batch")}
        result.update(measured_requests=row["count"], scored_requests=n, warmup_requests=row["warmup"])
        for prefix, (metric, key) in zip(("primary", "secondary"), METRICS[dataset]):
            passed = score[key]
            assert type(passed) is int and 0 <= passed <= n, tag
            result.update({f"{prefix}_metric": metric, f"{prefix}_passed": passed,
                           f"{prefix}_score_pct": round(100 * passed / n, 6)})
        result.update({key: row[key] for key in ("output_tokens", "global_tok_s", "decode_cuda_tok_s")})
        result.update({key: score[key] for key in ("manifest_sha256", "measurement_outputs_sha256",
                                                   "first_pass_outputs_sha256", "score_receipt_sha256")})
        result["numeric_audit_receipt_sha256"] = audit_receipt_hash
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--audit-root", required=True)
    parser.add_argument("--throughput", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "n33", "python3", "-", args.root]
    remote = json.loads(subprocess.check_output(command, input=REMOTE, text=True))
    audit_command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "n164", "python3", "-", args.audit_root]
    audits = json.loads(subprocess.check_output(audit_command, input=READ_NUMERIC_AUDITS, text=True))
    assert len(audits) == 18
    records = list(join(args.throughput, remote["data"], audits))
    print(f"{len(records)}/72 score receipts verified, scorer exit={remote['exit']}")
    for row in records:
        if row["batch"] == "64":
            print(row["model"], row["dataset"], row["primary_passed"], row["secondary_passed"],
                  f"/{row['scored_requests']}")
    if len(records) == 72 and remote["exit"] == 0:
        tmp = args.csv.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(args.csv)


if __name__ == "__main__":
    main()
