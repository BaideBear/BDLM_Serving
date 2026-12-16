"""Score the frozen five-shot GSM8K arm with the paper's numeric audit of the first answer.

The judge runs on the offline scorer host with the same three trusted files as
the archived GSM8K results: the frozen workload, the official dataset.py
is_correct and audit_numeric.py. `score.py` stays byte-identical to the
main-table judge for the other seven tasks.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

from protocol import checked_manifest, digest, encoded, jsonlines

TRUSTED = {
    "workload": "ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67",
    "official": "c22b81bccaaebfd1123be296e8b3c3dca3ddc704c46b70bf4a50603bb627e197",
    "numeric": "396c068108722cd32b10ccc3e845a700c6f51a444861d71ee1443f1b5127d80d",
}
REMOTE = r"""
from hashlib import sha256
from pathlib import Path
import json, sys
root = Path('/data0/gs/mixedq-n33-20261209/runs')
code = root / 'sdar-dynamic-selftest-134638-main'
inputs = root / 'flowblock-w2-20261211/quality-inputs'
digest = lambda p: sha256(Path(p).read_bytes()).hexdigest()
assert digest(inputs / 'gsm8k.json') == WORKLOAD and digest(inputs / 'gsm8k_dataset.py') == OFFICIAL
assert digest(code / 'release/sdar_gsm/audit_numeric.py') == NUMERIC
sys.path.insert(0, str(code))
from release.gsm8k_workload import score_offline, load_official_scorer
from release.sdar_gsm import audit_numeric
assert Path(audit_numeric.__file__).resolve() == (code / 'release/sdar_gsm/audit_numeric.py').resolve()
samples, answers = json.load(sys.stdin)
frozen = json.loads((inputs / 'gsm8k.json').read_text())
reference = {r['task_id']: r['reference'] for r in frozen['samples']}
assert [s['task_id'] for s in samples] == [r['task_id'] for r in frozen['samples']] == [a['task_id'] for a in answers]
assert all(s['reference'] == reference[s['task_id']] for s in samples)
strict = score_offline(frozen, answers, inputs / 'gsm8k_dataset.py')
judge = load_official_scorer(inputs / 'gsm8k_dataset.py')
audit, rules = {}, {}
for answer in answers:
    rule, number = audit_numeric.extract(answer['completion'])
    audit[answer['task_id']] = bool(judge('#### ' + number if number is not None else '',
                                        {'answer': reference[answer['task_id']]}))
    rules[answer['task_id']] = rule
marks = {row['task_id']: row['correct'] for row in strict['results']}
assert sum(marks.values()) == strict['correct']
print(json.dumps([audit, marks, rules, {**TRUSTED, 'metric': strict['metric']}]))
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = json.loads((args.run / "quality-evidence.json").read_text())
    assert not evidence["smoke"] and evidence["method"] == "mixedq" and evidence["model"] == "llada21"
    manifest = checked_manifest(args.manifest, evidence["manifest_sha256"])
    assert manifest["task"] == "gsm8k" and manifest["count"] == 1319
    assert manifest["source"]["sha256"] == TRUSTED["workload"]
    first = args.run / "first-pass.jsonl"
    assert digest(first) == evidence["outputs_sha256"]
    answers = jsonlines(first)
    assert len(answers) == evidence["count"]
    assert [row["task_id"] for row in answers] == [row["task_id"] for row in manifest["samples"]]
    stripped = [dict(task_id=row["task_id"], completion=row["text"]) for row in answers]
    payload = [dict(task_id=row["task_id"], reference=row["reference"]) for row in manifest["samples"]]
    program = ("import json\nTRUSTED = json.loads(%r)\n" % json.dumps(TRUSTED)
              + "WORKLOAD, OFFICIAL, NUMERIC = TRUSTED['workload'], TRUSTED['official'], TRUSTED['numeric']\n"
              + REMOTE)
    command = ["ssh", "-o", "ConnectTimeout=10", "n33",
               "/data0/gs/mixedq-n33-20261209/venv/bin/python -B -c " + shlex.quote(program)]
    reply = subprocess.run(command, input=json.dumps([payload, stripped]), capture_output=True, text=True, timeout=1800)
    if reply.returncode:
        raise RuntimeError(reply.stderr[-1500:])
    audit, strict, rules, diagnostics = json.loads(reply.stdout)
    ids = {row["task_id"] for row in answers}
    assert set(audit) == set(strict) == set(rules) == ids
    rows = [dict(task_id=row["task_id"], correct=audit[row["task_id"]], secondary=strict[row["task_id"]],
                 extraction=rules[row["task_id"]], empty=not row["text"].strip(),
                 generated_tokens=len(row["output_ids"]), stop=row["stop"]) for row in answers]
    summary = dict(evidence, scoring_metric="GSM8K numeric audit of first answer",
                   scorer="official dataset.py is_correct on the audited final number (audit_numeric v1)",
                   correct=sum(row["correct"] for row in rows), total=len(rows),
                   secondary_correct=sum(row["secondary"] for row in rows),
                   empty=sum(row["empty"] for row in rows),
                   at_cap=sum(row["generated_tokens"] >= evidence["cap"] for row in rows),
                   rows=rows, judge_sha256=digest(Path(__file__)), code_execution=diagnostics)
    args.output.write_bytes(encoded(summary))


if __name__ == "__main__":
    main()
