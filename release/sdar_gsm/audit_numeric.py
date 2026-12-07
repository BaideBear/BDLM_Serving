"""Offline diagnostic only. Never replaces the official raw-completion score."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from release.gsm8k_workload import load_official_scorer
from .cli import _tokenizer
from .scoring import first_pass_rows, load_jsonl
from .workload import load_workload


NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
PATTERNS = (
    ("hash", re.compile(r"####\s*\$?\s*(" + NUMBER + ")")),
    ("boxed", re.compile(r"\\boxed\s*\{\s*\\?\$?\s*(" + NUMBER + r")\s*\}")),
    ("answer_is", re.compile(r"\banswer\s+is\s*:?\s*\\?\$?\s*(" + NUMBER + ")", re.I)),
    ("last_number", re.compile("(" + NUMBER + ")")),
)


def extract(text):
    for name, pattern in PATTERNS:
        matches = pattern.findall(text)
        if matches:
            return name, matches[-1].replace(",", "")
    return "missing", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("workload", "checkpoint", "scorer", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    workload = load_workload(args.workload)
    judge = load_official_scorer(args.scorer)
    tokenizer = _tokenizer(args.checkpoint)
    args.output.mkdir(exist_ok=False)
    for i, path in enumerate(args.inputs):
        rows, missing, extra = first_pass_rows(workload, load_jsonl(path))
        if missing or extra:
            raise ValueError("incomplete first pass")
        counts = Counter()
        with (args.output / f"{i}-rows.jsonl").open("x") as out:
            for sample in workload.samples:
                ids = rows[sample.task_id]["output_ids"]
                text = tokenizer.decode(ids, skip_special_tokens=True)
                rule, number = extract(text)
                gt = {"answer": sample.reference}
                strict = bool(judge(text, gt))
                normalized = bool(judge("#### " + number if number is not None else "", gt))
                counts.update({"total": 1, "strict": strict, "normalized": normalized,
                               rule + "_uses": 1, rule + "_correct": normalized})
                print(json.dumps(dict(task_id=sample.task_id, rule=rule, number=number,
                                      strict=strict, normalized=normalized)), file=out)
        result = dict(schema="gsm8k-numeric-audit-v1", index=i, input=str(path),
                      input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      counts=counts)
        (args.output / f"{i}-summary.json").write_text(json.dumps(result, indent=2))
        print(i, path, dict(counts), flush=True)


if __name__ == "__main__":
    main()
