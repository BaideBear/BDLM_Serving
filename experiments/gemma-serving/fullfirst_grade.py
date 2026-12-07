"""Score archived FIFO outputs, removing only a leading empty Gemma thought channel."""
import argparse
import json
from collections import Counter
from pathlib import Path

from bdlm_serving.evaluation.scoring import score
from .fifo_contract import build_fifo_contract, load_extension90_snapshot


def answer_ids(ids, prefix):
    return ids[len(prefix):] if prefix and ids[:len(prefix)] == prefix else ids


def main():
    from transformers import AutoProcessor
    p = argparse.ArgumentParser()
    for key in ("old", "trial", "corpus", "checkpoint"):
        p.add_argument(key, type=Path)
    p.add_argument("bs", type=int)
    args = p.parse_args()
    tasks, sha = load_extension90_snapshot(args.corpus)
    tok = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True).tokenizer
    prefix = tok.encode("<|channel>thought\n<channel|>", add_special_tokens=False)
    assert tok.decode(prefix, skip_special_tokens=False) == "<|channel>thought\n<channel|>"
    contract = build_fifo_contract(tasks, tok, batch_size=args.bs, corpus_manifest_sha256=sha)
    tasks = {row["index"]: row for row in tasks}
    audit = json.loads((args.trial / "comparison.json").read_text())
    grades = {}
    out = {}
    for name, directory in (("old", args.old), ("first_B", args.trial)):
        x = json.loads((directory / f"{args.bs}-measurement.json").read_text())
        assert x["contract_sha256"] == contract.contract_sha256 and x["status"] == "complete"
        stats = Counter()
        paired = {}
        for req, result in zip(contract.measurement_requests[:90], x["results"][:90], strict=True):
            assert req.rid == result["rid"] and req.task_index not in paired
            ids = result["output_ids"]
            task = tasks[req.task_index]
            clean = answer_ids(ids, prefix)
            stats["empty_channels_removed"] += int(len(clean) < len(ids))
            a = score(tok.decode(clean, skip_special_tokens=True), task)
            paired[req.task_index] = int(a["correct"])
            stats[task["dataset"] + "_correct"] += paired[req.task_index]
            if task["dataset"] == "mmlu":
                stats["mmlu_valid_format"] += a["extracted"] is not None
        assert len(paired) == 90
        stats["quality90"] = sum(paired.values())
        stats["legacy_quality90"] = audit[name]["quality90"]
        grades[name] = paired
        out[name] = stats
    out["quality_pairs"] = Counter(f"{v}to{grades['first_B'][k]}" for k, v in grades["old"].items())
    print(json.dumps(out))


if __name__ == "__main__":
    main()
