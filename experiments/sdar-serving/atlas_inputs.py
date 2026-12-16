"""Freeze SDAR B32 atlas inputs on the cluster without loading model weights."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from bdlm_serving.evaluation.response_extension import file_sha, load_tasks
from .qualify_inputs import chat_ids


ORDERED_IDS_SHA = "78eb5cb4bb009f2fc188ed5386aa4bc6abe75d4aba1c0a769e60b1f06ee0a493"


def qualify(original, extension, checkpoint):
    from transformers import AutoTokenizer

    if (json.loads((checkpoint / "config.json").read_text())["architectures"] or [None])[0] \
            not in ("SDARForCausalLM", "SDARMoeForCausalLM"):
        raise ValueError("not an SDAR checkpoint")
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=True)
    if tok.mask_token_id != 151669:
        raise ValueError("unexpected SDAR mask")
    rows = []
    tokenized = []
    for cohort, path in (("frozen90", original), ("extension90", extension)):
        for index, task in load_tasks(path, cohort).items():
            ids = chat_ids(tok, task)
            tokenized.append(ids)
            rows.append(dict(index=index, cohort=cohort, task_id=task["task_id"],
                             dataset=task["dataset"], seed=task["seed"], length=len(ids),
                             input_sha256=digest(ids)))
    if ([r["index"] for r in rows] != list(range(180)) or
            len({(r["dataset"], r["task_id"]) for r in rows}) != 180 or
            len({r["input_sha256"] for r in rows}) != 180):
        raise ValueError("atlas inputs overlap or are out of order")
    counts = dict(Counter(r["dataset"] for r in rows))
    if counts != dict(gsm8k=30, math500=30, humaneval=30, mbpp=30, mmlu=60):
        raise ValueError("unexpected dataset counts")
    ordered_sha = digest(tokenized)
    if ordered_sha != ORDERED_IDS_SHA:
        raise ValueError("SDAR atlas input tokens differ from the frozen n164 fixture")
    return dict(schema="sdar-b32-atlas-inputs-v1", gpu_executed=False,
                paths=["native", "flow2", "uniform"], planned_trajectories=3*len(rows),
                config_sha256=file_sha(checkpoint / "config.json"),
                template_sha256=sha256(tok.chat_template.encode()).hexdigest(),
                source_sha256=[file_sha(original), file_sha(extension)], counts=counts,
                ordered_ids_sha256=ordered_sha, entries=rows)


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "extension", "checkpoint"):
        p.add_argument(arg, type=Path)
    print(json.dumps(qualify(**vars(p.parse_args())), sort_keys=True))
