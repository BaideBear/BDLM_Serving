"""Check all serving inputs against the BS64 reference before starting a timer."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .fifo_contract import GEMMA_IDS_SHA, apply_gemma_native_template, build_fifo_contract, canonical_sha256, llada_extension90_task_order, load_extension90_snapshot
else:
    from fifo_contract import GEMMA_IDS_SHA, apply_gemma_native_template, build_fifo_contract, canonical_sha256, llada_extension90_task_order, load_extension90_snapshot


# Actual submitted request manifests from the audited Mixed-Q runs. These
# hash inputs only; timing, outputs and the chosen concurrency are excluded.
PHASE_INPUTS = {
    "warmup": "82d9f59250ec2f46998d52cff016a7aa99592ff070578808b163321220f460ac",
    "measurement": "896af23daafa615b9e9100cb809cfa3d9dde856c011af8c109cacb391cd6f040",
}


def load_frozen_contract(corpus, checkpoint, batch_size):
    from transformers import AutoProcessor

    tasks, source = load_extension90_snapshot(corpus)
    tokenizer = AutoProcessor.from_pretrained(checkpoint, local_files_only=True).tokenizer
    contract = build_fifo_contract(tasks, tokenizer, batch_size=batch_size, corpus_manifest_sha256=source)
    for phase, expected in PHASE_INPUTS.items():
        rows = getattr(contract, f"{phase}_requests")
        digest = canonical_sha256([dict(rid=r.rid, input_ids=r.input_ids, seed=r.seed,
                                        max_new_tokens=r.max_new_tokens, arrival_ns=0) for r in rows])
        if digest != expected:
            raise ValueError(f"{phase} differs from measured Gemma input manifest: {digest}")
    return contract


def qualify(corpus, checkpoint, reference):
    from transformers import AutoProcessor, AutoTokenizer

    tasks, corpus_sha = load_extension90_snapshot(corpus)
    tasks = llada_extension90_task_order(tasks)
    ref = json.loads(reference.read_bytes())
    if (ref["cap"], ref["seed"], ref["cohort"]) != (512, 20261206, "extension90"):
        raise ValueError("not the registered LLaDA serving fixture")
    if [t["index"] for t in tasks] != [i for i, _ in ref["prompt_order"]]:
        raise ValueError("text order differs from the archived run")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    ids = []
    for task in tasks:
        tokens = apply_gemma_native_template(tokenizer, task["prompt"])
        data = processor.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        if list(tokens) != data["input_ids"][0].tolist():
            raise ValueError(f"processor mismatch at {task['index']}")
        ids.append(tokens)
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if digest != GEMMA_IDS_SHA:
        raise ValueError("different tokenized Gemma FIFO inputs")
    return dict(corpus_sha256=corpus_sha, ordered_input_ids_sha256=digest,
                prompts=len(ids), shortest=min(map(len, ids)), longest=max(map(len, ids)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "checkpoint", "reference"):
        parser.add_argument(name, type=Path)
    print(json.dumps(qualify(**vars(parser.parse_args())), sort_keys=True))
