"""Reproduce the LLaDA finite FIFO text order using the SDAR B32 tokenizer."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path


def chat_ids(tok, task):
    msgs = [{"role": "user", "content": task["prompt"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    rows = tok.encode(text, add_special_tokens=False)
    direct = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                     return_dict=False)
    if not rows or rows != direct:
        raise ValueError(f"chat input mismatch at task {task['index']}")
    return rows


def qualify(corpus, checkpoint, reference):
    from transformers import AutoTokenizer

    fifo = import_module("experiments.gemma-serving.fifo_contract")
    tasks, corpus_sha = fifo.load_extension90_snapshot(corpus)
    tasks = fifo.llada_extension90_task_order(tasks)
    ref = json.loads(reference.read_bytes())
    if (ref["cap"], ref["seed"], ref["cohort"]) != (512, 20261206, "extension90"):
        raise ValueError("not the LLaDA serving reference")
    if [row[0] for row in ref["prompt_order"]] != [t["index"] for t in tasks]:
        raise ValueError("LLaDA prompt order mismatch")

    cfg = json.loads((checkpoint / "config.json").read_bytes())
    gen = json.loads((checkpoint / "generation_config.json").read_bytes())
    if cfg["architectures"] != ["SDARForCausalLM"] or gen["eos_token_id"] != [151645, 151643]:
        raise ValueError("unexpected architecture or generation EOS set")
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                        trust_remote_code=True)
    mask = tok.mask_token_id
    if (mask != 151669 or tok.convert_ids_to_tokens(mask) != tok.mask_token or
            tok.encode(tok.mask_token, add_special_tokens=False) != [mask]):
        raise ValueError("MASK does not round-trip to one SDAR token")
    ids = [chat_ids(tok, task) for task in tasks]
    digest = fifo.canonical_sha256(ids)
    if digest != "8ebfa62af96cd5551805b5f36dd02e49ace365f0178496128f84f529ebf32310":
        raise ValueError("SDAR token IDs differ from the frozen B32 serving fixture")
    return dict(schema="sdar-b32-serving-inputs-v1", count=len(ids), output_cap=ref["cap"],
                seed=ref["seed"], corpus_sha256=corpus_sha,
                reference_sha256=sha256(reference.read_bytes()).hexdigest(),
                ordered_text_sha256=fifo.canonical_sha256([t["prompt"] for t in tasks]),
                ordered_ids_sha256=digest,
                shortest=min(map(len, ids)), longest=max(map(len, ids)),
                mask_token=tok.mask_token, mask_id=mask, generation_eos_ids=gen["eos_token_id"],
                template_sha256=sha256(tok.chat_template.encode()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "checkpoint", "reference"):
        p.add_argument(key, type=Path)
    print(json.dumps(qualify(**vars(p.parse_args())), sort_keys=True))
