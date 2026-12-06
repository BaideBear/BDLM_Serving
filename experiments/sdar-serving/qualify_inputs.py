"""Reproduce the LLaDA finite FIFO text order using the SDAR B32 tokenizer."""
import argparse
from dataclasses import dataclass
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


FROZEN_IDS_SHA256 = "8ebfa62af96cd5551805b5f36dd02e49ace365f0178496128f84f529ebf32310"
SDAR_OUTPUT_CAP = 512
SDAR_SEED = 20261206
SDAR_COHORT = "extension90"


@dataclass(frozen=True)
class FrozenSdarInputs:
    """Typed frozen inputs: ordered raw token ids, never re-rendered later."""

    ordered_ids: tuple[tuple[int, ...], ...]
    output_cap: int
    seed: int
    ordered_ids_sha256: str
    mask_id: int
    generation_eos_ids: tuple[int, ...]
    template_sha256: str
    shortest: int
    longest: int

    def __len__(self) -> int:
        return len(self.ordered_ids)


def order_frozen_ids(corpus, checkpoint, reference) -> FrozenSdarInputs:
    """Return the frozen SDAR B32 ids in LLaDA serving order, fully validated."""
    return _qualify(corpus, checkpoint, reference)[0]


def phase_requests(ordered_ids, phase, request_type):
    """Materialize the same FIFO clients for every backend; no selection policy."""
    counts = {"warmup": 256, "measurement": 2048}
    if len(ordered_ids) != 90 or phase not in counts:
        raise ValueError("expected 90 ordered prompts and a registered FIFO phase")
    if any(not ids or any(type(t) is not int or t < 0 or t == 151669 for t in ids)
           for ids in ordered_ids):
        raise ValueError("invalid prompt token IDs")
    fifo = import_module("experiments.gemma-serving.fifo_contract")
    prefix = "warm" if phase == "warmup" else "measure"
    return tuple(request_type(rid=f"sdar-fifo-{prefix}-{i:05d}",
                              input_ids=tuple(ordered_ids[i % 90]),
                              max_new_tokens=SDAR_OUTPUT_CAP, seed=fifo._request_seed(phase, i))
                 for i in range(counts[phase]))


def _qualify(corpus, checkpoint, reference):
    from transformers import AutoTokenizer

    fifo = import_module("experiments.gemma-serving.fifo_contract")
    tasks, corpus_sha = fifo.load_extension90_snapshot(corpus)
    tasks = fifo.llada_extension90_task_order(tasks)
    ref = json.loads(reference.read_bytes())
    if (ref["cap"], ref["seed"], ref["cohort"]) != (
        SDAR_OUTPUT_CAP, SDAR_SEED, SDAR_COHORT
    ):
        raise ValueError("not the frozen LLaDA serving reference")
    if [row[0] for row in ref["prompt_order"]] != [t["index"] for t in tasks]:
        raise ValueError("LLaDA prompt order mismatch")
    cfg = json.loads((checkpoint / "config.json").read_bytes())
    gen = json.loads((checkpoint / "generation_config.json").read_bytes())
    if cfg["architectures"] != ["SDARForCausalLM"] or gen["eos_token_id"] != [151645, 151643]:
        raise ValueError("unexpected architecture or generation EOS set")
    tok = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=True
    )
    if (tok.mask_token_id != 151669 or tok.convert_ids_to_tokens(151669) != tok.mask_token
            or tok.encode(tok.mask_token, add_special_tokens=False) != [151669]):
        raise ValueError("unexpected SDAR mask")
    ids = tuple(tuple(chat_ids(tok, task)) for task in tasks)
    digest = fifo.canonical_sha256([list(row) for row in ids])
    if digest != FROZEN_IDS_SHA256:
        raise ValueError("SDAR token IDs differ from the frozen B32 fixture")
    lengths = [len(row) for row in ids]
    inputs = FrozenSdarInputs(
        ordered_ids=ids,
        output_cap=ref["cap"],
        seed=ref["seed"],
        ordered_ids_sha256=digest,
        mask_id=int(tok.mask_token_id),
        generation_eos_ids=tuple(int(t) for t in gen["eos_token_id"]),
        template_sha256=sha256(tok.chat_template.encode()).hexdigest(),
        shortest=min(lengths),
        longest=max(lengths),
    )
    return inputs, dict(schema="sdar-b32-serving-inputs-v1", count=len(ids), output_cap=ref["cap"],
                        seed=ref["seed"], corpus_sha256=corpus_sha,
                        reference_sha256=sha256(reference.read_bytes()).hexdigest(),
                        ordered_text_sha256=fifo.canonical_sha256([t["prompt"] for t in tasks]),
                        ordered_ids_sha256=digest, shortest=inputs.shortest, longest=inputs.longest,
                        mask_token=tok.mask_token, mask_id=inputs.mask_id,
                        generation_eos_ids=gen["eos_token_id"], template_sha256=inputs.template_sha256)


def qualify(corpus, checkpoint, reference):
    return _qualify(corpus, checkpoint, reference)[1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "checkpoint", "reference"):
        p.add_argument(key, type=Path)
    print(json.dumps(qualify(**vars(p.parse_args())), sort_keys=True))
