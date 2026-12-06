"""Describe fresh native IBS prefill without changing any ids or masks."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np


@dataclass(frozen=True)
class PrefillSplit:
    prompt_rows: int
    model_input_rows: int
    predicted_block_start: int

    @property
    def generation_suffix(self):
        return slice(self.prompt_rows, self.model_input_rows)

    @property
    def trailing_block_generation_suffix(self):
        return slice(self.prompt_rows - self.predicted_block_start,
                     self.model_input_rows - self.predicted_block_start)


def read_initial_prefill(seq, expected_prompt, *, masked, unmasked):
    """Check the real native views. Suffix length is not an M2T or Q counter."""
    ids = seq.get_prefill_token_ids()
    mask = seq.get_prefill_dllm_mask()
    n, b, end = seq.num_valid_ids, seq.dllm_block_length, len(ids)
    if (seq.num_history_ids != 0 or seq.num_new_tokens != 0 or b <= 0 or n <= 0
            or n != len(expected_prompt) or end != seq.get_prefill_token_count()
            or end != ((n + b - 1) // b * b) or len(mask) != end):
        raise ValueError("not a fresh, complete native prompt prefill")
    if (not np.array_equal(ids[:n], expected_prompt) or
            not np.all(mask[:n] == unmasked) or not np.all(mask[n:] == masked)):
        raise ValueError("native prefill disagrees with original prompt or mask")
    return PrefillSplit(n, end, end - b)


def qualify(root):
    """Exercise real Optimus SchedulerSequenceDLLM on every registered input."""
    from lmdeploy.pytorch.config import DLLMConfig
    from lmdeploy.pytorch.messages import SchedulerSession, SequenceManager, SequenceMeta
    from lmdeploy.pytorch.strategies.dllm.sequence import DLLMSequenceStrategy, DLLM_MASKED, DLLM_UNMASKED
    # Sentinel is used only by the controller; this check never embeds it.
    strategy = DLLMSequenceStrategy(256, -1, enable_delayed_cache=True,
        dllm_config=DLLMConfig(block_length=256, chunk_size=256, chunked_decode_enabled=True,
                               enable_delayed_cache=True))
    manager = SequenceManager(SequenceMeta(block_size=16, strategy=strategy))
    from importlib import import_module
    mod = import_module("experiments.gemma-serving.fifo_contract")
    from transformers import AutoProcessor
    tasks, src = mod.load_extension90_snapshot(root/"runtime/response-extension-20261201/samples.json")
    tok = AutoProcessor.from_pretrained(root/"models/diffusiongemma-cd40195", local_files_only=True).tokenizer
    contract = mod.build_fifo_contract(tasks, tok, batch_size=8, corpus_manifest_sha256=src)
    results = {}
    for r in contract.measurement_requests:
        if r.task_index in results:
            continue
        session = SchedulerSession(r.ordinal, manager, None)
        seq = strategy.make_sequence(r.ordinal, session)
        seq.update_token_ids(np.array(r.input_ids, dtype=np.int64))
        split = read_initial_prefill(seq, r.input_ids, masked=DLLM_MASKED, unmasked=DLLM_UNMASKED)
        results[r.task_index] = (split.prompt_rows, split.model_input_rows - split.prompt_rows)
    lengths, suffix = zip(*results.values())
    assert len(lengths) == 90
    return dict(kind="native-controller-prefill-not-timing", unique_inputs=len(results),
                ordered_measurement_sha=contract.measurement_input_sha256,
                geometry_sha256=sha256(json.dumps(list(results.items())).encode()).hexdigest(),
                min_prompt=min(lengths), max_prompt=max(lengths),
                nonempty_suffix=sum(n > 0 for n in suffix), min_suffix=min(suffix), max_suffix=max(suffix))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root", type=Path)
    print(json.dumps(qualify(parser.parse_args().project_root)))
