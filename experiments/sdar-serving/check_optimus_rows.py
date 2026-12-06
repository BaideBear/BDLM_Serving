"""Preflight the pinned Optimus input transport and gather without a GPU."""
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS


def check():
    import torch
    from lmdeploy.pytorch import model_inputs as native

    counters = import_module("experiments.sdar-serving.optimus_counters")
    inputs = native.ModelInputs(
        input_ids=torch.arange(64)[None], seq_length=torch.tensor([32, 32]),
        history_lengths=torch.tensor([0, 32]), block_offsets=torch.zeros(2, 1),
        is_decoding=True, num_ignored_history=torch.zeros(2), max_q_seqlen=32,
        max_kv_seqlen=64, sum_kv_seqlen=96, model_metas=[None, None],
        processing_indices=torch.tensor([2, 6, 9, 0]),
        processing_q_lens=torch.tensor([3, 1]))
    batches = counters.BatchTap({7: 3, 8: 5})
    batches._record([NS(seq_id=4, session_id=7), NS(seq_id=15, session_id=8)], False, inputs)
    copy = inputs.to_device("cpu")
    if copy is inputs or copy.model_metas is not inputs.model_metas:
        raise ValueError("native to_device identity transport changed")
    _, positions = native.StepContext.get_mask_and_position_ids(copy)
    gather = native._build_flat_absolute_indices(
        copy.seq_length, copy.processing_q_lens, copy.processing_indices)
    selected = positions.reshape(-1).index_select(0, gather)
    _, dispatch, expected = batches.pending_positions[id(copy.model_metas)]
    step = counters.observed_geometry(dispatch, dict(seq_length=copy.processing_q_lens,
        position_ids=selected, hidden_states=NS(shape=(1, selected.numel(), 8))),
        expected, batches.prompts)
    if selected.tolist() != [2, 6, 9, 32] or step.rows_by_seq != {4: 3, 15: 1}:
        raise ValueError("native gather does not reproduce per-request Q")
    return dict(source=str(Path(native.__file__).resolve()), device="cpu",
                model_executed=False, dispatch_rows=inputs.input_ids.numel(),
                gather_positions=selected.tolist(), q_by_seq=step.rows_by_seq)


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
