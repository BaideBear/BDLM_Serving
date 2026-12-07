from importlib import import_module
from types import SimpleNamespace as NS

import pytest

mod = import_module("experiments.sdar-serving.optimus_counters")

def test_fifo_admits_in_order_but_allows_native_execution_reordering():
    runner = NS(plan=[NS(rid=r) for r in "abc"], admit_order=list("abc"), batch_size=2,
                client_dispatches=[
                    dict(admitted=list("ab"), completed=["b"], pending=1, active_before_wait=2),
                    dict(admitted=["c"], completed=list("ca"), pending=0, active_before_wait=2)])
    check = mod.Runner._admission_order_problems
    assert check(runner, list("bac")) == []
    assert check(runner, list("bc"))
    runner.client_dispatches[0]["completed"] = ["c"]
    assert check(runner, list("abc"))


def create(prefill, sizes, history, indices, packed_sizes):
    return NS(is_decoding=not prefill, seq_length=sizes, history_lengths=history,
              processing_indices=indices, processing_q_lens=packed_sizes,
              model_metas=[None, {"original": 1}])


def result(sizes, positions, rows=None):
    return dict(seq_length=sizes, position_ids=positions,
                hidden_states=NS(shape=(1, len(positions) if rows is None else rows, 8)))


def run_forward(batches, forwards, inputs, output):
    messages = [NS(seq_id=4, session_id=7), NS(seq_id=15, session_id=8)]
    old_metas = inputs.model_metas
    batches._record(messages, not inputs.is_decoding, inputs)
    assert inputs.model_metas is old_metas
    assert old_metas == [None, {"original": 1}]
    module = NS(model_forward=lambda model, inputs: output)
    original = module.model_forward
    forwards.install(module)
    try:
        # The real engine transfers inputs to a new device-side object.
        clone = NS(**vars(inputs))
        assert module.model_forward(None, clone) is output
    finally:
        forwards.uninstall()
    assert module.model_forward is original


def test_ragged_decode_and_prompt_suffix_at_model_return():
    batches = mod.BatchTap({7: 3, 8: 5})
    forwards = mod.ForwardTap(batches)
    pre = create(True, [5, 5], [0, 0], None, None)
    run_forward(batches, forwards, pre, result([5, 5], [0,1,2,3,4]*2))
    batches.attach_m2t(pre, {4: 1, 15: 0})
    dec = create(False, [32, 32], [0, 32], [2, 6, 9, 0], [3, 1])
    run_forward(batches, forwards, dec, result([3, 1], [2, 6, 9, 32]))
    batches.attach_m2t(dec, {4: 0, 15: 1})
    assert not forwards.errors
    assert forwards.records[1].physical_rows == 64  # incoming, before gather
    assert forwards.decoder_by_forward[0].rows_by_seq == {4: 2, 15: 0}
    assert forwards.decoder_by_forward[1].rows_by_seq == {4: 3, 15: 1}
    runner = mod.Runner(None, [], batch_size=2, batch_tap=batches, forward_tap=forwards)
    runner._rid_by_session = lambda: {7: "x", 8: "y"}
    waves = runner.build_waves()
    assert [(w["q"], w["m2t"], w["active"]) for w in waves] == [(2, 1, 1), (4, 1, 2)]
    assert forwards.audit({"waves": waves}) == dict(
        model_calls=2, packed_model_rows=14, prompt_rows=8, decoder_rows=6,
        m2t=2, decoder_forwards=2)
    del batches.m2t_by_forward[0][15]
    with pytest.raises(ValueError):
        forwards.audit({"waves": waves})


@pytest.mark.parametrize("out", [
    result([3, 1], [2, 9, 6, 32]),   # same Q, wrong positions
    result([1, 3], [2, 6, 9, 32]),   # same sum, wrong owners
    result([3, 1], [2, 6, 9, 32], rows=64),  # dense hidden states
    result([3, 1], [2, 6, 9]),
])
def test_disagreement_is_not_a_valid_measurement(out):
    batches = mod.BatchTap({7: 3, 8: 5})
    forwards = mod.ForwardTap(batches)
    run_forward(batches, forwards, create(False, [32,32], [0,32], [2,6,9,0], [3,1]), out)
    with pytest.raises(ValueError, match="observation error"):
        forwards.audit({"waves": []})


def test_last_block_is_used_before_prefill_rollover():
    msg = NS(dllm_block_length=32, dllm_mask=[7]*80 + [1]*12 + [0]*20)
    assert mod.UnmaskTap._mask_list(msg) == [1]*12 + [0]*20


def test_installed_optimus_ragged_gather_on_cpu():
    """Optional on laptops; run with the pinned upstream on n164."""
    pytest.importorskip("lmdeploy.pytorch.model_inputs")
    check = import_module("experiments.sdar-serving.check_optimus_rows").check
    assert check()["dispatch_rows"] == 64
