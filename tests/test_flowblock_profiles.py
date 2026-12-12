from types import SimpleNamespace

import pytest

from bdlm_serving.methods.flowblock.profiles import WINDOW, profile_for


@pytest.mark.parametrize("model", ["llada", "sdar"])
def test_public_default_is_shared_by_both_model_bindings(model):
    assert WINDOW == 2
    config = profile_for(model)
    assert (config.confidence, config.spawn) == (.5, .6)


@pytest.mark.parametrize("model", ["llada", "sdar"])
def test_two_physical_blocks_when_gate_closed_and_at_cap(model):
    pytest.importorskip("torch")
    from bdlm_serving.methods.flowblock.w2 import B, Request
    from bdlm_serving.runtime.mixedq_srt import prompt_prefill_end

    request = SimpleNamespace(rid="two-blocks", input_ids=(5,) * 7, max_new_tokens=32, seed=0)
    state = Request(request, 63, (62,), {62, 63}, model, "cpu")
    assert prompt_prefill_end(state) == B
    state.finish_prefill(B)

    first = state.select()
    assert first.rows == tuple(range(2 * B))
    assert first.sampled == tuple(range(B))
    state.settle(first, [(tuple(state.ids[:7] + [8] * (B - 7)), True, 0, 0.0)])
    assert set(state.ctrl.initialized) == set(first.sampled)
    final = state.select()
    assert final.rows == tuple(range(B, 3 * B))
    assert final.end == state.end + B
    assert final.sampled == tuple(range(B, 2 * B))
    state.settle(final, [((9,) * B, True, 0, 0.0)])

    assert state.output() == ((8,) * 25 + (9,) * 7, "cap")
    assert state.decoder_q == 4 * B


def test_gate_changes_only_the_blocks_that_settle():
    pytest.importorskip("torch")
    from bdlm_serving.methods.flowblock.w2 import B, Request

    request = SimpleNamespace(rid="open-right", input_ids=(5,) * B, max_new_tokens=96, seed=0)
    state = Request(request, 63, (62,), {62, 63}, "llada", "cpu")
    state.finish_prefill(B)
    first = state.select()
    state.settle(first, [((63,) * B, False, 0, 0.6)])
    opened = state.select()
    assert opened.rows == first.rows
    assert opened.sampled == opened.rows


def test_stock_delivery_includes_decoded_mask_padding():
    from tools.mixedq_flowblock_speed import delivered_ids

    short = [3, 7, 8, 9, 10, 11, 12]
    long = [4, 5, 6, 11, 12, 62, 13]
    assert delivered_ids(short, prompt_length=1, eos=62, cap=3) == [7, 8, 9]
    assert delivered_ids(long, prompt_length=3, eos=62, cap=3) == [11, 12]
