"""Tests of the A1 OPEN32-specific gate and paid-transaction contracts."""
import json

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_bridge256_argmax import (
    B, OPEN_ROUTE, OPEN_ROWS, BridgeArgmaxError, open_event_contract, signal_offer,
)
from experiments.t2t.serving_slots.ordered_p.gemma_bridge256_argmax_lqual import (
    EARLY_WITNESSES, FULL_WITNESSES, REQUIRED_WITNESSES, layer_visibility, verify_qualification,
)


def offer(**overrides):
    args = dict(arm="L", step=5, head=0, origin=17, unresolved=64,
                cap_blocks=4, has_clean_snapshot=True)
    args.update(overrides)
    return signal_offer(**args)


def test_open_grant_uses_absolute_starts_and_repeats_for_another_block():
    tok, sig = offer()
    assert (tok.block_start, tok.parent_start, tok.parent_version, tok.after_F) == (273, 17, 5, 5)
    assert sig["unresolved"] == B//4 and sig["kind"] == "tail"
    assert offer(opened={tok.block_start}) == (None, None)
    nxt, _ = offer(head=1, opened={tok.block_start})
    assert nxt.block_start == 529


@pytest.mark.parametrize("kw", (
    {"arm": "S"}, {"arm": "D"}, {"head": 3}, {"unresolved": 65}, {"unresolved": 0},
    {"has_clean_snapshot": False}, {"head_advanced": True}, {"tail_exists": True},
    {"accepted_ids": [17], "eos": [17]},
))
def test_tail_gate_fails_closed(kw):
    assert offer(**kw) == (None, None)


def test_d_is_post_encoder_not_tail():
    tok, sig = offer(arm="D", head_advanced=True, head=3, unresolved=B,
                     has_clean_snapshot=False)
    assert tok.kind == sig["kind"] == "boundary"
    assert tok.block_start == 17+3*B and tok.parent_start == 17+2*B
    assert offer(arm="D", head_advanced=True, head=3, unresolved=64) == (None, None)


def test_open_receipt_rejects_shifted_position_and_hidden_encoder():
    tok, _ = offer()
    event = dict(route=OPEN_ROUTE, offer=OPEN_ROWS, q=OPEN_ROWS, decoder_Q=OPEN_ROWS,
                 decoder_F=1, generation_F=1, physical_generation_Q=OPEN_ROWS,
                 encoded=False, encoder_F=0, encoder_Q=0, bridge={"kind": "tail"},
                 positions=list(range(tok.block_start, tok.block_start+OPEN_ROWS)))
    for k in ("sampler_age", "initialized", "accepted", "dirty"):
        event[f"head_{k}_before"] = event[f"head_{k}_after"] = 1
    open_event_contract(event, target_ordinal=1, origin=17)
    with pytest.raises(BridgeArgmaxError, match="cold successor"):
        open_event_contract(event, target_ordinal=1, origin=18)
    with pytest.raises(BridgeArgmaxError, match="physical bill"):
        open_event_contract(dict(event, encoder_F=1), target_ordinal=1, origin=17)
    with pytest.raises(BridgeArgmaxError, match="dirty"):
        open_event_contract(dict(event, head_dirty_after=0), target_ordinal=1, origin=17)


def test_visibility_rejects_missing_layer_or_unexpected_key():
    layers = {i: dict(head_visible=193, head_masked=63, own_visible=32, prefix=251)
              for i in range(30)}
    event = dict(epoch=251, layer_visibility=layers,
                 projection_widths={str(i): [32] for i in range(85)})
    layer_visibility(event, 193, 63)
    layers[0]["head_visible"] += 1
    with pytest.raises(BridgeArgmaxError, match="layer visibility"):
        layer_visibility(event, 193, 63)
    del layers[0]
    with pytest.raises(BridgeArgmaxError, match="layer visibility"):
        layer_visibility(event, 193, 63)


def test_frozen_launch_requires_complete_matching_s_and_l(tmp_path):
    gpu, six = "GPU-example", (0, 10, 20, 1, 11, 21)
    sources = {"gemma_bridge256_argmax_request.py": "same-source"}
    s = [dict(kind="start", gpu=gpu, sources=sources),
         *(dict(kind="case", index=i, checks={"ids": True}, s_ids_sha="ids", input_sha="in")
           for i in six),
         dict(kind="complete", multiple_blocks=3)]
    l = [dict(kind="start", gpu=gpu, sources=sources),
         dict(kind="controlled_safety_witness", controlled=True, scored=False,
              delivered_ids=[1], open_F=1, open_Q=32, rebuild_F=0,
              generation_encoder_F=0, counts={"early_eos_discard": 1}),
         *(dict(kind="case", index=i, arms={"S": {"ids_sha": "ids", "input_sha": "in"}})
           for i in six + EARLY_WITNESSES + FULL_WITNESSES),
         dict(kind="complete", mode="qualify", causal=True, sources=sources,
              witnesses=dict.fromkeys(REQUIRED_WITNESSES, 1))]
    ll, ss = tmp_path / "l", tmp_path / "s"

    def write(p, entries):
        p.write_text("\n".join(json.dumps(x, separators=(",", ":")) for x in entries))

    write(ss, s)
    write(ll, l)
    verify_qualification(ll, ss, sources, gpu, six)
    l[-1]["witnesses"]["early_eos_discard"] = 0
    write(ll, l)
    with pytest.raises(BridgeArgmaxError, match="did not complete"):
        verify_qualification(ll, ss, sources, gpu, six)
    l[-1]["witnesses"]["early_eos_discard"] = 1
    l[2]["arms"]["S"]["ids_sha"] = "wrong"
    write(ll, l)
    with pytest.raises(BridgeArgmaxError, match="Frozen S"):
        verify_qualification(ll, ss, sources, gpu, six)
