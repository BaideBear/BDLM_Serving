import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_s_headroom import account, phases


def test_origin_is_prompt_length_and_encoder_is_not_an_offer():
    pos = [[31, 32], [32], [287, 288]]
    c = account(2, pos, dict(decoder_F=3, decoder_Q=5, encoder_F=1, F=4))
    assert c["all"]["unused"] == c["continued_blocks"]["unused"] == 1
    assert c["final_block"]["offered"] == 2


def test_cross_block_call_cannot_be_present_in_control():
    with pytest.raises(ValueError, match="Cross-block"):
        account(2, [[4,5], [259,260]], dict(decoder_F=2, decoder_Q=4, encoder_F=0, F=2))


def step(b, u, q, sampled=False, route="sparse"):
    return dict(ordinal=b, head_mask_before=u, q=q, sampled_absolute=[12] if sampled else [], route=route)


def test_previous_sample_and_generation_cap():
    c = phases(32,[step(6,65,26,True), step(6,64,30,True), step(6,0,2,route="drain"),
                 step(7,256,32,True), step(7,32,6,True)])
    assert c["mask_gate"] == dict(blocks=1, continued_blocks=1, cases=1)
    assert c["post_signal_sparse"]["unused"] == 2
    assert c["post_signal_drain"]["unused"] == 30


def test_empty_sample_does_not_raise_signal():
    c = phases(32,[step(0,10,12), step(0,10,5)])
    assert c["mask_gate"]["blocks"] == 0 and not c["post_signal_sparse"]
