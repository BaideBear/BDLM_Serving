from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_b_gate import measure


def event(tick, ord_, add, hit, encoded):
    all_rows = list(range(256))
    return dict(tick=tick, ordinal=ord_, parts=[dict(ordinal=ord_, admitted=add, revoked=[],
                 rows=all_rows, sampled=all_rows)], positions=[5+ord_*256+i for i in all_rows],
                offer=256,q=256,decoder_Q=256,decoder_F=1,route="dense_single",fullstop=dict(hit=hit),
                native_draft=all_rows if hit else None,delivered=[8] if hit else None,encoded=encoded)


def test_hit_is_not_an_early_signal_and_encoder_is_paid():
    arm = dict(hits=[0,1],metrics=dict(D=3,D_Q=768,E=1,F=4),steps=[
        event(0,0,list(range(192)),False,False), event(1,0,[],True,True),
        event(2,1,list(range(192)),True,False)])
    c = measure(arm)
    assert c["continued_blocks_with_mask_gate"]==1 and c["final_blocks_with_mask_gate"]==0
    assert c["decoder_F_after_signal"]==1 and c["lead_1"]==1 and c["encoder_F"]==1
    bad = deepcopy(arm)
    bad["steps"][0]["q"]=128
    with pytest.raises(ValueError, match="full native head"):
        measure(bad)
