from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_2b_work import account, stock_account


def event(j, start, rows, admit=(), edit=(), revoke=(), next_block=True):
    split = start+32
    updates = [*admit,*edit,*revoke]
    return dict(tick=j,q=len(rows),rows=rows,sampled=rows,position_updates=updates,
                admitted=[p for p,_ in admit],edited=[p for p,_ in edit],
                revoked=[p for p,_ in revoke],written_absolute=[p for p,_ in updates],
                dirty_before=[], full2b=dict(lo=start,split=split,has_next=next_block,
                                            end=split+32 if next_block else split,head_masks=2))


def test_lifecycle_preserves_order_and_tracks_head_revisions():
    # Position 32 is rewritten, 33 is carried, and 34 falls beyond the last output.
    a = event(0,0,[0,32,33,34],[(0,8),(32,6),(33,7),(34,19)])
    fill = [(i,20) for i in range(1,32)]
    b = event(1,0,list(range(1,32)),fill)
    c = event(2,32,[32,33],edit=[(32,10)])
    r = dict(F=3,decoder_Q=37,trace=[a,b,c],output_ids=[8]+[20]*31+[10,7],failure=None)
    x = account(r)
    assert x["successor_Q"] == 3 and x["successor_Q_beyond_final"] == 1
    assert x["output_once_written_as_successor"] == 2 and x["output_carried_no_head_rewrite"] == 1
    bad = deepcopy(r)
    bad["output_ids"][-1] += 1
    with pytest.raises(ValueError,match="Replayed IDs"):
        account(bad)


def test_unopened_padding_never_counts_as_successor():
    mask,eos = 156895,156892
    old = [7]*31+[mask]
    tick = dict(head=0,open=1,slots=[dict(ids=old,new=[7]*31+[eos])],
                written_KV=64,physical_width=64)
    raw = dict(ticks=[tick],output_ids=[eos],prompt_ids=[7]*31,arm="flow_w2")
    c = stock_account(raw)
    assert c["unopened_padding_Q"] == 32 and c["successor_Q"] == 0 and c["head_Q"] == 32
