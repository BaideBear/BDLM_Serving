import pytest

from experiments.t2t.serving_slots.ordered_p.llada_eos_frontier import opportunity, terminal_end


def test_never_reads_the_successor_or_skips_a_mask_before_eos():
    state=[1]*64
    state[32]=2
    assert terminal_end(state,3,0,64,2,0) is None
    state[4:6]=[0,2]
    assert terminal_end(state,3,0,64,2,0) is None
    state[4]=7
    assert terminal_end(state,3,0,64,2,0)==6


def test_whole_pending_debt_billed_including_beyond_eos_and_multiple_calls():
    prior=dict(F_index=1, F=1, q=4, updates=[[7,0,9],[8,0,9],[9,0,9]], dirty_after=[7,8,9],
               retired=[],head_start=0)
    first=dict(F_index=2, F=1, q=4, updates=[[1,0,1],[2,0,2]], dirty_after=[1,2,7,8,9],
               retired=[],head_start=0)
    last=dict(first,F_index=3,updates=[[2,2,8]],dirty_after=[2,9])
    c=dict(F=3,Q=12,trace=[prior,first,last],origin=1,cap=48,output_ids=[1,8,2])
    r=opportunity(c,eos=2,mask=0,offer=4)
    assert r["triggered"] and r["ids"]==[1,2] and not r["same_ids"]
    assert (r["pay_F"],r["pay_Q"],r["F"],r["Q"])==(2,5,4,13)


def test_oversize_rows_rejected_even_after_signal():
    e=dict(F_index=1,F=1,q=2,updates=[[0,0,2]],retired=[],head_start=0,dirty_after=[0])
    c=dict(F=2,Q=7,trace=[e,dict(e,F_index=2,q=5)],origin=0,output_ids=[2])
    with pytest.raises(ValueError):
        opportunity(c,eos=2,mask=0,offer=4)


def test_terminal_parent_and_corruption():
    e=dict(F_index=1,F=1,q=2,updates=[[3,0,2]],retired=[0],head_start=0,dirty_after=[])
    c=dict(F=1,Q=2,trace=[e],origin=3,output_ids=[2])
    r=opportunity(c,eos=2,mask=0,offer=4)
    assert not r["triggered"] and r["F"]==1 and r["pay_F"]==0
    with pytest.raises(ValueError):
        opportunity(dict(c,Q=1),eos=2,mask=0,offer=4)
