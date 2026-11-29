from copy import deepcopy
import json

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_successor_fork import choose, verify


def test_only_first_natural_successor_mask_in_the_presence_of_head_mask():
    rows = (5, 32, 33, 34, 35)
    old = [99, 99, 7, 99, 99]
    draft = [1, 2, 3, 4, 5]
    edits = dict(zip(rows, draft))
    assert choose(rows, rows, old, edits, draft, [True, False, True, True, True], 99) == 3
    assert choose(rows, rows, [1, *old[1:]], edits, draft, [True]*5, 99) is None
    assert choose(rows, rows, old, edits, draft, [True, False, True, False, False], 99) is None


def test_verify_counts_a_real_second_sample_and_checks_untouched_writes():
    row = dict(F=1, q=2, F_index=1, phase="dense_joint", rows=[0,32], sampled=[0,32],
               dirty_paid=[], dirty_before=[], masked_kv=[], head_rows=[0], tail_rows=[32],
               layer_physical_q=[2], layer_kv_writes=[2], cold=[0,32],
               updates=[[0,99,1],[32,99,2]])
    later = dict(row, dirty_paid=[0], F_index=2)
    a, b = ({"trace":[deepcopy(row),deepcopy(later)]} for _ in range(2))
    b["trace"][0]["updates"].pop()
    x = dict(prefix=["a"], target=dict(row=32,token=2), next=None)
    y = dict(x, next={"same_token":False})
    result = verify(a,b,x,y)
    assert result["F"] == 1 and result["next_F"] == 2 and result["cold"]
    assert result["intervening_head_writes"] == result["paid_head_writes"] == 1
    b["trace"][0]["updates"].clear()
    with pytest.raises(RuntimeError, match="one-write fork"):
        verify(a,b,x,y)


def test_lane_seal_does_not_accept_a_gpu_registration_as_a_result():
    from experiments.t2t.serving_slots.ordered_p import llada_fork_report as r
    uuid, indices = r.LANES["A1"]
    reg = dict(protocol=r.PROTOCOL, kind="registration", panel=r.SAMPLES_SHA,
               indices=indices, gate={"status":"pass"},
               stack=dict(gpu=uuid, q=64, p=[1,8], m2t=.85, t2t=.5))
    case = dict(index=indices[0], legacy_parent_checked=False)
    end = dict(kind="complete",protocol=r.PROTOCOL,indices=indices,cases=[r.digest(case)])
    def dump(*events):
        return b"\n".join(json.dumps(e).encode() for e in events)
    with pytest.raises(RuntimeError):
        r.read_lane("A1",dump(reg))
    assert r.read_lane("A1",dump(reg, dict(case,kind="case",protocol=r.PROTOCOL),end))[1] == [case]
    with pytest.raises(RuntimeError):
        r.read_lane("A0",dump(reg, dict(case,kind="case",protocol=r.PROTOCOL),end))
