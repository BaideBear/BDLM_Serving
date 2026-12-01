from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_paid_eos_formal import compare
from experiments.t2t.serving_slots.ordered_p.llada_eos_frontier import EOS, MASK


def case():
    event = dict(F_index=1, F=1, q=3, rows=[32,33,34], head_start=32, retired=[],
                 updates=[[32,MASK,15],[33,MASK,EOS],[34,MASK,11]], dirty_after=[32,33,34])
    end = dict(F_index=2, F=1, q=3, rows=[32,33,34], head_start=32, retired=[],
               updates=[], dirty_after=[])
    s = dict(trace=[event,end], F=2,Q=6,failure=None,output_ids=[15,EOS])
    e = dict(s, trace=[deepcopy(event), dict(end, phase="paid_eos", sampled=[],
             promoted=[], discarded_debt=[], dirty_paid=end["rows"], dirty_before=end["rows"],
             lm_head_q=3, layer_physical_q=[3]*20,layer_kv_writes=[3]*20)],
             eos_signal_F=1,eos_settle_F=1,eos_settle_Q=3,eos_stop=34)
    return s,e


def test_actual_terminal_payments_must_cover_the_dirty_suffix():
    s,e = case()
    assert compare(s,e,32)["pay_Q"] == 3
    e["trace"][-1]["dirty_after"] = [34]
    with pytest.raises(ValueError, match="KV write"):
        compare(s,e,32)


def test_no_trigger_must_match_the_complete_original_forward_and_output():
    s,e = case()
    s["trace"] = s["trace"][:1]
    s.update(F=1,Q=3)
    e.update(eos_signal_F=None,eos_stop=None,eos_settle_F=0,eos_settle_Q=0,**deepcopy(s))
    assert not compare(s,e,32)["triggered"]
    e["trace"][0]["rows"].reverse()
    with pytest.raises(ValueError, match="trajectory"):
        compare(s,e,32)


def test_if_a_later_parent_edit_changes_output_do_not_exclude_question():
    s,e = case()
    s["output_ids"] = [14,EOS]
    assert not compare(s,e,32)["same_ids"]
