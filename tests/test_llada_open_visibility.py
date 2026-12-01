from types import SimpleNamespace
import pytest

from experiments.t2t.serving_slots.ordered_p.llada_open_visibility import fork_geometry
from experiments.t2t.serving_slots.ordered_p.llada_open_visibility_seal import effect_ok


def test_boundary_open_can_leave_more_than_one_regular_offer_dirty():
    head=224
    dirty=set(range(228,249))
    tail=list(range(256,288))
    req=SimpleNamespace(origin=63,end=550,head=head,dirty=dirty,q=4,
                        initialized=set(range(256)),ids=[-1]*550,mask_id=-1,
                        records=[{"dirty_after":sorted(dirty)}])
    event=dict(cold=tail,rows=tail,dirty_before=sorted(dirty))
    assert fork_geometry(req,event)==(tuple(tail),tuple(sorted(dirty)))
    req.initialized.remove(240)
    with pytest.raises(RuntimeError,match="Debt inconsistent"):
        fork_geometry(req,event)


def test_same_shape_evidence_does_not_allow_fake_write_or_logit_parity():
    e=dict(logits_equal=False,top1_changed=1,max_abs=.5,writes=dict(added=1,removed=1,replaced=0))
    effect_ok(e,1,1)
    with pytest.raises(RuntimeError):
        effect_ok(e,1,2)
    with pytest.raises(RuntimeError):
        effect_ok(dict(e,logits_equal=True),1,1)
