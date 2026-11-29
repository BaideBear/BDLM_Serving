import pytest

from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.previous_mask_feedback import (
    MaskConfidence, PendingMaskFeedback, law_from_previous, mask_observation)
from bdlm_serving.methods.t2t.unified_rows import Block


def law(mean, q=16, b=32, debt=4, tick=4, scope=(32, 0)):
    return law_from_previous(q, b, debt, tick=tick, scope=scope,
                             previous=MaskConfidence(3, (32, 0), 6, mean))


@pytest.mark.parametrize("mean,seats", [(1.,0), (.90,1), (.60,5), (.5,6), (0.,11)])
def test_same_geometry_real_row_choices(mean, seats):
    blk = Block(0, 32, range(16,32), range(4), range(32))
    c = ordinary_call(16,32,[blk],sampling_open=True,law=law(mean),frontier_width=16,
                      separate_first_visits=False,resample_paid=False)
    assert c.paid_dirty == tuple(range(4)) and len(c.rows) == 16
    assert set(c.optional_prefix) == set(range(16-seats,16))
    assert len(set(c.sampled) & blk.masks) == 12-seats


def test_no_history_or_domain_or_tick_mismatch_has_no_optional_quota():
    assert mask_observation(None, (), tick=0, scope=(0,0)) is None
    assert law_from_previous(128,256,0,tick=0,scope=(0,0),previous=None).num == 0
    for kwargs in ({"tick":5}, {"scope":(64,0)}, {"scope":(32,1)}, {"debt":16}, {"debt":17}):
        assert law(.05, **kwargs).num == 0


def test_measured_raw_softmax_and_no_mutation():
    torch = pytest.importorskip("torch")
    probs = torch.tensor([[[.9,.1],[.5,.5],[.4,.6]]])
    logits = probs.log()
    saved = logits.clone()
    obs = mask_observation(logits, (0,1), tick=3, scope=(32,0))
    assert obs.count == 2 and obs.mean == pytest.approx(.7) and torch.equal(saved, logits)
    with pytest.raises(ValueError):
        mask_observation(logits, (0,0), tick=3, scope=(32,0))


def test_pending_crosses_pure_debt_once_and_uses_current_offer():
    state, scope = PendingMaskFeedback(), (0,64)
    c = MaskConfidence(1,scope,2,.5)
    state.observed(c, tick=1, scope=scope)
    assert state.select(16,32,16,tick=2,scope=scope,warm=True)[1] is None
    assert state.select(32,32,0,tick=3,scope=scope,warm=False)[1] is None
    allocation, source = state.select(8,32,2,tick=4,scope=scope,warm=True)
    assert source == c and (allocation.num,allocation.den) == (3,6)
    assert state.select(8,32,0,tick=5,scope=scope,warm=True)[1] is None


@pytest.mark.parametrize("reason", ["verify","new_scope","empty_sample","new_sample"])
def test_pending_cannot_leak_or_revive(reason):
    state, scope = PendingMaskFeedback(), (0,64)
    state.observed(MaskConfidence(1,scope,4,.25),tick=1,scope=scope)
    replacement = None
    if reason == "verify":
        state.invalidate(tick=2)
        state.invalidate(tick=2)
    elif reason == "new_scope":
        state.select(8,32,0,tick=2,scope=(1,96),warm=False)
    else:
        if reason == "new_sample":
            replacement = MaskConfidence(2,scope,1,.9)
        state.observed(replacement,tick=2,scope=scope)
    assert state.select(8,32,0,tick=3,scope=scope,warm=True)[1] == replacement
    with pytest.raises(ValueError):
        state.select(8,32,0,tick=3,scope=scope,warm=True)
