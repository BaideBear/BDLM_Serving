import pytest

from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.previous_mask_feedback import MaskConfidence, law_from_previous, mask_observation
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
