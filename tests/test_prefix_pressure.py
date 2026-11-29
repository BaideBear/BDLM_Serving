import pytest

from bdlm_serving.methods.t2t.budget_family import Law, choose
from bdlm_serving.methods.t2t.prefix_pressure import prefix_law


@pytest.mark.parametrize("b", [32, 256])
def test_budget_ratio_not_model_or_tier_lookup(b):
    assert [prefix_law(q, b) for q in (b//8, b//4, b//2, b, 2*b)] == [
        Law(1, 8), Law(1, 4), Law(1, 4), Law(1, 4), Law(1, 4)]
    assert prefix_law(3, b) == Law(3, b)
    assert prefix_law(b, b, ceiling=Law(0, 1)) == Law(0, 1)
    with pytest.raises(ValueError):
        prefix_law(2*b+1, b)


@pytest.mark.parametrize("q,den", [(32, 8), (64, 4), (128, 4)])
def test_rule_and_historical_law_choose_identical_rows_at_every_debt_width(q, den):
    for n_dirty in range(q+2):
        dirty = range(n_dirty)
        mask = range(256, 512)
        prefix = list(reversed(range(128, 256)))[:-1]
        for cold in ((), range(256, 265)):
            assert choose(q, 256, dirty, mask, prefix, law=prefix_law(q, 256), cold=cold) == choose(
                q, 256, dirty, mask, prefix, law=Law(1, den), cold=cold)
