from fractions import Fraction
from random import Random

import pytest

from bdlm_serving.methods.t2t import frontier_window as candidate
from bdlm_serving.methods.t2t.unified_rows import Block, Params, plan_rows


def test_local_revisits_and_cold_first_fallback_are_different_from_global_earliest():
    block = Block(20, 16, {22, 24, 27, 28, 29, 30}, set(), {22, 24, 27, 28})
    q = 4
    new = candidate.plan_rows(q, 16, block, params=Params(prefix_share=0))
    assert new.mask == (22, 24, 29, 30)
    assert new.cold == (29, 30)
    # Global earliest would select 22,24,27,28; stock takes all cold first.
    other = Block(0, 16, {1, 2, 5, 6, 7, 8}, set(), {1, 2})
    assert plan_rows(q, 16, other).mask == (5, 6, 7, 8)
    assert candidate.plan_rows(q, 16, other).mask == (1, 2, 5, 6)


@pytest.mark.parametrize("b", [32, 256])
def test_matched_dose_and_debt_at_every_offer(b):
    rng = Random(151)
    for q in (b // 8, b // 4, b // 2, b, 2 * b):
        for opened in (False, True):
            for _ in range(25):
                def block(start):
                    span = range(start, start + b)
                    return Block(start, b, {i for i in span if rng.random() < .6},
                                 {i for i in span if rng.random() < .2},
                                 {i for i in span if rng.random() < .7})
                head = block(17)
                tail = block(17 + b) if opened else Block(17+b, b, range(17+b, 17+2*b), (), ())
                opts = dict(opened=opened, params=Params(Fraction(1, 4), Fraction(1, 2)))
                base, new = (f(q, b, head, tail, **opts) for f in (plan_rows, candidate.plan_rows))
                assert (base.dirty, base.prefix, base.open_next) == (new.dirty, new.prefix, new.open_next)
                assert len(new.rows) == len(set(new.rows)) == len(base.rows) <= q
                assert set(new.sampled) == set(new.mask) | set(new.prefix)
                assert set(new.rows) == set(new.sampled).union(new.dirty)
                assert not set(new.mask) & (head.dirty | tail.dirty)
                assert set(new.cold) == set(new.mask) - (head.resident | tail.resident)
                for block_state in (head, tail):
                    assert len(set(base.mask) & block_state.masks) == len(set(new.mask) & block_state.masks)
