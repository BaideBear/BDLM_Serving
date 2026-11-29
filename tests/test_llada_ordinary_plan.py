import pytest

from bdlm_serving.methods.t2t.llada_ordinary_plan import select
from bdlm_serving.methods.t2t.unified_rows import Block


def spans():
    # A ragged head: cumulative completion is 26/31.
    return (Block(1, 31, range(27, 32), (26,), range(1, 32)),
            Block(32, 32, range(32, 64), (), ()))


def test_cumulative_gate_admits_fresh_tail_without_filling_padding():
    head, tail = spans()
    p, c, opened = select(64, head, tail)
    assert opened and c.full and c.rows == c.sampled == tuple(range(1, 64))
    assert p.dirty == (26,) and set(range(32, 64)) <= set(p.cold)


@pytest.mark.parametrize("q,eos", [(4, False), (16, False), (32, False), (64, True)])
def test_smaller_offer_or_generated_eos_prevents_open(q, eos):
    head, tail = spans()
    _, c, opened = select(q, head, tail, generated_eos=eos)
    assert not opened and max(c.rows) < 32 and len(c.rows) <= q


def test_pure_writeback_not_sampled_or_expanded_to_offer():
    head = Block(0, 32, (), (2, 8), range(32))
    _, c, opened = select(64, head)
    assert not opened and c.rows == c.paid_dirty == (2, 8) and not c.sampled
