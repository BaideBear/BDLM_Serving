from dataclasses import replace

import pytest

from bdlm_serving.methods.t2t.covered_writes import reusable_rows
from bdlm_serving.methods.t2t.unified_rows import Block, Params, plan_rows


def span(start, n):
    return frozenset(range(start, start + n))


@pytest.mark.parametrize("b", [32, 256])
def test_debt_is_billed_once_and_only_full_warm_block_can_sample(b):
    a, z = span(13, b), span(13+b, b)
    h = Block(13, b, a, a, a)
    t = Block(13+b, b, z, z, z)
    for q in (b//8, b//4, b//2, b, 2*b):
        p = plan_rows(q, b, h, t, opened=True, params=Params(0, 0))
        want = () if q < b else tuple(sorted(a if q == b else a | z))
        assert reusable_rows(p, h, t) == want
        assert p.rows == p.dirty and not p.sampled
        assert set(want) <= set(p.rows) and len(p.rows) <= q
    p = plan_rows(b, b, h)
    assert not reusable_rows(p, replace(h, masks=frozenset()))
    assert not reusable_rows(p, replace(h, resident=a-{14}))
    assert not reusable_rows(p, replace(h, dirty=a-{14}))


def test_short_valid_head_and_unpaid_upstream_debt():
    h = Block(61, 3, {63}, span(61, 3), span(61, 3))
    t = Block(64, 32, {65}, span(64, 32), span(64, 32))
    p = plan_rows(4, 32, h, t, opened=True)
    assert p.rows == (61, 62, 63, 64) and reusable_rows(p, h, t) == (61, 62, 63)
    # Never sanction reusing a successor in front of unpaid upstream changes.
    malformed = replace(p, rows=tuple(sorted(t.dirty)), dirty=tuple(sorted(t.dirty)))
    assert reusable_rows(malformed, h, t) == ()


def test_gemma_adapter_preserves_physical_rows_and_terminal_phase():
    from test_unified_gemma import Dispatch, canvas

    h = canvas(0, accepted={0}, initialized=range(256), dirty=range(256))
    r = Dispatch(h)
    before = r._advance(256)
    r.sample_covered_writes = True
    after = r._advance(256)
    assert before[0:2] == after[0:2] and not before[2].sampled
    assert after[2].sampled == after[2].dirty == after[1]
    assert not r._advance(128)[2].sampled
    h.can_sample = False
    assert not r._advance(256)[2].sampled


def test_llada_adapter_preserves_physical_rows_and_terminal_phase():
    from experiments.t2t.serving_slots.unified_llada import execute
    from test_unified_llada import Req

    r = Req(dirty=range(32, 64), initialized=range(32, 64))
    before = execute(r, 32, False)
    r.sample_covered_writes = True
    after = execute(r, 32, False)
    assert before[0].rows == after[0].rows and not before[1]
    assert after[1] == after[0].rows and after[2] == "covered_write_sample"
    assert not execute(r, 16, False)[1]
    r.stopping = True
    assert not execute(r, 32, False)[1]
