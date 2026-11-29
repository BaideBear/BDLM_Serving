import pytest

from bdlm_serving.methods.t2t.active_coverage import fit_active_rows, select_active_rows
from bdlm_serving.methods.t2t.budget_family import choose
from bdlm_serving.methods.t2t.prefix_pressure import prefix_law


@pytest.mark.parametrize("b", (32, 256))
def test_one_rule_at_five_fixed_tiers_for_one_and_two_blocks(b):
    origin = 515
    for n_blocks in (1, 2):
        spans = [range(origin+i*b, origin+(i+1)*b) for i in range(n_blocks)]
        span = tuple(x for s in spans for x in s)
        for q in (b//8, b//4, b//2, b, 2*b):
            debt = {span[0], span[-1]}
            prefix = (span[2], span[1])
            mask = span[3:-1]
            law = prefix_law(q, b)
            out = select_active_rows(q, b, spans, debt, mask, prefix, sampling_open=True, law=law)
            assert len(out.rows) <= q and debt <= set(out.rows)
            if len(span) <= q:
                assert out.native_sample and out.sparse is None and out.rows == fit_active_rows(q, spans) == span
            else:
                assert fit_active_rows(q, spans) is None and not out.native_sample
                assert out.sparse == choose(q, b, debt, mask, prefix, law=law)
                assert out.rows == out.sparse.rows


def test_state_not_q_tier_determines_coverage_and_sampling():
    # Same offer and model: shortened valid span fits, two spans do not.
    spans = [range(37, 45)]
    assert fit_active_rows(8, spans) == tuple(spans[0])
    assert fit_active_rows(8, [*spans, range(64, 68)]) is None
    debt = set(spans[0])
    assert select_active_rows(8, 32, spans, debt, (), (), sampling_open=True).native_sample
    drain = select_active_rows(8, 32, spans, debt, (), (), sampling_open=False)
    assert not drain.native_sample and drain.sparse.drain_only and set(drain.rows) == debt
    partial = select_active_rows(8, 32, spans, {40}, {41}, (38,), sampling_open=False)
    assert partial.rows == (40,)
    assert select_active_rows(8, 32, spans, (), (), (), sampling_open=False).rows == ()


def test_overflow_and_cold_do_not_use_free_logits_or_duplicate_rows():
    spans = [range(16, 48)]
    out = select_active_rows(4, 32, spans, range(20, 26), range(30, 42), (16,), sampling_open=True)
    assert out.sparse.drain_only and not out.native_sample and out.rows == (20, 21, 22, 23)
    cold = select_active_rows(4, 32, spans, {17}, {28, 29}, (16,), cold=range(28, 34), sampling_open=True)
    assert cold.rows == (17, 28, 29, 30) and cold.sparse.cold == (28, 29, 30)


@pytest.mark.parametrize("spans", ([], [[]], [[1, 3]], [[1, 2], [2, 3]], [[1], [2], [3]], [[True]]))
def test_invalid_spans_fail_closed(spans):
    with pytest.raises(ValueError):
        fit_active_rows(8, spans)


def test_dense_path_does_not_conceal_invalid_state():
    with pytest.raises(ValueError):
        select_active_rows(32, 32, [range(32)], [33], [], [], sampling_open=True)
    with pytest.raises(ValueError):
        select_active_rows(32, 32, [range(32)], [3], [], [3], sampling_open=True)
