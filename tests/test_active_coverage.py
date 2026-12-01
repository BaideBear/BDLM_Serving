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


def test_ordinary_quota_uses_remaining_rows_not_full_budget():
    from bdlm_serving.methods.t2t.active_coverage import ordinary_call
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.methods.t2t.unified_rows import Block
    block = Block(100, 32, range(116, 130), [101, 102], range(100, 132))
    cfg = dict(sampling_open=True, frontier_width=8, separate_first_visits=False, resample_paid=False)
    for law, k in ((Law(0, 1), 0), (Law(1, 4), 1), (Law(1, 2), 3)):
        call = ordinary_call(8, 32, [block], law=law, **cfg)
        assert call.optional_prefix == tuple(range(116-k, 116))
        assert len(call.rows) == 8 and set(call.rows)-set(call.sampled) == {101, 102}


def test_ordinary_with_two_blocks_drains_global_debt_on_downshift():
    from bdlm_serving.methods.t2t.active_coverage import ordinary_call
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.methods.t2t.unified_rows import Block
    cfg = dict(law=Law(1, 4), frontier_width=0, separate_first_visits=True, resample_paid=True)
    blocks = [Block(10, 4, [13], [10, 12], range(10, 14)), Block(14, 4, [15, 17], [14, 16], [14, 16])]
    assert ordinary_call(2, 4, blocks, sampling_open=True, **cfg).sampled == ()
    covered = ordinary_call(8, 4, blocks, sampling_open=True, **cfg)
    assert covered.full and covered.rows == tuple(range(10, 18)) and covered.sampled == (15, 17)
    drain = ordinary_call(8, 4, blocks, sampling_open=False, **cfg)
    assert drain.rows == (10, 12, 14, 16) and not drain.sampled and not drain.full


def test_ragged_first_block_fitting_does_not_grant_full_sampler_access():
    from bdlm_serving.methods.t2t.active_coverage import ordinary_call
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.methods.t2t.unified_rows import Block
    block = Block(58, 6, [58, 59, 60, 62, 63], [61], range(58, 64))
    cfg = dict(sampling_open=True, law=Law(0, 1), frontier_width=16,
               separate_first_visits=False, resample_paid=False)
    old, new = (ordinary_call(16, 32, [block], allow_subblock_full=x, **cfg) for x in (True, False))
    assert old.rows == new.rows == tuple(range(58, 64))
    assert old.full and not new.full and set(old.sampled)-set(new.sampled) == {61}
    assert ordinary_call(32, 32, [block], **cfg).full
