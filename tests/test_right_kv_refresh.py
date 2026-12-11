"""CPU-only checks for the one-slot right-KV refresh experiment."""
from importlib import import_module
from types import SimpleNamespace

from bdlm_serving.methods.t2t.active_coverage import ordinary_from_coverage, prepare_coverage
from bdlm_serving.methods.t2t.budget_family import Law, first_right_refresh
from bdlm_serving.methods.t2t.unified_rows import Block
from bdlm_serving.runtime.mixedq_llada_v1 import _ordinary_head_choice


B = 32
LAW = Law(1, 8)


def sparse_block():
    # Position 109 is already decoded even though later MASKs remain.
    return Block(100, B, frozenset({108, 110, 112, 114, 116}),
                 frozenset({100}), frozenset(range(100, 132)))


def test_right_refresh_replaces_one_selected_mask_without_changing_q():
    block = sparse_block()
    call = _ordinary_head_choice(4, block, LAW)
    assert call.rows == (100, 108, 109, 110)
    assert call.sampled == (108, 110)
    assert 109 in call.rows and 109 not in call.sampled
    assert 112 not in call.rows
    assert call.optional_prefix == ()

    call = _ordinary_head_choice(8, block, LAW)
    assert len(call.rows) == 6  # one dirty + four masks + the right refresh
    assert 109 in call.rows and 109 not in call.sampled
    assert 116 not in call.rows
    assert call.rows == tuple(sorted(set(call.rows)))


def test_right_refresh_is_disabled_at_b_and_without_a_right_candidate():
    full = _ordinary_head_choice(B, sparse_block(), LAW)
    assert full.rows == tuple(range(100, 132))
    assert full.sampled == full.rows

    no_right = Block(100, B, frozenset(range(108, 132)),
                     frozenset({100}), frozenset(range(100, 132)))
    call = _ordinary_head_choice(4, no_right, LAW)
    assert call.rows == (100, 108, 109, 110)
    assert call.sampled == (108, 109, 110)


def test_right_refresh_needs_a_second_selected_mask():
    call = _ordinary_head_choice(2, sparse_block(), LAW)
    assert call.rows == (100, 108)
    assert call.sampled == (108,)


def test_right_refresh_skips_dirty_and_mask_rows_and_stays_inside_the_block():
    masks = {108, 110, 112}
    clean = set(range(101, 132)) - {109}
    assert first_right_refresh(108, 132, clean, masks) == 111
    assert first_right_refresh(108, 132, set(range(101, 132)), {108, 109, 110}) == 111
    assert first_right_refresh(108, 132, set(range(101, 132)), masks) == 109
    assert first_right_refresh(108, 108, set(range(101, 132)), masks) is None


def test_sdar_coverage_uses_the_same_small_budget_selection():
    block = sparse_block()
    coverage = prepare_coverage((block,), B, frontier_width=0,
                                separate_first_visits=False, refresh_right=True)
    for q in (4, 8, 16):
        expected = _ordinary_head_choice(q, block, LAW)
        actual = ordinary_from_coverage(
            coverage, q, B, sampling_open=True, law=LAW,
            separate_first_visits=False, resample_paid=False,
        )
        assert actual.rows == expected.rows
        assert actual.sampled == expected.sampled


class _ProbeRows(import_module("experiments.sdar-serving.srt_wave")._ServingRows):
    def menu(self):
        return (4, 8, 16, 32)


def _probe_state():
    state = object.__new__(_ProbeRows)
    state.origin, state.head, state.end, state.physical_end = 100, 100, 164, 164
    state.mask_id, state.eos_stop, state.opened = 151669, None, set()
    state.dirty = {100}
    state.ids = [1] * state.physical_end
    for row in (108, 110, 112, 114, 116):
        state.ids[row] = state.mask_id
    state.backend = SimpleNamespace(
        bank=SimpleNamespace(capacity=state.physical_end, initialized=set(range(100, 164))),
    )
    return state


def test_sdar_fast_quotes_match_the_materialized_right_refresh_rows():
    state = _probe_state()
    for q in (4, 8, 16):
        rows, sampled = state._call_plan(q)
        n_rows, last_row, required_ok, has_sample = state._call_stats(q)
        assert (n_rows, required_ok, has_sample) == (len(rows), True, bool(sampled))
        assert last_row == rows[-1]
        batched = state.quote_stats_many((q,))[q]
        assert batched[:1] + batched[2:] == (n_rows, required_ok, has_sample)
        assert batched[1] == state.span()[-1]  # coarse tail guard, not the last selected row
    full_rows, full_sampled = state._call_plan(32)
    assert state._call_stats(32) == (len(full_rows), full_rows[-1], True, bool(full_sampled))
