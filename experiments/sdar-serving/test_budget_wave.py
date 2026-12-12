from importlib import import_module
from types import SimpleNamespace

import pytest

from bdlm_serving.runtime.mixedq_request import RequestSpec

budget = import_module("experiments.sdar-serving.budget_wave")
wave = import_module("experiments.sdar-serving.srt_wave")
edge = import_module("experiments.gemma-serving.mixedq_policy")
Driver = import_module("experiments.sdar-serving.test_srt_wave").Driver


class Gains:
    def __init__(self):
        self.calls = []

    def get(self, m, u, d, q):
        self.calls.append((m, u, d, q))
        return min(q, m)


def test_partial_head_and_conditional_tail_quote_do_not_mutate_request():
    state = wave.ServingRequest(RequestSpec("r", (7,)*46, 32, 512), 4, "cpu")
    state.finish_prefill(46)
    gains = Gains()
    snap = state.controller.snapshot()
    actions, _, quotes = budget.menu_for(state, gains)
    assert [(a.offer, a.rows) for a in actions] == [(4, 4), (8, 8), (16, 16), (32, 18)]
    assert gains.calls == [(18, 18, 0, q) for q in (4, 8, 16, 32)]
    assert quotes[32].rows == tuple(range(46, 64))
    assert state.controller.snapshot() == snap
    state.controller.gate = dict(head=32, complete=True, fired=True)
    _, _, quotes = budget.menu_for(state, gains)
    assert quotes[64].rows == tuple(range(46, 96))
    assert quotes[64].flags == budget.TAIL
    state.controller.gate = None
    state.controller.opened.add(64)
    assert 64 in budget.menu_for(state, gains)[2]


def test_eos_with_one_dirty_row_cannot_generate_or_query_gain_table():
    state = Driver().live[0].state
    ctrl = state.controller
    ctrl.ids[32] = 151645
    ctrl.eos_stop = 33
    ctrl.dirty.add(32)
    ctrl.backend.bank.initialized.add(32)
    table = Gains()
    actions, safe, _ = budget.menu_for(state, table)
    assert not table.calls and actions == [safe]
    assert (safe.offer, safe.rows, safe.gain, safe.flags) == (32, 1, 0., budget.DRAIN)


def test_plan_execute_uses_one_packed_forward_and_mixes_writeback_and_decode():
    driver = Driver()
    wave.execute(driver, [4, 16])
    # The second request now finishes its contiguous prefix at the first EOS;
    # settle the sixteen actual dirty rows, not a nominal Q32.
    ctrl = driver.live[1].state.controller
    ctrl.eos_stop = 33
    ctrl.ids[32] = 151645
    db = edge.StaticTimeDB([edge.TimeSample(2, k, 10 + k / 20) for k in (8, 16, 24, 32, 48, 64)],
                           runtime_row_limit=128)
    policy = budget.make_policy(db, 2, margin_percent=0)
    assert policy.physical_block_scale == 1 and policy.row_target == 18
    receipt, calls, events, _ = budget.advance(driver, policy, Gains())
    assert driver.physical_forwards == 2
    assert receipt["actual_q"] == sum(e["Q"] for e in events)
    assert calls[1][1].requested_q == 32 and events[1]["Q"] == 16 and events[1]["M2T"] == 0


def test_wrong_planner_cost_or_rid_is_rejected_before_paid_forward():
    driver = Driver()
    for rid, rows in [("bad", 4), ("0", 10)]:
        bad = SimpleNamespace(plan_menus=lambda *args, **kw: dict(
            actions=[dict(rid=rid, offer=4, quoted_rows=rows, flags=0)]*2, actual_q=8))
        with pytest.raises(RuntimeError, match="action"):
            budget.advance(driver, bad, Gains())
    assert driver.physical_forwards == 0


def test_soft_row_target_can_admit_a_legal_single_block_with_zero_time_margin():
    state = wave.ServingRequest(RequestSpec("r", (7,) * 32, 32, 512), 4, "cpu")
    state.finish_prefill(32)
    actions, safe, _ = budget.menu_for(state, Gains())
    db = edge.StaticTimeDB([edge.TimeSample(1, q, 10.0) for q in (4, 8, 16, 32)],
                           runtime_row_limit=64)
    baseline = budget.make_policy(db, 1, margin_percent=0)
    expanded = budget.make_policy(db, 1, margin_percent=0, row_target=32)
    assert baseline.latency_margin == expanded.latency_margin == 0
    first = baseline.plan_menus([actions], quoted_defaults=[safe])
    second = expanded.plan_menus([actions], quoted_defaults=[safe])
    assert first["row_limit"] == 9 and first["actions"][0]["offer"] in (4, 8)
    assert (second["row_limit"], second["actions"][0]["offer"]) == (32, 32)


def test_eos_resident_writeback_keeps_original_rows_and_price(monkeypatch):
    monkeypatch.delenv("SDAR_RESIDENT_EOS_DRAIN", raising=False)
    state = Driver(resident_eos_drain=True).live[0].state
    c = state.controller
    c.eos_stop = 33
    c.ids[32] = c.primary_eos_id
    c.dirty = set(range(32, 52)) | set(range(64, 84))
    c.backend.bank.initialized.update(c.dirty)
    with pytest.raises(ValueError, match="resident tail"):
        budget.menu_for(state, Gains())
    c.opened.add(64)
    actions, default, quotes = budget.menu_for(state, Gains())
    assert actions == [default] and list(quotes) == [64]
    assert (default.rows, default.flags) == (32, budget.TAIL)
    assert state.select(64).rows == tuple(sorted(c.dirty)[:32])
    assert not state.select(64).sampled


def test_single_block_serving_blocks_joint_sampling_but_pays_resident_eos_debt(monkeypatch):
    monkeypatch.setenv("SDAR_SINGLE_BLOCK", "1")
    monkeypatch.setenv("SDAR_RIGHT_KV_REFRESH", "0")
    state = Driver(resident_eos_drain=True).live[0].state
    ctrl = state.controller
    ctrl.gate = dict(head=32, complete=True, fired=True)
    assert not ctrl.right_kv_refresh
    assert tuple(ctrl.menu()) == (4, 8, 16, 32)

    ctrl.opened.add(64)
    ctrl.ids[32] = ctrl.primary_eos_id
    ctrl.eos_stop = 33
    ctrl.dirty.update((32, 64))
    ctrl.backend.bank.initialized.update(ctrl.dirty)
    actions, default, quotes = budget.menu_for(state, Gains())
    assert actions == [default] and list(quotes) == [64]
    assert (default.rows, default.gain, default.flags) == (2, 0., budget.TAIL | budget.DRAIN)
    assert quotes[64].rows == (32, 64) and not quotes[64].sampled
