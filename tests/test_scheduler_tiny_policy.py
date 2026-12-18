"""Unit tests for the LLaDA scheduler's closing fallback and time-headroom row target.

CPU-only stubs: no torch, no TimeDB files.
"""
import os

from tools.mixedq_scheduler32 import BudgetPolicy, CLOSING, TAIL


class StubDB:
    def __init__(self, p50, *, fallback_reason="missing_bracket_or_known_failure"):
        self.p50 = dict(p50)
        self.config = {"runtime_row_limit": 8192}
        self.config_hash = "stub"
        self.fallback_reason = fallback_reason

    def lookup(self, n, S, *, config_hash, context, phase, online=False):
        key = (n, S)
        if key in self.p50:
            return {"status": "exact", "matched_cells": [key],
                    "iter": {"p50_ms": self.p50[key], "p95_ms": self.p50[key],
                             "count": 1, "measured_compositions": 1}}
        return {"status": "unsupported", "reason": self.fallback_reason, "matched_cells": []}

    def support(self, n, *, context, phase):
        return tuple(sorted(S for (nn, S) in self.p50 if nn == n))


def test_closing_wave_falls_back_to_the_main_table_below_its_n_band():
    main = StubDB({(32, 100): 42.0, (16, 100): 30.0})
    closing = StubDB({(256, 100): 70.0}, fallback_reason="outside_measured_n")
    policy = BudgetPolicy(None, main, closing)
    policy.n = 32
    out = policy.lookup(100, CLOSING)
    assert out["status"] == "exact"
    assert out["context"] == "prompt32", "bs32 closing waves must use the main table"
    assert out["time_ms"] == 42.0


def test_closing_wave_inside_the_band_uses_the_closing_table():
    main = StubDB({(256, 100): 42.0})
    closing = StubDB({(256, 100): 70.0}, fallback_reason="outside_measured_n")
    policy = BudgetPolicy(None, main, closing)
    policy.n = 256
    out = policy.lookup(100, CLOSING)
    assert out["context"] == "live_fifo"
    assert out["time_ms"] == 70.0


def test_headroom_raises_the_row_target_to_the_measured_support():
    os.environ["SCHEDULER_PRICE_TIME_HEADROOM"] = "1.10"
    try:
        db = StubDB({(16, 100): 25.0, (16, 145): 27.3, (16, 200): 28.2,
                     (16, 300): 29.8, (16, 400): 31.4})
        policy = BudgetPolicy(None, db, None, row_target=145)
        assert policy.row_target_for(16) == 300
        # A batch whose linear target is already above the support keeps it.
        assert policy.row_target_for(256) == 145  # no support for n=256 in the stub
    finally:
        del os.environ["SCHEDULER_PRICE_TIME_HEADROOM"]


def test_headroom_disabled_keeps_the_linear_target():
    os.environ["SCHEDULER_PRICE_TIME_HEADROOM"] = "0"
    try:
        db = StubDB({(16, 145): 27.3, (16, 400): 31.4})
        policy = BudgetPolicy(None, db, None, row_target=145)
        assert policy.row_target_for(16) == 145
    finally:
        del os.environ["SCHEDULER_PRICE_TIME_HEADROOM"]


def test_time_headroom_defaults_to_zero_percent():
    previous = os.environ.pop("SCHEDULER_PRICE_TIME_HEADROOM", None)
    try:
        policy = BudgetPolicy(None, StubDB({}), None, row_target=145)
        assert policy.time_headroom == 1.0
    finally:
        if previous is not None:
            os.environ["SCHEDULER_PRICE_TIME_HEADROOM"] = previous
