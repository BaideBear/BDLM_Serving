"""Regression for cold promoted-canvas KV rebuild completion."""
from types import SimpleNamespace

from experiments.t2t.serving_slots.response90.gemma_response import ResponseRequest


def test_cold_rebuild_checks_full_block_not_initialized_subset():
    req = ResponseRequest.__new__(ResponseRequest)
    req.origin = 48
    req.ordinal = 1
    req.status = "ready"
    req.rows = SimpleNamespace(initialized=frozenset())
    req.sampler = SimpleNamespace()
    req.bank = SimpleNamespace(live=set())
    req.rebuild = True

    def apply(states, positions, sample, prefix, cold, offer, route):
        req.bank.live.update(positions)
        local = {p - (req.origin + 256 * req.ordinal) for p in positions}
        req.rows.initialized = req.rows.initialized | local
        return {}

    req._apply = apply

    first = req._rebuild_chunk(32)
    assert first["rebuild_remaining"] == 224
    assert req.rebuild is True, "cold rebuild must not stop after the first chunk"

    for _ in range(7):
        req._rebuild_chunk(32)
    assert req.rebuild is False
    assert len(req.bank.live) == 256


def test_cold_rebuild_without_any_initialized_rows_starts_immediately():
    req = ResponseRequest.__new__(ResponseRequest)
    req.origin = 48
    req.ordinal = 1
    req.status = "ready"
    req.rows = SimpleNamespace(initialized=frozenset())
    req.sampler = SimpleNamespace()
    req.bank = SimpleNamespace(live=set())
    req.rebuild = True
    req._apply = lambda states, positions, sample, prefix, cold, offer, route: {}
    event = req._rebuild_chunk(64)
    assert event["decoder_Q"] == 64
    assert req.rebuild is True
