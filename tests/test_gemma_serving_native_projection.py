"""CPU lifecycle/geometry tests; GPU numerical qualification remains separate."""
from importlib import import_module
from types import SimpleNamespace

import pytest

projection = import_module("experiments.gemma-serving.native_projection")
slots = import_module("experiments.gemma-serving.native_slots")


def test_private_leases_are_disjoint_and_coalesce_after_out_of_order_completion():
    pool = slots.NativeSlotPool(2048)
    assert pool.acquire("a", 300) == (0, 300)
    assert pool.acquire("b", 500) == (300, 800)
    assert pool.acquire("c", 400) == (800, 1200)
    pool.release("b")
    assert pool.acquire("d", 350) == (300, 650)
    assert pool.leases["c"] == (800, 1200)  # live addresses never moved
    pool.release("a")
    pool.release("d")
    pool.release("c")
    assert pool.highwater == 0 and pool.holes == [] and pool.leases == {}


def test_lease_capacity_and_owner_fail_closed():
    pool = slots.NativeSlotPool(512)
    pool.acquire("a", 512)
    with pytest.raises(ValueError, match="duplicate"):
        pool.acquire("a", 1)
    with pytest.raises(RuntimeError, match="capacity"):
        pool.acquire("b", 1)
    with pytest.raises(ValueError, match="unknown"):
        pool.release("foreign")
    assert pool.leases == {"a": (0, 512)}


def test_dense_projection_retains_all_real_rows_without_allocating_vocab_logits():
    model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=262144)))
    hidden = SimpleNamespace(ndim=2, shape=(16384, 3072))
    rows = projection.NativeLogitRows(hidden, model)
    assert rows.hidden is hidden and rows.shape == (16384, 262144)
    assert rows.projection_events == []


def test_deferred_projection_scope_restores_class_or_instance_override_after_failure():
    class Bank:
        def _project_logits(self, hidden):
            return "original"
    model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(vocab_size=10)))
    for own_override in (False, True):
        bank = Bank()
        if own_override:
            bank._project_logits = lambda hidden: "instance"
        original = bank._project_logits
        with pytest.raises(RuntimeError, match="forward failed"):
            with projection.defer_native_projection(bank, model):
                assert isinstance(bank._project_logits(SimpleNamespace(ndim=2, shape=(256, 8))),
                                  projection.NativeLogitRows)
                raise RuntimeError("forward failed")
        assert bank._project_logits == original
        assert ("_project_logits" in vars(bank)) == own_override
