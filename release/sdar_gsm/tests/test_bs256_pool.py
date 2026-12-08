from __future__ import annotations

from types import SimpleNamespace

import pytest

from release.sdar_gsm.capacity import CapacityError, bs256_pool_bounds
from release.sdar_gsm.cli import _select_max_tokens


def test_bs256_pool_bounds_use_queue_window_not_max_prompt():
    lengths = [1000 + (index % 50) for index in range(300)]
    bounds = bs256_pool_bounds(lengths, 400000)
    expected = max(sum(lengths[start:start + 256]) for start in range(45))
    assert bounds["window_max_prompt_tokens"] == expected
    assert bounds["floor_tokens"] == expected + 256 * 64
    assert bounds["ceiling_tokens"] == 400000
    assert bounds["valid"] is True


def test_bs256_pool_bounds_reject_infeasible_range():
    lengths = [1500] * 300
    bounds = bs256_pool_bounds(lengths, 300000)
    assert bounds["valid"] is False
    assert bounds["valid_range"] is None


def test_bs256_pool_bounds_require_256_prompts():
    with pytest.raises(CapacityError, match="256"):
        bs256_pool_bounds([1000] * 255, 400000)


def _args(pool, batch=256):
    return SimpleNamespace(
        bs256_kv_pool=pool,
        batch=batch,
        arm="native",
        allow_capacity_overflow=False,
        paired_fifo_kv_pool=False,
    )


def _plan(lengths, batch=256):
    return SimpleNamespace(
        batch=batch,
        unique_count=len(lengths),
        measurement=[SimpleNamespace(templated_prompt_tokens=value) for value in lengths],
    )


def test_bs256_pool_entry_is_batch_256_only():
    lengths = [1000] * 300
    report = {"available": {"available_tokens": 400000}}
    with pytest.raises(ValueError, match="batch 256"):
        _select_max_tokens(_args(320000, batch=16), _plan(lengths, batch=16), report)


def test_bs256_pool_entry_rejects_out_of_bounds():
    lengths = [1000] * 300
    report = {"available": {"available_tokens": 400000}}
    with pytest.raises(CapacityError, match="outside"):
        _select_max_tokens(_args(200000), _plan(lengths), report)
    with pytest.raises(CapacityError, match="outside"):
        _select_max_tokens(_args(400001), _plan(lengths), report)


def test_bs256_pool_entry_accepts_bounded_pool():
    lengths = [1000] * 300
    report = {"available": {"available_tokens": 400000}}
    value, bounds = _select_max_tokens(_args(320000), _plan(lengths), report)
    assert value == 320000
    assert bounds["valid"] is True
