from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from release.sdar_gsm.capacity import (
    CapacityError,
    available_kv_tokens,
    capacity_table,
    load_kv_sizing,
    paired_fifo_pool,
    requirement,
)


def test_kv_sizing_uses_templated_prompt_and_rounding(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "torch_dtype": "bfloat16",
    }), encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"x" * 1000)
    sizing = load_kv_sizing(checkpoint)
    assert sizing.bytes_per_token == 2 * 2 * 2 * 8 * 2
    need = requirement(100, 512, 16)
    assert need.per_request_native == 612
    assert need.per_request_mixedq == 640  # (100 + 512) rounded to B32
    assert need.native_total_tokens == 16 * 612 + 64
    assert need.mixedq_total_tokens == 16 * 640 + 32


def test_capacity_table_reports_prefix_effect_at_each_batch(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "torch_dtype": "bfloat16",
    }), encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"x" * 1000)
    sizing = load_kv_sizing(checkpoint)
    report = capacity_table(
        sizing,
        queue_counts={16: 1328, 256: 1536},
        max_prompt_tokens=400,
        cap=512,
        gpu_memory_gb=80,
        mem_fraction_static=0.8,
        activation_reserve_gb=4,
    )
    assert report["sizing"]["bytes_per_token"] == sizing.bytes_per_token
    assert {row["batch"] for row in report["rows"]} == {16, 256}
    assert report["available"]["status"] == "estimate"
    assert available_kv_tokens(
        sizing, gpu_memory_gb=80, mem_fraction_static=0.8,
    )["available_tokens"] > 0


def test_fifo_pool_counts_repeats_and_does_not_overlap_phases():
    def rows(*lengths):
        return tuple(SimpleNamespace(input_ids=range(n)) for n in lengths)

    plan = SimpleNamespace(
        batch=2, cap=512, warmup=rows(129, 33),
        measurement=rows(257, 2, 257, 3),
    )
    result = paired_fifo_pool(plan)
    assert result["phase_bounds"] == {
        "warmup": {"native": 1312, "mixedq": 1280},
        "measurement": {"native": 1664, "mixedq": 1632},
    }
    assert result["required_tokens"] == 1664


def test_fifo_pool_explicit_capacity_is_used_and_cannot_bypass_guard():
    from release.sdar_gsm.cli import _select_max_tokens

    plan = SimpleNamespace(batch=2, cap=512,
                           warmup=(SimpleNamespace(input_ids=(1,)),),
                           measurement=(SimpleNamespace(input_ids=(2,)),))
    args = SimpleNamespace(paired_fifo_kv_pool=True, bs256_kv_pool=None,
                           allow_capacity_overflow=False, max_total_tokens=650,
                           arm="mixedq", mem_fraction_static=0.835)
    report = {"available": {"available_tokens": 700}}
    assert _select_max_tokens(args, plan, report) == (650, None)
    args.max_total_tokens = 701
    with pytest.raises(CapacityError):
        _select_max_tokens(args, plan, report)
    args.paired_fifo_kv_pool = False
    with pytest.raises(ValueError, match="requires paired FIFO sizing"):
        _select_max_tokens(args, plan, report)
