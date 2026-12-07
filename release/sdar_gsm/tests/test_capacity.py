from __future__ import annotations

import json

from release.sdar_gsm.capacity import (
    available_kv_tokens,
    capacity_table,
    load_kv_sizing,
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
