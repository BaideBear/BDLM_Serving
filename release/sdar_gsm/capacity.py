"""KV-capacity preflight for the longer formal prompts.

The native SGLang path applies the SDAR chat template before tokenization.  At
five-shot GSM8K that prefix is not negligible: a short raw prompt can already
be long, and the template adds role/generation markers.  This module computes
the actual templated prompt length elsewhere and converts it into KV slots for
both serving arms.

The estimate is intentionally labelled an estimate.  SGLang also reserves
activation/graph workspace; the caller can pass ``--activation-reserve-gb``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping

QWEN_DTYPE_BYTES = {
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "float32": 4,
    "fp32": 4,
}


class CapacityError(ValueError):
    """The checkpoint cannot supply the geometry needed for a KV estimate."""


@dataclass(frozen=True)
class KVSizing:
    schema: str
    checkpoint: str
    layers: int
    kv_heads: int
    head_dim: int
    dtype: str
    dtype_bytes: int
    bytes_per_token: int
    weights_bytes: int | None
    weights_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dtype_name(config: Mapping[str, Any]) -> str:
    value = config.get("torch_dtype") or config.get("dtype") or "bfloat16"
    if not isinstance(value, str):
        raise CapacityError("checkpoint dtype is not a string")
    return value.lower()


def load_kv_sizing(checkpoint: str | Path) -> KVSizing:
    checkpoint = Path(checkpoint)
    config_path = checkpoint / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CapacityError(f"cannot read {config_path}: {exc}") from exc
    try:
        layers = int(config["num_hidden_layers"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CapacityError("checkpoint config lacks num_hidden_layers") from exc
    heads = config.get("num_attention_heads")
    kv_heads = config.get("num_key_value_heads", heads)
    head_dim = config.get("head_dim")
    if head_dim is None:
        hidden = config.get("hidden_size")
        if not hidden or not heads:
            raise CapacityError("checkpoint config lacks head_dim and hidden_size/num_attention_heads")
        if int(hidden) % int(heads):
            raise CapacityError("hidden_size is not divisible by num_attention_heads")
        head_dim = int(hidden) // int(heads)
    try:
        kv_heads = int(kv_heads)
        head_dim = int(head_dim)
    except (TypeError, ValueError) as exc:
        raise CapacityError("checkpoint attention geometry is not integral") from exc
    if layers <= 0 or kv_heads <= 0 or head_dim <= 0:
        raise CapacityError("checkpoint attention geometry must be positive")
    dtype = _dtype_name(config)
    if dtype not in QWEN_DTYPE_BYTES:
        raise CapacityError(f"unsupported checkpoint dtype {dtype!r}")
    dtype_bytes = QWEN_DTYPE_BYTES[dtype]
    # K and V, one row per token, for every layer.
    bytes_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes
    shards = sorted(checkpoint.glob("*.safetensors"))
    if shards:
        weights_bytes = sum(path.stat().st_size for path in shards)
        weights_source = "safetensors-file-sizes"
    else:
        weights_bytes = None
        weights_source = "unavailable"
    return KVSizing(
        schema="sdar-gsm-kv-sizing-v1",
        checkpoint=str(checkpoint),
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        dtype_bytes=dtype_bytes,
        bytes_per_token=bytes_per_token,
        weights_bytes=weights_bytes,
        weights_source=weights_source,
    )


def rounded_request_slots(prompt_tokens: int, cap: int, block_size: int = 32) -> int:
    if prompt_tokens <= 0 or cap <= 0 or block_size <= 0:
        raise ValueError("prompt_tokens, cap and block_size must be positive")
    return (prompt_tokens + cap + block_size - 1) // block_size * block_size


@dataclass(frozen=True)
class Requirement:
    batch: int
    max_prompt_tokens: int
    cap: int
    native_total_tokens: int
    mixedq_total_tokens: int
    per_request_native: int
    per_request_mixedq: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def requirement(max_prompt_tokens: int, cap: int, batch: int) -> Requirement:
    per_native = max_prompt_tokens + cap
    per_mixedq = rounded_request_slots(max_prompt_tokens, cap)
    return Requirement(
        batch=batch,
        max_prompt_tokens=max_prompt_tokens,
        cap=cap,
        per_request_native=per_native,
        per_request_mixedq=per_mixedq,
        native_total_tokens=batch * per_native + 64,
        mixedq_total_tokens=batch * per_mixedq + 32,
    )


def available_kv_tokens(
    sizing: KVSizing,
    *,
    gpu_memory_gb: float,
    mem_fraction_static: float,
    activation_reserve_gb: float = 4.0,
) -> dict[str, Any]:
    if gpu_memory_gb <= 0 or not 0 < mem_fraction_static <= 1:
        raise ValueError("invalid GPU memory or mem_fraction_static")
    total = gpu_memory_gb * (1024 ** 3)
    static_budget = total * mem_fraction_static
    reserve = activation_reserve_gb * (1024 ** 3)
    weights = sizing.weights_bytes
    if weights is None:
        return {
            "status": "unknown",
            "reason": "checkpoint weight bytes unavailable; cannot separate weights from KV",
            "gpu_bytes": int(total),
            "static_budget_bytes": int(static_budget),
            "activation_reserve_bytes": int(reserve),
        }
    kv_budget = static_budget - weights - reserve
    if kv_budget <= 0:
        return {
            "status": "does-not-fit",
            "reason": "weights plus activation reserve exceed the static memory budget",
            "gpu_bytes": int(total),
            "static_budget_bytes": int(static_budget),
            "weights_bytes": int(weights),
            "activation_reserve_bytes": int(reserve),
            "kv_budget_bytes": int(kv_budget),
            "available_tokens": 0,
        }
    return {
        "status": "estimate",
        "gpu_bytes": int(total),
        "static_budget_bytes": int(static_budget),
        "weights_bytes": int(weights),
        "activation_reserve_bytes": int(reserve),
        "kv_budget_bytes": int(kv_budget),
        "available_tokens": int(kv_budget // sizing.bytes_per_token),
    }


def capacity_table(
    sizing: KVSizing,
    *,
    queue_counts: Mapping[int, int],
    max_prompt_tokens: int,
    cap: int,
    gpu_memory_gb: float,
    mem_fraction_static: float,
    activation_reserve_gb: float = 4.0,
) -> dict[str, Any]:
    available = available_kv_tokens(
        sizing,
        gpu_memory_gb=gpu_memory_gb,
        mem_fraction_static=mem_fraction_static,
        activation_reserve_gb=activation_reserve_gb,
    )
    rows = []
    for batch in sorted(queue_counts):
        need = requirement(max_prompt_tokens, cap, batch)
        row = need.to_dict()
        row["measurement_count"] = queue_counts[batch]
        if "available_tokens" in available:
            avail = available["available_tokens"]
            row["native_fits"] = need.native_total_tokens <= avail
            row["mixedq_fits"] = need.mixedq_total_tokens <= avail
            row["native_utilization"] = (
                need.native_total_tokens / avail if avail else None
            )
            row["mixedq_utilization"] = (
                need.mixedq_total_tokens / avail if avail else None
            )
        else:
            row["native_fits"] = None
            row["mixedq_fits"] = None
            row["native_utilization"] = None
            row["mixedq_utilization"] = None
        rows.append(row)
    return {
        "schema": "sdar-gsm-kv-capacity-v1",
        "sizing": sizing.to_dict(),
        "available": available,
        "max_prompt_tokens_used": max_prompt_tokens,
        "cap": cap,
        "rows": rows,
    }
