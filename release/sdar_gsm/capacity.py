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
    # Per-rank figures when the model is sharded over several GPUs; 1 for a single GPU.
    tensor_parallel_size: int = 1
    checkpoint_bytes_per_token: int | None = None
    checkpoint_weights_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dtype_name(config: Mapping[str, Any]) -> str:
    value = config.get("torch_dtype") or config.get("dtype") or "bfloat16"
    if not isinstance(value, str):
        raise CapacityError("checkpoint dtype is not a string")
    return value.lower()


def load_kv_sizing(checkpoint: str | Path, tensor_parallel_size: int = 1) -> KVSizing:
    """KV and weight bytes of one rank.

    With tensor parallelism the key/value heads and the weights are split evenly over the
    ranks, so each GPU holds ``1 / tensor_parallel_size`` of both.
    """
    if type(tensor_parallel_size) is not int or tensor_parallel_size <= 0:
        raise CapacityError("tensor_parallel_size must be a positive integer")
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
    if kv_heads % tensor_parallel_size:
        raise CapacityError(
            f"{kv_heads} KV heads cannot be split over {tensor_parallel_size} tensor parallel ranks")
    per_rank_weights = None if weights_bytes is None else weights_bytes // tensor_parallel_size
    return KVSizing(
        schema="sdar-gsm-kv-sizing-v1",
        checkpoint=str(checkpoint),
        layers=layers,
        kv_heads=kv_heads // tensor_parallel_size,
        head_dim=head_dim,
        dtype=dtype,
        dtype_bytes=dtype_bytes,
        bytes_per_token=bytes_per_token // tensor_parallel_size,
        weights_bytes=per_rank_weights,
        weights_source=weights_source,
        tensor_parallel_size=tensor_parallel_size,
        checkpoint_bytes_per_token=bytes_per_token,
        checkpoint_weights_bytes=weights_bytes,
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


def paired_fifo_pool(plan) -> dict[str, Any]:
    """Use the same guaranteed pool on both arms; phases never overlap."""
    from release.benchmark_queue import resident_kv_bound

    per_phase = {}
    for name, items in (("warmup", plan.warmup), ("measurement", plan.measurement)):
        lengths = [len(item.input_ids) for item in items]
        per_phase[name] = {
            "native": resident_kv_bound(lengths, plan.batch, plan.cap, alignment=32) + 64,
            "mixedq": resident_kv_bound(lengths, plan.batch, plan.cap, alignment=32) + 32,
        }
    return {
        "method": "largest-live-subset-full-cap-v1",
        "phase_bounds": per_phase,
        "required_tokens": max(max(bounds.values()) for bounds in per_phase.values()),
    }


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


def bs256_pool_bounds(
    prompt_lengths: list[int],
    available_tokens: int | None,
    *,
    min_output_tokens: int = 64,
) -> dict[str, Any]:
    """Bound an explicit BS256 pool without using the max-prompt upper bound.

    The floor is the largest contiguous 256-prompt queue window plus a small
    decode reserve per request.  It is an operational admission floor, not a
    proof that every request can reach its 512-token cap.  The ceiling is the
    memory-feasibility estimate.
    """
    if len(prompt_lengths) < 256:
        raise CapacityError("BS256 pool bounds require at least 256 prompt lengths")
    if any(type(value) is not int or value <= 0 for value in prompt_lengths):
        raise CapacityError("prompt lengths must be positive integers")
    window_max = max(
        sum(prompt_lengths[start:start + 256])
        for start in range(len(prompt_lengths) - 255)
    )
    floor = window_max + 256 * min_output_tokens
    ceiling = available_tokens
    valid = ceiling is not None and floor <= ceiling
    return {
        "schema": "sdar-gsm-bs256-pool-bounds-v1",
        "window_max_prompt_tokens": window_max,
        "min_output_tokens": min_output_tokens,
        "floor_tokens": floor,
        "ceiling_tokens": ceiling,
        "valid": valid,
        "valid_range": [floor, ceiling] if valid else None,
        "guarantee": "admission floor plus small decode reserve; not a "
                     "512-token-cap guarantee",
    }
