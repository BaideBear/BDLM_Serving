"""CPU KV-capacity preflight using the actual templated token counts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping

_DTYPE_BYTES = {"bfloat16": 2, "bf16": 2, "float16": 2, "fp16": 2,
                "float32": 4, "fp32": 4}


class CapacityError(ValueError):
    pass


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


def load_kv_sizing(checkpoint: str | Path) -> KVSizing:
    checkpoint = Path(checkpoint)
    try:
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CapacityError(f"cannot read {checkpoint}/config.json: {exc}") from exc
    try:
        layers = int(config["num_hidden_layers"])
        heads = int(config["num_attention_heads"])
        kv_heads = int(config.get("num_key_value_heads", heads))
        head_dim = int(config.get("head_dim") or int(config["hidden_size"]) // heads)
        dtype = str(config.get("torch_dtype") or config.get("dtype") or "bfloat16").lower()
    except (KeyError, TypeError, ValueError) as exc:
        raise CapacityError(f"incomplete LLaDA KV geometry: {exc}") from exc
    if min(layers, kv_heads, head_dim) <= 0:
        raise CapacityError("LLaDA KV geometry must be positive")
    if dtype not in _DTYPE_BYTES:
        raise CapacityError(f"unsupported checkpoint dtype {dtype!r}")
    dtype_bytes = _DTYPE_BYTES[dtype]
    shards = sorted(checkpoint.glob("*.safetensors"))
    return KVSizing(
        schema="llada-gsm-kv-sizing-v1", checkpoint=str(checkpoint), layers=layers,
        kv_heads=kv_heads, head_dim=head_dim, dtype=dtype, dtype_bytes=dtype_bytes,
        bytes_per_token=2 * layers * kv_heads * head_dim * dtype_bytes,
        weights_bytes=sum(path.stat().st_size for path in shards) if shards else None,
        weights_source="safetensors-file-sizes" if shards else "unavailable")


def required_max_total_tokens(max_prompt_tokens: int, cap: int, batch: int,
                              reserve_batches: int = 0) -> int:
    if max_prompt_tokens <= 0 or cap <= 0 or batch <= 0 or reserve_batches < 0:
        raise ValueError("capacity inputs must be positive/nonnegative")
    return (batch + reserve_batches) * (max_prompt_tokens + cap)
