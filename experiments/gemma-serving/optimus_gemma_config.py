"""Opt-in DiffusionGemma config, bounded KV planning, and LMDeploy bootstrap.

Importing this file does not register anything or start a worker. Call
``install(adapter_file=...)`` in the process which constructs the native
single-device executor, then ``engine_config(policy)`` or ``build_executor``.
The CLI runs a CPU/meta construction audit only; it never starts generation.
No upstream controller or adapter source is modified.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

ARCH = "DiffusionGemmaForBlockDiffusion"
BLOCK = 256
GiB = 1 << 30
_INSTALLATION = None
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


class GemmaConfigError(ValueError):
    pass


@dataclass(frozen=True)
class LayerKV:
    index: int
    kind: str
    heads: int
    head_dim: int
    retained_history: int | None

    def bytes_per_token(self, itemsize=2):
        return 2 * self.heads * self.head_dim * itemsize


@dataclass(frozen=True)
class Policy:
    max_batches: int = 8
    max_session_tokens: int = 1024
    block_size: int = 32
    cache_owner: str = "paged"
    max_prefill_tokens: int = 4096
    workspace_bytes: int = 4 * GiB
    fp32_canvas_copies: int = 2

    def __post_init__(self):
        if self.cache_owner not in ("paged", "hf"):
            raise GemmaConfigError("cache_owner must be paged or hf")
        if self.max_batches < 1 or self.max_session_tokens < BLOCK:
            raise GemmaConfigError("positive batch capacity and session >= B256 required")
        if self.block_size not in (16, 32):
            raise GemmaConfigError("Gemma head_dim=512 supports block_size 16 or 32")
        if self.max_prefill_tokens < 1 or self.workspace_bytes < 0:
            raise GemmaConfigError("invalid prefill/workspace budget")
        if self.fp32_canvas_copies < 2:
            raise GemmaConfigError("reserve at least two FP32 canvas-sized buffers")

    @property
    def logical_blocks(self):
        # The real engine reserves one block for dummy inputs/padding.
        return self.max_batches * math.ceil(self.max_session_tokens / self.block_size) + 1


def layer_specs(config) -> tuple[LayerKV, ...]:
    if getattr(config, "model_type", None) != "diffusion_gemma":
        raise GemmaConfigError("expected outer diffusion_gemma config")
    text = config.text_config
    kinds = text.layer_types
    if len(kinds) != text.num_hidden_layers or config.canvas_length != BLOCK:
        raise GemmaConfigError("invalid layer_types length or non-B256 checkpoint")
    rows = []
    for i, kind in enumerate(kinds):
        if kind == "sliding_attention":
            heads, dim, history = (
                text.num_key_value_heads, text.head_dim, text.sliding_window - 1,
            )
        elif kind == "full_attention":
            heads, dim, history = text.num_global_key_value_heads, text.global_head_dim, None
        else:
            raise GemmaConfigError(f"unsupported attention layer: {kind}")
        if heads < 1 or dim < 1 or (history is not None and history < 1):
            raise GemmaConfigError("invalid KV geometry")
        rows.append(LayerKV(i, kind, heads, dim, history))
    return tuple(rows)


def memory_plan(config, policy: Policy, *, checkpoint_bytes: int,
                device_bytes: int | None = None, itemsize: int = 2):
    """Conservative reservation arithmetic, not a measured GPU peak.

    Paged storage uses the native global block-table ID space for every layer.
    It does NOT pretend those IDs become sliding ring-buffer IDs. HF-owned KV
    instead reserves actual per-request sliding/full cache capacities and
    allocates zero native physical KV. Both keep fixed logical scheduler blocks.
    """
    if itemsize != 2:
        raise GemmaConfigError("this planner qualifies 16-bit model/KV storage only")
    layers = layer_specs(config)
    per_token = sum(row.bytes_per_token(itemsize) for row in layers)
    block_bytes = per_token * policy.block_size
    native_bytes = block_bytes * policy.logical_blocks if policy.cache_owner == "paged" else 0
    hf_bytes = 0
    if policy.cache_owner == "hf":
        hf_bytes = policy.max_batches * sum(
            row.bytes_per_token(itemsize) * min(
                policy.max_session_tokens,
                row.retained_history if row.retained_history is not None
                else policy.max_session_tokens,
            ) for row in layers
        )
    canvas_bytes = (
        policy.fp32_canvas_copies * policy.max_batches * BLOCK
        * config.text_config.vocab_size * 4
    )
    prefill_bytes = (
        policy.max_prefill_tokens + 2 * policy.max_batches
    ) * config.text_config.vocab_size * 2
    additional = native_bytes + hf_bytes + canvas_bytes + prefill_bytes + policy.workspace_bytes
    total = checkpoint_bytes + additional
    return {
        "policy": asdict(policy),
        "logical_blocks": policy.logical_blocks,
        "scheduler_reserved_blocks": 1,
        "layer_specs": [asdict(row) for row in layers],
        "heterogeneous_bytes_per_block": block_bytes,
        "homogeneous_envelope_bytes_per_block": (
            len(layers) * 2 * policy.block_size * max(r.heads for r in layers)
            * max(r.head_dim for r in layers) * itemsize
        ),
        "native_physical_kv_bytes": native_bytes,
        "hf_encoder_kv_reservation_bytes": hf_bytes,
        "canvas_fp32_reservation_bytes": canvas_bytes,
        "native_prefill_runtime_estimate_bytes": prefill_bytes,
        "workspace_reservation_bytes": policy.workspace_bytes,
        "checkpoint_tensor_bytes": checkpoint_bytes,
        "additional_reservation_bytes": additional,
        "planned_total_bytes": total,
        "device_budget_bytes": device_bytes,
        "fits_reservation": None if device_bytes is None else total <= device_bytes,
        "peak_memory_measured": False,
        "paged_storage_note": "global native block IDs; sliding policy is semantic, not a ring pool",
    }


def checkpoint_size(model_path):
    path = Path(model_path) / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    size = index["metadata"]["total_size"]
    if not isinstance(size, int) or size < 1:
        raise GemmaConfigError("checkpoint index lacks positive total_size")
    return size


def _load_adapter(adapter_file=None):
    if adapter_file is None:
        module = importlib.import_module("lmdeploy.pytorch.models.diffusion_gemma")
    else:
        path = Path(adapter_file).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        # The real native package supplies packed_batch and utils.cudagraph.
        name = f"lmdeploy.pytorch.models._gemma_config_adapter_{digest[:16]}"
        if name in sys.modules:
            module = sys.modules[name]
        else:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except Exception:
                del sys.modules[name]
                raise
    cls = getattr(module, ARCH)
    if not callable(getattr(cls, "weight_loading_report", None)):
        raise GemmaConfigError("adapter lacks the qualified streaming/empty weight loader")
    return cls


def install(*, adapter_file=None, adapter_class=None):
    """Register only this architecture and TP1 native worker/cache dispatch.

    Returns a reversible installation. Spawned processes must call this entry
    themselves; process-global injection is not an MP/Ray bootstrap mechanism.
    """
    global _INSTALLATION
    if _INSTALLATION is not None:
        cls = adapter_class or _load_adapter(adapter_file)
        if cls is not _INSTALLATION.adapter_class:
            raise GemmaConfigError("another Gemma adapter is already installed")
        return _INSTALLATION
    import optimus_gemma_config_worker as worker

    cls = adapter_class or _load_adapter(adapter_file)
    _INSTALLATION = worker.Installation(cls)
    try:
        _INSTALLATION.install()
    except Exception:
        _INSTALLATION.close()
        raise
    return _INSTALLATION


def engine_config(policy: Policy, **kwargs):
    """Bound the actual native engine configs without altering DLLM controls."""
    from lmdeploy.messages import PytorchEngineConfig

    fixed = dict(
        tp=1, dp=1, ep=1, distributed_executor_backend="uni",
        max_batch_size=policy.max_batches, session_len=policy.max_session_tokens,
        block_size=policy.block_size, num_gpu_blocks=policy.logical_blocks,
        num_cpu_blocks=0, enable_prefix_caching=False, quant_policy=0,
        enable_mp_engine=False,
        eager_mode=True, max_prefill_token_num=policy.max_prefill_tokens,
        dllm_block_length=BLOCK,
    )
    conflict = {k: v for k, v in kwargs.items() if k in fixed and v != fixed[k]}
    if conflict:
        raise GemmaConfigError(f"engine config conflicts with bounded Gemma policy: {conflict}")
    fixed.update(kwargs)
    cfg = PytorchEngineConfig(**fixed)
    # Native LMDeploy applies HF overrides only after its model builder.
    # Bind this installation to one policy; creating configs for a second
    # policy requires closing it and installing again, never silent mutation.
    if _INSTALLATION is None:
        raise GemmaConfigError("call install() before engine_config()")
    _INSTALLATION.policy = policy
    return cfg


def build_executor(model_path, policy: Policy, *, adapter_file=None, **engine_kwargs):
    """Construct the real UniExecutor/worker. Does not init, warm up, or run it."""
    install(adapter_file=adapter_file)
    cfg = engine_config(policy, **engine_kwargs)
    from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
    from lmdeploy.pytorch.engine.executor import build_executor as native_build

    return native_build(
        model_path=str(model_path),
        cache_config=ConfigBuilder.build_cache_config(cfg),
        backend_config=ConfigBuilder.build_backend_config(cfg),
        dist_config=ConfigBuilder.build_dist_config(cfg),
        misc_config=ConfigBuilder.build_misc_config(cfg),
        distributed_executor_backend="uni", device_type=cfg.device_type, dtype=cfg.dtype,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-file", type=Path, required=True)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--max-session-tokens", type=int, default=1024)
    parser.add_argument("--device-memory-gib", type=float, default=80)
    args = parser.parse_args(argv)
    # The check module contains the explicitly instrumented CPU/meta worker
    # construction; no GPU execution entry is exposed by this CLI.
    import optimus_gemma_config_test as tests

    tests.audit_logging()
    report = tests.cpu_checkpoint_build(
        args.checkpoint, args.adapter_file, args.native_source,
        Policy(max_batches=args.max_batches, max_session_tokens=args.max_session_tokens),
        int(args.device_memory_gib * GiB),
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


# CLI, package import, and sibling modules must share the same registry state.
sys.modules.setdefault("optimus_gemma_config", sys.modules[__name__])
if __name__ == "__main__":
    raise SystemExit(main())
