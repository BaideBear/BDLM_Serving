"""Request/canvas-local expert dispatch for a packed DiffusionGemma decoder.

Install the dispatchers once, after loading each model and before serving.
The per-forward scope does not replace methods or acquire a model lock.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, wraps
from itertools import accumulate

import torch


_LAYER_COUNT = 30
_INSTALLATION = "_bdlm_expert_group_scope"
EXPERT_BACKENDS = ("hf_grouped", "hf_packed", "sglang_fused_tanh")


@dataclass
class ExpertGroupStats:
    group_qlens: tuple[int, ...]
    layer_calls: int = 0
    expert_group_calls: int = 0

    @property
    def mixed_layer_calls(self):
        return self.layer_calls if len(self.group_qlens) > 1 else 0


@dataclass(frozen=True)
class _Scope:
    rows: int
    groups: tuple[slice, ...]
    stats: ExpertGroupStats
    backend: str


@cache
def _fused_expert_api():
    from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts, gelu_tanh_and_mul
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    if not callable(gelu_tanh_and_mul):
        raise RuntimeError("SGLang CUDA tanh GELU is unavailable")
    return fused_experts, MoeRunnerConfig, StandardTopKOutput


def validate_expert_backend(model, backend):
    if backend not in EXPERT_BACKENDS:
        raise ValueError(f"unknown Gemma experts backend: {backend}")
    if backend == "sglang_fused_tanh":
        if model.config.text_config.hidden_activation != "gelu_pytorch_tanh":
            raise ValueError("SGLang fused Gemma experts require the checkpoint's tanh GELU")
        _fused_expert_api()


def _fused_tanh(module, hidden_states, top_k_index, top_k_weights):
    fused_experts, config_type, topk_type = _fused_expert_api()
    # The Gemma router has already normalized and scaled these weights.
    # Fused experts consumes selected IDs and weights only.
    topk = topk_type(top_k_weights.float().contiguous(), top_k_index.int().contiguous(), None)
    config = config_type(num_experts=module.num_experts, num_local_experts=module.num_experts,
                         activation="gelu_tanh", inplace=False)
    return fused_experts(hidden_states.contiguous(), module.gate_up_proj, module.down_proj, topk, config)


def _dispatcher(module, forward, layer_index, active):
    @wraps(forward)
    def dispatch(*args, **kwargs):
        scope = active.get()
        if scope is None:
            return forward(*args, **kwargs)
        if layer_index != scope.stats.layer_calls:
            raise RuntimeError("Gemma experts must run once per decoder layer in order")
        output = grouped(scope, *args, **kwargs)
        scope.stats.layer_calls += 1
        scope.stats.expert_group_calls += len(scope.groups) if scope.backend == "hf_grouped" else 1
        return output

    def grouped(scope, hidden_states, top_k_index, top_k_weights):
        if not (
            hidden_states.ndim == top_k_index.ndim == top_k_weights.ndim == 2
            and hidden_states.shape[0] == top_k_index.shape[0] == scope.rows
            and top_k_index.shape == top_k_weights.shape
        ):
            raise ValueError("Gemma expert inputs must match the packed 2-D token geometry")
        if scope.backend == "sglang_fused_tanh":
            return _fused_tanh(module, hidden_states, top_k_index, top_k_weights)
        if scope.backend == "hf_packed" or len(scope.groups) == 1:
            return forward(hidden_states, top_k_index, top_k_weights)
        return torch.cat([
            forward(hidden_states[part], top_k_index[part], top_k_weights[part])
            for part in scope.groups
        ], dim=0)

    setattr(dispatch, _INSTALLATION, active)
    return dispatch


def install_expert_groups(model):
    """Idempotently install on the native HF model, before concurrent use."""
    if getattr(model, _INSTALLATION, None) is not None:
        return
    layers = tuple(model.model.decoder.layers)
    experts = tuple(getattr(layer, "experts", None) for layer in layers)
    if (
        len(experts) != _LAYER_COUNT
        or len({id(module) for module in experts}) != _LAYER_COUNT
        or any(not callable(getattr(module, "forward", None)) for module in experts)
    ):
        raise ValueError("expected 30 distinct DiffusionGemma decoder experts modules")
    originals = tuple(module.forward for module in experts)
    if any(hasattr(forward, _INSTALLATION) for forward in originals):
        raise ValueError("decoder experts are already installed on another model")

    active = ContextVar("gemma_expert_groups", default=None)
    for index, (module, forward) in enumerate(zip(experts, originals)):
        module.forward = _dispatcher(module, forward, index, active)
    setattr(model, _INSTALLATION, active)


@contextmanager
def expert_groups(model, request_qlens, *, backend="hf_grouped"):
    """Scope one synchronous decoder forward with request-major head/tail rows.

    Example: ``((32,), (256, 256), (64,))`` dispatches four native expert
    calls per layer. A zero tail is equivalent to an omitted tail. This does
    not route tokens: it slices the hidden states, router indices and router
    weights together, then restores the same row order.
    """
    requests = tuple(tuple(lengths) for lengths in request_qlens)
    if not requests or any(
        len(lengths) not in (1, 2)
        or any(type(q) is not int or q < 0 for q in lengths)
        or lengths[0] == 0
        for lengths in requests
    ):
        raise ValueError("expected nonempty per-request (head_q[, tail_q]) lengths")
    validate_expert_backend(model, backend)
    qlens = tuple(q for lengths in requests for q in lengths if q)
    active = getattr(model, _INSTALLATION, None)
    if active is None:
        raise RuntimeError("call install_expert_groups(model) before using expert_groups")
    if active.get() is not None:
        raise RuntimeError("nested Gemma expert-group scopes on the same model")

    ends = tuple(accumulate(qlens, initial=0))
    stats = ExpertGroupStats(qlens)
    scope = _Scope(ends[-1], tuple(slice(a, b) for a, b in zip(ends, ends[1:])), stats, backend)
    token = active.set(scope)
    try:
        yield stats
        calls_per_layer = len(scope.groups) if backend == "hf_grouped" else 1
        if (stats.layer_calls, stats.expert_group_calls) != (_LAYER_COUNT, _LAYER_COUNT * calls_per_layer):
            raise RuntimeError("incomplete Gemma decoder expert-group dispatch")
    finally:
        active.reset(token)
