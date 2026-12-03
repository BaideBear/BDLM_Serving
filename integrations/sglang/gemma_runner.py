"""Dedicated TP1/eager DiffusionGemma execution on the pinned SRT ModelRunner.

No scheduler, native SRT KV allocation for requests, CUDA graphs, or sampling.
Use ``open_gemma_runner`` in a fresh process; call the model's native
``encode_text`` first, then ``runner.forward(make_forward_batch(...),
skip_attn_backend_init=True)``. Packed logits are in ``output.full_logits``.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from bdlm_serving.runtime.mixedq_gemma import GEMMA_SPARSE, GemmaMixedQPlan
from bdlm_serving.runtime.mixedq_gemma_packed import GemmaConditioningRows
from .gemma_entry import ARCH, DiffusionGemmaForBlockDiffusion, resolve_hf_class, resolve_srt_entry

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


_PAYLOAD_KEY = "bdlm_gemma_packed"


@dataclass(frozen=True)
class GemmaForwardPayload:
    """One immutable host-side plan and its native per-request encoder inputs."""

    plan: GemmaMixedQPlan
    encoder_caches: Mapping[str, object] = field(default_factory=dict, repr=False)
    conditioning: torch.Tensor | GemmaConditioningRows | None = field(default=None, repr=False)
    conditioning_mask: torch.Tensor | None = field(default=None, repr=False)

    def __post_init__(self):
        if (not isinstance(self.plan, GemmaMixedQPlan) or self.plan.mode != GEMMA_SPARSE
                or not self.plan.groups or not self.plan.flat_size):
            raise ValueError("packed Gemma requires a nonempty sparse GemmaMixedQPlan")
        if not isinstance(self.encoder_caches, Mapping):
            raise TypeError("encoder_caches must be a request-ID mapping")
        caches = dict(self.encoder_caches)
        request_ids = {request.request_id for request in self.plan.requests}
        if caches.keys() - request_ids or any(cache is None for cache in caches.values()):
            raise ValueError("encoder_caches contains an unknown request or null cache")
        object.__setattr__(self, "encoder_caches", MappingProxyType(caches))


def make_forward_batch(payload: GemmaForwardPayload, input_ids: torch.Tensor) -> ForwardBatch:
    """Wrap packed int64 [Q] IDs in SRT's eager DLLM_EXTEND transport."""
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    if not isinstance(payload, GemmaForwardPayload):
        raise TypeError("expected GemmaForwardPayload")
    plan = payload.plan
    if (not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long
            or input_ids.shape != (plan.flat_size,)):
        raise ValueError("expected int64 input_ids in packed [Q] order")
    device = input_ids.device
    # None of these rows owns native SRT request/KV slots. The plan's physical
    # slot IDs belong exclusively to the packed decoder's slabs.
    ends = tuple(g.encoder_end for g in plan.groups)
    return ForwardBatch(
        forward_mode=ForwardMode.DLLM_EXTEND,
        batch_size=plan.group_count,
        input_ids=input_ids,
        positions=torch.tensor(plan.flat_positions, dtype=torch.long, device=device),
        req_pool_indices=torch.empty(0, dtype=torch.long, device=device),
        seq_lens=torch.tensor(ends, dtype=torch.long, device=device),
        seq_lens_sum=sum(ends),
        out_cache_loc=torch.empty(0, dtype=torch.long, device=device),
        extend_num_tokens=plan.flat_size,
        model_specific_states={_PAYLOAD_KEY: payload},
    )


def packed_payload(batch, input_ids, positions) -> GemmaForwardPayload:
    """Fail closed on untagged, native-cache, or padded runner forwards."""
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    states = batch.model_specific_states if isinstance(batch, ForwardBatch) else None
    payload = states.get(_PAYLOAD_KEY) if isinstance(states, dict) else None
    if not isinstance(payload, GemmaForwardPayload):
        raise ValueError("ForwardBatch is missing a typed GemmaForwardPayload")
    plan = payload.plan
    if (batch.forward_mode != ForwardMode.DLLM_EXTEND
            or batch.batch_size != plan.group_count or batch.extend_num_tokens != plan.flat_size
            or input_ids is not batch.input_ids or positions is not batch.positions
            or not isinstance(input_ids, torch.Tensor) or input_ids.dtype != torch.long
            or input_ids.shape != (plan.flat_size,)
            or not isinstance(positions, torch.Tensor) or positions.dtype != torch.long
            or positions.shape != input_ids.shape or positions.device != input_ids.device
            or batch.input_embeds is not None
            or batch.global_num_tokens_cpu is not None or batch.global_num_tokens_gpu is not None
            or batch.spec_info is not None or batch.return_logprob
            or getattr(batch, "bdlm_mixedq", None) is not None
            or batch.req_to_token_pool is not None or batch.token_to_kv_pool is not None
            or batch.attn_backend is not None
            or any(not isinstance(t, torch.Tensor) or t.numel()
                   for t in (batch.req_pool_indices, batch.out_cache_loc))):
        raise ValueError("Gemma requires an unpadded eager DLLM_EXTEND batch without native KV ownership")
    if not torch.equal(positions, torch.tensor(plan.flat_positions, dtype=torch.long, device=positions.device)):
        raise ValueError("ForwardBatch.positions disagrees with the packed plan")
    return payload


def load_model_runner(runner, *, encoder_capacity=None, canvas_capacity=None, route=None, logit_storage="baseline",
                      reuse_canonical_plan=False, share_encoder_requirements=False):
    """Specialize weight loading while leaving the worker's runner and TP lifecycle intact."""
    from sglang.srt.model_loader.utils import get_model_architecture
    from sglang.srt.utils.common import get_available_gpu_memory

    checkpoint = Path(runner.server_args.model_path).resolve(strict=True)
    entry = resolve_srt_entry(checkpoint)
    if get_model_architecture(runner.model_config) != (entry, ARCH) or not runner.model_config.is_generation:
        raise RuntimeError("refusing substituted DiffusionGemma runner architecture")
    before = get_available_gpu_memory(runner.device, runner.gpu_id)
    runner.model = entry.load_weights(checkpoint, device=f"cuda:{runner.gpu_id}", route=route,
                                      encoder_capacity=encoder_capacity, canvas_capacity=canvas_capacity,
                                      logit_storage=logit_storage, reuse_canonical_plan=reuse_canonical_plan,
                                      share_encoder_requirements=share_encoder_requirements)
    runner.dtype = runner.model_config.dtype
    runner.sliding_window_size = None
    runner.weight_load_mem_usage = before - get_available_gpu_memory(runner.device, runner.gpu_id)


def load_service_model(runner):
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute

    route = GemmaAttentionRoute(os.environ.get("BDLM_MIXEDQ_GEMMA_SLIDING", "flashinfer_fa2"),
                                os.environ.get("BDLM_MIXEDQ_GEMMA_FULL", "sglang_triton"))
    logit_storage = os.environ.get("BDLM_MIXEDQ_GEMMA_LOGIT_STORAGE", "baseline")
    reuse_name = "BDLM_MIXEDQ_GEMMA_REUSE_CANONICAL"
    share_name = "BDLM_MIXEDQ_GEMMA_SHARE_ENCODER_REQUIREMENTS"
    reuse, share = os.environ.get(reuse_name, "0"), os.environ.get(share_name, "0")
    if reuse not in ("0", "1") or share not in ("0", "1"):
        raise ValueError(f"{reuse_name} and {share_name} must be 0 or 1")
    load_model_runner(runner, route=route, logit_storage=logit_storage,
                      reuse_canonical_plan=reuse == "1", share_encoder_requirements=share == "1")


@contextmanager
def open_gemma_runner(checkpoint, *, encoder_capacity=None, canvas_capacity=None, route=None):
    """Initialize the real pinned runner and yield it on the only visible GPU.

    SRT initializes NCCL/TP and its usual small pools/backend. Only load_model
    is specialized: the native checkpoint loader preserves HF weight tying.
    The native torch backend is inert for these forwards; physical attention
    is the packed core's indexed per-layer backend (default SGLang Triton).
    """
    if torch.distributed.is_initialized() or torch.cuda.device_count() != 1:
        raise RuntimeError("Gemma P0 requires a fresh process with exactly one visible CUDA device")
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel,
    )
    from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.common import get_open_port

    checkpoint = Path(checkpoint).resolve(strict=True)
    entry_cls = resolve_srt_entry(checkpoint)
    resolve_hf_class()
    server = ServerArgs(
        model_path=str(checkpoint), model_impl="sglang", trust_remote_code=False,
        load_format="safetensors", dtype="bfloat16", kv_cache_dtype="bfloat16",
        device="cuda", tp_size=1, pp_size=1, dp_size=1, ep_size=1,
        enable_multimodal=False, attention_backend="torch_native", page_size=1,
        max_total_tokens=1, max_running_requests=1, mem_fraction_static=0.90,
        disable_cuda_graph=True, enable_piecewise_cuda_graph=False,
        disable_hybrid_swa_memory=True, disable_radix_cache=True, disable_overlap_schedule=True,
        skip_tokenizer_init=True, disable_custom_all_reduce=True,
    )
    config = ModelConfig.from_server_args(server)
    # The pin's architecture list omits Gemma. Native cross-attention
    # scheduling is not enabled; this flag records the actual model structure.
    config.is_encoder_decoder = True
    if not config.is_generation:
        raise RuntimeError("packed DiffusionGemma must be a generation model")

    class GemmaModelRunner(ModelRunner):
        def load_model(self):
            load_model_runner(self, encoder_capacity=encoder_capacity, canvas_capacity=canvas_capacity, route=route)

    initialize_moe_config(server)
    initialize_fp8_gemm_config(server)
    try:
        runner = GemmaModelRunner(
            model_config=config, mem_fraction_static=server.mem_fraction_static,
            gpu_id=0, tp_rank=0, tp_size=1, moe_ep_rank=0, moe_ep_size=1,
            pp_rank=0, pp_size=1, nccl_port=get_open_port(), server_args=server,
        )
        if (type(runner.model) is not entry_cls or type(runner.attn_backend) is not TorchNativeAttnBackend
                or runner.graph_runner is not None or runner.piecewise_cuda_graph_runner is not None
                or type(runner).forward is not ModelRunner.forward):
            raise RuntimeError("unexpected ModelRunner loader, backend, or eager execution path")
        yield runner
    finally:
        if torch.distributed.is_initialized():
            destroy_model_parallel()
            destroy_distributed_environment()
