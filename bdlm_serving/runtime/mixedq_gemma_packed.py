"""One native DiffusionGemma decoder call per sparse Mixed-Q wave."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from math import isfinite
from threading import RLock
from types import MappingProxyType

import torch

from .mixedq_backends import GroupedAttention
from .mixedq_gemma import GEMMA_SPARSE, GemmaArchitecture, GemmaMixedQPlan, build_plan, is_canonical_plan
from .mixedq_timing import detailed_forward, host_nvtx


__all__ = ["GemmaAttentionRoute", "GemmaConditioningRows", "GemmaPackedDecoder", "PackedGemmaDecoder"]

_ATTENTION_ALIAS = "bdlm_gemma_packed_indexed"
_ATTENTION_LOCK = RLock()
_I32_MAX = 2**31 - 1


@dataclass(frozen=True)
class GemmaConditioningRows:
    """Borrowed sampler signals in packed Q order, with None for cold rows."""

    values: tuple[torch.Tensor | None, ...]


def _chunked_conditioning(logits, embedding, rows):
    """Compute native soft embeddings with bounded FP32 softmax temporaries."""
    weight = embedding.weight
    scaled = embedding.embed_scale.to(weight.dtype)
    sparse = isinstance(logits, GemmaConditioningRows)
    values = logits.values if sparse else logits
    signal = weight.new_empty((1, len(values), weight.shape[1]))
    for start in range(0, len(values), rows):
        stop = min(start + rows, len(values))
        block = values[start:stop]
        if sparse:
            first = next((row for row in block if row is not None), None)
            if first is None:
                signal[:, start:stop].zero_()
                continue
            zero = torch.zeros_like(first)
            missing = torch.tensor([row is None for row in block], device=weight.device)
            block = torch.stack([zero if row is None else row for row in block])
        probs = block[None].softmax(dim=-1, dtype=torch.float32).to(weight.dtype)
        projected = torch.matmul(probs, weight) * scaled
        if sparse:
            projected.masked_fill_(missing[None, :, None], 0)
        signal[:, start:stop].copy_(projected)
        del block, probs
    return signal


@dataclass(frozen=True)
class GemmaAttentionRoute:
    sliding: str = "sglang_triton"
    full: str = "sglang_triton"

    def __post_init__(self):
        choices = {"sglang_triton", "flashinfer_fa2", "flashinfer_unified", "sgl_fa3"}
        if self.sliding not in choices or self.full not in choices | {
                "optimus_native_ragged_paged", "sglang_triton_bucketed", "sglang_triton_compact"}:
            raise ValueError("unknown indexed Gemma attention backend")
        if self.full == "sgl_fa3":
            raise ValueError("pinned FA3 does not support full-layer head_dim=512")

    def for_layer(self, layer):
        return {"sliding_attention": self.sliding, "full_attention": self.full}[layer.layer_type]


class GemmaPackedDecoder:
    """Persistent encoder and canvas K/V for an eval-mode native HF model.

    Capacities are slot budgets in one global address space, with valid physical
    IDs in ``[0, encoder_capacity + canvas_capacity)``. The two regions have
    distinct residency rules, but share one backing slab per layer and K/V
    tensor so Triton can index both directly. Omit both capacities to size from
    the plans and grow as needed without changing any slot IDs.

    Use one runner on one stream, serially, with no concurrent native forwards
    on its decoder. The caller owns allocation, request IDs/epochs and encoder
    execution. Change the epoch for a new incarnation of a request/cache, or
    explicitly reload its encoder K/V. Cache input is unpadded, batch-one HF
    dynamic encoder K/V with absolute positions starting at zero.
    """

    def __init__(self, model, *, encoder_capacity=None, canvas_capacity=None, route=GemmaAttentionRoute(),
                 logit_storage="baseline", reuse_canonical_plan=False, share_encoder_requirements=False,
                 conditioning_chunk_rows=0):
        if not isinstance(route, GemmaAttentionRoute):
            raise TypeError("expected an explicit GemmaAttentionRoute")
        if logit_storage not in ("baseline", "shared"):
            raise ValueError("unknown Gemma logit storage policy")
        if type(conditioning_chunk_rows) is not int or conditioning_chunk_rows < 0:
            raise ValueError("invalid Gemma self-conditioning chunk size")
        self.route = route
        self.logit_storage = logit_storage
        self._shared_logit_workspace = None
        self.conditioning_chunk_rows = conditioning_chunk_rows
        self.reuse_canonical_plan = reuse_canonical_plan
        self.share_encoder_requirements = share_encoder_requirements
        if (encoder_capacity is None) != (canvas_capacity is None):
            raise ValueError("specify both slot capacities or neither")
        self._capacity_limit = None
        if encoder_capacity is not None:
            if (type(encoder_capacity) is not int or encoder_capacity < 0
                    or type(canvas_capacity) is not int or canvas_capacity < 1
                    or encoder_capacity + canvas_capacity > _I32_MAX):
                raise ValueError("invalid encoder/canvas slot capacities")
            self._capacity_limit = encoder_capacity + canvas_capacity

        if model.training or model.config.model_type != "diffusion_gemma":
            raise ValueError("expected an eval-mode native DiffusionGemma model")
        self.model = model
        self.decoder = model.model.decoder
        weight = self.decoder.embed_tokens.weight
        self.device, self.dtype = weight.device, weight.dtype
        config = model.config.to_dict()
        if not config.get("architectures"):
            config["architectures"] = [type(model).__name__]
        if config.get("dtype") is None:
            config["dtype"] = str(self.dtype).removeprefix("torch.")
        if config["text_config"].get("dtype") is None:
            config["text_config"]["dtype"] = config["dtype"]
        self.architecture = GemmaArchitecture.from_config(config)
        self.layers = self.architecture.layers
        self.attentions = tuple(layer.self_attn for layer in self.decoder.layers)
        self.softcap = model.final_logit_softcapping
        if (not self.architecture.tie_word_embeddings or model.lm_head.weight is not weight
                or not isfinite(self.softcap) or self.softcap <= 0
                or self.softcap != self.architecture.final_logit_softcapping
                or len(self.attentions) != len(self.layers)
                or len(self.layers) != self.architecture.num_hidden_layers):
            raise ValueError("decoder layer count, tied LM head, or logits softcap is invalid")
        if self.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("packed Gemma requires BF16 or FP16 model weights")
        for attn, layer in zip(self.attentions, self.layers):
            if (attn.layer_idx != layer.index or attn.layer_type != layer.layer_type
                    or attn.head_dim != layer.head_dim or attn.is_causal
                    or attn.scaling != layer.attention_scale
                    or attn.num_key_value_groups != layer.num_q_heads // layer.num_kv_heads):
                raise ValueError(f"native decoder attention differs from layer {layer.index} contract")

        self._capacity = 0
        self._slabs = ()
        self._encoder = [{} for _ in self.layers]
        self._canvas = {}  # slot -> (request ID, absolute position, epoch), all layers

    def _check_plan(self, plan):
        if not isinstance(plan, GemmaMixedQPlan) or plan.mode != GEMMA_SPARSE:
            raise ValueError("expected a sparse GemmaMixedQPlan (one K/V write per packed Q)")
        arch, expected = plan.architecture, self.architecture
        if any(getattr(arch, name) != getattr(expected, name) for name in (
            "model_type", "text_model_type", "canvas_length", "hidden_size",
            "vocab_size", "num_hidden_layers", "layer_types", "layers",
            "final_logit_softcapping", "tie_word_embeddings",
        )):
            raise ValueError("plan architecture does not match the native decoder")
        # A plan is public and can be reconstructed with inconsistent derived
        # fields. Check its groups, row order and every physical slot against
        # the receipt before creating any GPU indices.
        if not (self.reuse_canonical_plan and is_canonical_plan(plan)) and plan != build_plan(
                plan.receipt, arch, group_order=plan.group_permutation):
            raise ValueError("plan metadata differs from its canonical receipt projection")
        if tuple(zip(plan.writes.request_ids, plan.writes.positions)) != tuple(
            zip(plan.flat_request_ids, plan.flat_positions)
        ) or plan.writes.rows != tuple(range(plan.flat_size)):
            raise ValueError("canvas writes are not in packed query order")

        last_slot = max(
            max(plan.writes.slots),
            max((r.slot for req in plan.receipt.requests for r in req.resident), default=-1),
        )
        needed = last_slot + 1
        if needed > _I32_MAX or (
            self._capacity_limit is not None and needed > self._capacity_limit
        ):
            raise ValueError(f"physical slot {last_slot} is outside the packed slab capacity")
        return needed

    def _reserve(self, needed):
        if needed <= self._capacity:
            return
        capacity = self._capacity_limit or needed
        slabs = []
        for layer in self.layers:
            shape = (capacity, layer.num_kv_heads, layer.head_dim)
            k = torch.empty(shape, device=self.device, dtype=self.dtype)
            v = torch.empty_like(k)
            if self._capacity:
                old_k, old_v = self._slabs[layer.index]
                k[:self._capacity].copy_(old_k)
                v[:self._capacity].copy_(old_v)
            slabs.append((k, v))
        self._slabs, self._capacity = tuple(slabs), capacity

    def _indices(self, rows):
        return torch.tensor(rows, device=self.device, dtype=torch.long)

    def _project_logits(self, hidden):
        if self.logit_storage == "shared":
            return self._project_logits_shared_storage(hidden)
        logits = self.model.lm_head(hidden).float()
        return logits.div_(self.softcap).tanh_().mul_(self.softcap)

    @contextmanager
    def shared_logit_workspace(self, max_rows):
        """Reserve logits once for a serial loop that consumes each wave before the next."""
        if (self.logit_storage != "shared" or self._shared_logit_workspace is not None
                or type(max_rows) is not int or max_rows < 1):
            raise ValueError("logit workspace requires exclusive shared storage and a positive row capacity")
        vocab = self.model.lm_head.out_features
        self._shared_logit_workspace = torch.empty((max_rows, vocab), dtype=torch.float32, device=self.device)
        try:
            yield
        finally:
            self._shared_logit_workspace = None

    def _project_logits_shared_storage(self, hidden):
        """Project in model dtype, then widen in disjoint row ranges on the current stream."""
        head = self.model.lm_head
        if (type(head) is not torch.nn.Linear or head.bias is not None or hidden.ndim != 2
                or hidden.dtype != torch.bfloat16 or head.weight.dtype != hidden.dtype or torch.is_autocast_enabled()):
            raise ValueError("shared logits storage requires a bias-free BF16 linear head with autocast disabled")
        rows, vocab = hidden.size(0), head.out_features
        workspace = self._shared_logit_workspace
        if workspace is None:
            logits = torch.empty((rows, vocab), dtype=torch.float32, device=hidden.device)
        else:
            if rows > workspace.size(0):
                raise ValueError("physical Q exceeds the reserved Gemma logit workspace")
            logits = workspace[:rows]
        packed = logits.view(hidden.dtype).view(-1)[:rows*vocab].view_as(logits)
        torch.mm(hidden, head.weight.t(), out=packed)

        # On the same stream, [left:right) in FP32 starts at or after the end
        # of all BF16 rows still live. The first row requires one temporary.
        right = rows
        while right > 1:
            left = (right + 1)//2
            logits[left:right].copy_(packed[left:right])
            right = left
        if right:
            logits[:1].copy_(packed[:1].clone())
        return logits.div_(self.softcap).tanh_().mul_(self.softcap)

    def release_request(self, owner, start, stop):
        """Invalidate a finished request's private slab before another owner gets it."""
        self.release_slots(owner, range(start, min(stop, self._capacity)))

    def release_slots(self, owner, slots):
        """Invalidate the exact physical addresses returned to the allocator."""
        slots = tuple(slots)
        for bank in self._encoder:
            for slot in slots:
                tags = bank.get(slot)
                if tags:
                    if any(tag[0] != owner for tag in tags):
                        raise RuntimeError("Gemma release crossed a live encoder owner")
                    del bank[slot]
        for slot in slots:
            tag = self._canvas.get(slot)
            if tag:
                if tag[0] != owner:
                    raise RuntimeError("Gemma release crossed a live canvas owner")
                del self._canvas[slot]

    def _encoder_reads(self, plan):
        epochs = {r.request_id: r.kv_epoch for r in plan.receipt.requests}
        if self.share_encoder_requirements:
            return self._shared_encoder_reads(plan, epochs)
        required = [{} for _ in self.layers]
        for group in plan.groups:
            owner = group.request_id
            for read in group.layer_reads:
                for pos, slot in zip(read.encoder_positions, read.encoder_slots):
                    required[read.layer_index].setdefault(slot, set()).add(
                        (owner, pos, epochs[owner])
                    )
        return required

    def _shared_encoder_reads(self, plan, epochs):
        required = []
        by_layout = {}
        for layer in self.layers:
            layout = tuple((group.layer_reads[layer.index].encoder_positions,
                            group.layer_reads[layer.index].encoder_slots) for group in plan.groups)
            requirements = by_layout.get(layout)
            if requirements is None:
                owners = {}
                for group, (positions, slots) in zip(plan.groups, layout):
                    owner = group.request_id
                    for pos, slot in zip(positions, slots):
                        owners.setdefault(slot, set()).add((owner, pos, epochs[owner]))
                requirements = MappingProxyType({slot: frozenset(tags) for slot, tags in owners.items()})
                by_layout[layout] = requirements
            # Share immutable requirements. Live banks and every comparison
            # against their current (owner, position, epoch) stay per layer.
            required.append(requirements)
        return required

    def _load_encoder(self, plan, caches_by_request, required, needed, *, refresh):
        if not isinstance(caches_by_request, Mapping):
            raise TypeError("encoder caches must map request IDs to native HF caches")
        requests = {r.request_id: r for r in plan.receipt.requests}
        transfers = []
        checked = set()
        for layer, owners, resident in zip(self.layers, required, self._encoder):
            index = layer.index
            by_request = {}
            for slot, tags in owners.items():
                if not refresh and tags.issubset(resident.get(slot, ())):
                    continue
                owner, pos, _ = min(tags)
                cache = caches_by_request.get(owner)
                if cache is None:
                    raise ValueError(f"request {owner!r} needs an encoder cache")
                if any(caches_by_request.get(tag[0]) is not cache for tag in tags):
                    raise ValueError("shared encoder slot requires the same source cache")
                by_request.setdefault(owner, []).append((slot, pos, tags))

            for owner, rows in by_request.items():
                cache = caches_by_request[owner]
                prefix_end = requests[owner].prefix_end
                if owner not in checked:
                    if (cache.is_compileable or len(cache.layers) != len(self.layers)
                            or cache.get_seq_length() != prefix_end):
                        raise ValueError(f"request {owner!r} needs dynamic encoder K/V ending at {prefix_end}")
                    checked.add(owner)
                base = layer.decoder_encoder_window_start(prefix_end)
                cache_layer = cache.layers[index]
                k, v = cache_layer.keys, cache_layer.values
                shape = (1, layer.num_kv_heads, prefix_end - base, layer.head_dim)
                if (any(not isinstance(t, torch.Tensor) or tuple(t.shape) != shape
                        or t.device != self.device or t.dtype != self.dtype for t in (k, v))
                        or any(not base <= pos < prefix_end for _, pos, _ in rows)):
                    raise ValueError(f"invalid encoder K/V for request {owner!r}, layer {index}")
                transfers.append((index, rows, base, k, v))

        if not transfers:
            return
        self._reserve(needed)
        # Mark touched slots invalid before issuing writes. Publish residency
        # only after the entire import has succeeded.
        for index, rows, _, _, _ in transfers:
            for slot, _, _ in rows:
                self._encoder[index].pop(slot, None)
                self._canvas.pop(slot, None)
        for index, rows, base, k, v in transfers:
            dst = self._indices([slot for slot, _, _ in rows])
            src = self._indices([pos - base for _, pos, _ in rows])
            slab_k, slab_v = self._slabs[index]
            slab_k.index_copy_(0, dst, k[0].transpose(0, 1).index_select(0, src))
            slab_v.index_copy_(0, dst, v[0].transpose(0, 1).index_select(0, src))
        for index, rows, _, _, _ in transfers:
            self._encoder[index].update((slot, tags) for slot, _, tags in rows)

    @torch.inference_mode()
    def load_encoder(self, plan, caches_by_request):
        """Import/refresh the native encoder K/V referenced by this plan."""
        needed = self._check_plan(plan)
        self._load_encoder(plan, caches_by_request, self._encoder_reads(plan), needed, refresh=True)

    def _validate_inputs(self, plan, input_ids, conditioning, conditioning_mask):
        q = plan.flat_size
        if (not isinstance(input_ids, torch.Tensor) or input_ids.shape != (q,)
                or input_ids.dtype != torch.long or input_ids.device != self.device):
            raise ValueError("input_ids must be int64 [packed Q] on the model device")
        if isinstance(conditioning, GemmaConditioningRows):
            if (not self.conditioning_chunk_rows or conditioning_mask is not None
                    or len(conditioning.values) != q or any(
                        row is not None and (not isinstance(row, torch.Tensor)
                            or row.shape != (self.architecture.vocab_size,)
                            or row.dtype != self.dtype or row.device != self.device)
                        for row in conditioning.values)):
                raise ValueError("invalid borrowed Gemma conditioning rows")
        elif conditioning is not None and (
            not isinstance(conditioning, torch.Tensor) or not conditioning.is_floating_point()
            or conditioning.shape != (q, self.architecture.vocab_size)
            or conditioning.device != self.device
        ):
            raise ValueError("conditioning must be floating [packed Q, vocab] on the model device")
        if conditioning_mask is not None and (
            conditioning is None or not isinstance(conditioning_mask, torch.Tensor)
            or conditioning_mask.shape != (q,) or conditioning_mask.dtype != torch.bool
            or conditioning_mask.device != self.device
        ):
            raise ValueError("conditioning_mask requires conditioning and bool [packed Q] on the model device")
        if (self.model.training or self.decoder.training
                or self.decoder.embed_tokens.weight.device != self.device
                or self.decoder.embed_tokens.weight.dtype != self.dtype
                or self.model.lm_head.weight is not self.decoder.embed_tokens.weight):
            raise ValueError("model must remain on the original device/dtype, tied and in eval mode")

    def _prepare_attention(self, plan, layer, reads):
        grouped = GroupedAttention(plan.group_qlens, reads, self.device)
        return grouped.prepare(self.route.for_layer(layer), layer.num_q_heads, layer.num_kv_heads,
                               layer.head_dim, self.dtype, scale=layer.attention_scale)

    def _forward(self, plan, input_ids, conditioning, conditioning_mask, required, needed):
        from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
            ALL_ATTENTION_FUNCTIONS,
        )

        with host_nvtx("live_kv_validation"):
            for index, (owners, resident) in enumerate(zip(required, self._encoder)):
                if any(not tags.issubset(resident.get(slot, ())) for slot, tags in owners.items()):
                    raise ValueError(f"unloaded or stale encoder slots at layer {index}; call load_encoder")
            epochs = {r.request_id: r.kv_epoch for r in plan.receipt.requests}
            for group in plan.groups:
                # The host plan guarantees identical canvas residents in all layers.
                read = group.layer_reads[0]
                for slot, pos in zip(read.resident_slots, read.resident_positions):
                    if self._canvas.get(slot) != (group.request_id, pos, epochs[group.request_id]):
                        raise ValueError(f"unwritten or stale canvas slot {slot} for {group.request_id!r}:{pos}")

        timing = detailed_forward()
        with host_nvtx("attention_metadata"), timing.device_interval("metadata_prepare") if timing else nullcontext():
            self._reserve(needed)
            dst = self._indices(plan.writes.slots)
            positions = self._indices(plan.flat_positions)[None, :]
            prepared = {}
            layer_runs = []
            for layer in self.layers:
                reads = tuple(g.layer_reads[layer.index].visible_slots for g in plan.groups)
                key = (self.route.for_layer(layer), layer.num_q_heads, layer.num_kv_heads,
                       layer.head_dim, layer.attention_scale, reads)
                if key not in prepared:
                    prepared[key] = self._prepare_attention(plan, layer, reads)
                layer_runs.append(prepared[key])

        visited = 0

        def attention(module, q, k, v, mask, *, scaling, is_causal, dropout, **kwargs):
            nonlocal visited
            index = module.layer_idx
            if (index != visited or index >= len(self.layers)
                    or module is not self.attentions[index]):
                raise RuntimeError("native decoder attention did not visit layers exactly once in order")
            layer = self.layers[index]
            q_shape = (1, layer.num_q_heads, plan.flat_size, layer.head_dim)
            kv_shape = (1, layer.num_kv_heads, plan.flat_size, layer.head_dim)
            if (q.shape != q_shape or k.shape != kv_shape or v.shape != kv_shape
                    or any(t.dtype != self.dtype or t.device != self.device for t in (q, k, v))
                    or mask is not None or scaling != layer.attention_scale or is_causal or dropout):
                raise RuntimeError(f"unexpected native Q/K/V contract at layer {index}")
            slab_k, slab_v = self._slabs[index]
            with timing.device_interval("kv_write") if timing else nullcontext():
                slab_k.index_copy_(0, dst, k[0].transpose(0, 1))
                slab_v.index_copy_(0, dst, v[0].transpose(0, 1))
            with timing.device_interval("group_rows") if timing else nullcontext():
                packed_q = q[0].transpose(0, 1).contiguous()
            phase = (timing.device_interval(f"attention.{layer.layer_type}.{self.route.for_layer(layer)}")
                     if timing else nullcontext())
            with phase:
                result = layer_runs[index](packed_q, slab_k, slab_v)
            visited += 1
            return result.unsqueeze(0), None

        # Use the pinned HF decoder for RoPE, projections, norms, experts and
        # self-conditioning. Only its attention dispatch is scoped to this wave.
        with _ATTENTION_LOCK, ExitStack() as stack:
            if _ATTENTION_ALIAS in ALL_ATTENTION_FUNCTIONS:
                raise RuntimeError("packed Gemma attention alias is already active")
            ALL_ATTENTION_FUNCTIONS[_ATTENTION_ALIAS] = attention
            stack.callback(ALL_ATTENTION_FUNCTIONS.__delitem__, _ATTENTION_ALIAS)
            configs = {}
            for attn in self.attentions:
                original = attn.config
                if id(original) not in configs:
                    scoped = copy(original)
                    scoped._attn_implementation_internal = _ATTENTION_ALIAS
                    configs[id(original)] = scoped
                attn.config = configs[id(original)]
                stack.callback(setattr, attn, "config", original)
            chunked_signal = None
            chunk_rows = self.conditioning_chunk_rows
            if conditioning is not None and chunk_rows and (
                    isinstance(conditioning, GemmaConditioningRows) or plan.flat_size > chunk_rows):
                with host_nvtx("conditioning_projection"):
                    chunked_signal = _chunked_conditioning(conditioning, self.decoder.embed_tokens, chunk_rows)
            if conditioning_mask is not None or chunked_signal is not None:
                def prepare_conditioning(_module, args):
                    signal = args[1] if chunked_signal is None else chunked_signal
                    if conditioning_mask is not None:
                        signal = signal.masked_fill(~conditioning_mask[None, :, None], 0)
                    return args[0], signal

                hook = self.decoder.self_conditioning.register_forward_pre_hook(prepare_conditioning)
                stack.callback(hook.remove)

            for slot in plan.writes.slots:
                self._canvas.pop(slot, None)
                for bank in self._encoder:
                    bank.pop(slot, None)
            output = self.decoder(
                decoder_input_ids=input_ids[None, :],
                decoder_position_ids=positions,
                decoder_attention_mask=dict.fromkeys(self.architecture.layer_types),
                past_key_values=None,
                self_conditioning_logits=(None if conditioning is None or chunked_signal is not None
                                          else conditioning[None, :, :]),
            )
        if (visited != len(self.layers)
                or output.last_hidden_state.shape != (1, plan.flat_size, self.architecture.hidden_size)):
            raise RuntimeError("native decoder did not return all packed rows and layers")
        logits = self._project_logits(output.last_hidden_state[0])
        self._canvas.update(zip(plan.writes.slots, zip(
            plan.writes.request_ids, plan.writes.positions, plan.writes.epochs,
        )))
        return logits

    @torch.inference_mode()
    def forward(self, plan, input_ids, *, conditioning=None, conditioning_mask=None):
        """Execute one wave with already-loaded encoder K/V. Return FP32 [Q, vocab]."""
        needed = self._check_plan(plan)
        self._validate_inputs(plan, input_ids, conditioning, conditioning_mask)
        return self._forward(
            plan, input_ids, conditioning, conditioning_mask, self._encoder_reads(plan), needed,
        )

    @torch.inference_mode()
    def project(self, plan, input_ids, caches_by_request, *, conditioning=None, conditioning_mask=None):
        """Harness entry: import missing encoder K/V, then execute one packed wave."""
        with host_nvtx("canonical_plan_validation"):
            needed = self._check_plan(plan)
            self._validate_inputs(plan, input_ids, conditioning, conditioning_mask)
        with host_nvtx("encoder_requirements"):
            required = self._encoder_reads(plan)
        with host_nvtx("encoder_residency_or_import"):
            self._load_encoder(plan, caches_by_request, required, needed, refresh=False)
        return self._forward(plan, input_ids, conditioning, conditioning_mask, required, needed)


PackedGemmaDecoder = GemmaPackedDecoder
