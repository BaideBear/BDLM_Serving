"""DiffusionGemma adapter for the native Optimus/LMDeploy DLLM model slot.

Source-of-truth copy for the independent clean-source clone.  It is installed
as ``lmdeploy/pytorch/models/diffusion_gemma.py`` and registered in the clone's
``module_map.py``; the shared upstream source is never modified.

Scope:
* model registration/config and the forward/get_logits/load_weights interface;
* Q tiers 32/64/128/256 = original LLaDA IBS 4/8/16/32 x 8;
* no row selection, budget decision, scheduler, unmask or EOS logic.

Decoder paths (one native step = one call):

``forward``
    Formal path.  ``_decoder_packed`` runs a single HF decoder call over one
    packed row: canvas ``sum(Q)``, KV ``sum(history)``, both in request order,
    isolated by a block-diagonal 4-D mask, so nothing is padded.  When that
    dense mask would exceed ``OPTIMUS_MASK_ELEMENT_BUDGET`` it falls back to
    ``_decoder_batched``, a padded-ragged batch with left-padded KV and
    explicitly masked padding.

``forward_reference``
    Comparison only.  ``_decoder_reference`` runs one call per request and is
    never the formal count.

Whatever runs, ``last_packed_stats`` records real physical work:
``physical_compute_rows == useful_rows + padded_rows``.  Padding is always
labelled and is never reported as no-padding native selection.

The native engine's KV/attention metadata is bridged to the HF DiffusionGemma
decoder; the remaining GPU checks are listed in ``ADAPTER_CHANGES.json``.
"""
from __future__ import annotations

import os
from typing import Any, Iterable, List, Optional

import torch
from torch import nn
import transformers
from transformers.cache_utils import DynamicCache
from transformers.configuration_utils import PretrainedConfig

try:
    from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
    from .utils.cudagraph import CudaGraphMixin
except ImportError:  # CPU import check outside the native LMDeploy tree
    StepContext = Any
    StepContextManager = Any

    class CudaGraphMixin:  # type: ignore[no-redef]
        pass
from .packed_batch import (
    PackedBatchError,
    gather_block_table,
    split_packed_batch,
)


BLOCK_LENGTH = 256
# Packed-varlen needs a dense block-diagonal mask of
# sum(Q) x (sum(history) + sum(Q)) booleans.  Above this budget we fall back to
# padded ragged, which needs batch x max(Q) x (max(history)+max(Q)) instead.
MASK_ELEMENT_BUDGET = int(
    os.environ.get("OPTIMUS_MASK_ELEMENT_BUDGET", str(1 << 26))
)
LLADA_IBS_TIERS = (4, 8, 16, 32)
IBS_Q_RATIO = 8
IBS_Q_TIERS = tuple(tier * IBS_Q_RATIO for tier in LLADA_IBS_TIERS)


def select_decoder_layout(
    total_q: int, total_kv: int, budget: int = MASK_ELEMENT_BUDGET
) -> str:
    """``packed_varlen`` when the block-diagonal mask fits, else ``padded_ragged``."""
    return "packed_varlen" if total_q * (total_kv + total_q) <= budget else "padded_ragged"


def validate_ibs_block(config: PretrainedConfig) -> tuple[int, ...]:
    block = getattr(config, "canvas_length", None)
    if block is None:
        block = getattr(config, "dllm_block_length", None)
    if block != BLOCK_LENGTH:
        raise ValueError(
            f"DiffusionGemma IBS adapter requires canvas_length={BLOCK_LENGTH}, "
            f"got {block!r}"
        )
    return IBS_Q_TIERS


def _as_cache(past_key_values: Any) -> Any:
    """Bridge native per-layer K/V lists to the HF decoder cache.

    This is the GPU integration point: the native cache layout and the HF
    DynamicCache sequence lengths must be checked on-device.  The adapter does
    not choose rows or alter the scheduler.
    """
    if past_key_values is None or isinstance(past_key_values, DynamicCache):
        return past_key_values
    if not isinstance(past_key_values, (list, tuple)):
        return past_key_values
    cache = DynamicCache()
    for layer_idx, item in enumerate(past_key_values):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError("native past_key_values is not a per-layer K/V list")
        cache.update(item[0], item[1], layer_idx)
    return cache


class DiffusionGemmaForBlockDiffusion(nn.Module, CudaGraphMixin):
    """Native-LMDeploy registration slot for the HF DiffusionGemma model."""

    def __init__(
        self,
        config: PretrainedConfig,
        ctx_mgr: StepContextManager,
        dtype: torch.dtype = None,
        device: torch.device = None,
        mask_element_budget: int = MASK_ELEMENT_BUDGET,
        weight_init: str = "auto",
    ):
        super().__init__()
        self.config = config
        self.mask_element_budget = int(mask_element_budget)
        self.ctx_mgr = ctx_mgr
        self.ibs_q_tiers = validate_ibs_block(config)
        dllm_cfg = getattr(ctx_mgr.build_ctx, "dllm_config", None)
        if dllm_cfg is not None:
            if getattr(dllm_cfg, "block_length", None) != BLOCK_LENGTH:
                raise ValueError("native DLLM block_length must be 256 for Gemma")
            config.dllm_block_length = dllm_cfg.block_length
        else:
            config.dllm_block_length = BLOCK_LENGTH

        # The native loader fills this module from the checkpoint weights.
        try:
            from transformers import DiffusionGemmaForBlockDiffusion as HFModel
        except ImportError as exc:
            raise RuntimeError(
                "DiffusionGemma adapter requires a transformers build with "
                "DiffusionGemmaForBlockDiffusion; native venv has "
                f"{transformers.__version__}"
            ) from exc

        # LMDeploy passes the target device into the constructor, then invokes
        # load_weights once PER SHARD.  Constructing 26B random CPU parameters
        # followed by .to(cuda) both wastes RAM and temporarily duplicates tied
        # encoder/decoder parameters before HF post_init ties them.
        # CPU eager construction remains available for the tiny forward tests.
        if weight_init not in ("auto", "empty", "eager"):
            raise ValueError("weight_init must be auto, empty, or eager")
        self._weight_device = torch.device(device or "cpu")
        empty = weight_init == "empty" or (
            weight_init == "auto" and self._weight_device.type != "cpu"
        )
        if empty:
            from accelerate import init_empty_weights

            # Keep RoPE frequencies, embedding scales, and other nonpersistent
            # buffers real.  to_empty() would silently leave these undefined.
            with torch.device("cpu"), init_empty_weights(include_buffers=False):
                self.model = HFModel(config)
            if dtype is not None:
                self.model.to(dtype=dtype)
            # Accelerate intercepts register_parameter, including HF tying.
            # Restore real object aliases AFTER leaving that context.
            self.model.tie_weights()
        else:
            self.model = HFModel(config)
            if dtype is not None or device is not None:
                self.model.to(dtype=dtype or self.model.dtype, device=device)
        self.lm_head = self.model.lm_head
        self._init_weight_loading()
        # Filled by every ``_decoder_batched`` call: real physical rows vs
        # useful rows, so padding can never be reported as native selection.
        self.last_packed_stats: Optional[dict] = None

    # ------------------------------------------------------------------
    # KV bridging
    # ------------------------------------------------------------------
    def _paged_kv_to_hf(self, blocks, block_table, *, history_len, block_size):
        """Native paged blocks -> HF ``[heads, history_len, head_dim]``.

        Native LMDeploy allocates ``(num_blocks, block_size, num_heads,
        head_dim)`` (``cache_engine`` -> ``attn_backend.get_k_block_shape``).
        HF ``DynamicCache`` wants ``(batch, num_heads, seq, head_dim)``.
        """
        if blocks.ndim != 4 or blocks.shape[1] != block_size:
            raise PackedBatchError(
                "native KV blocks must be "
                f"[num_blocks, {block_size}, num_heads, head_dim], "
                f"got {tuple(blocks.shape)}"
            )
        merged = gather_block_table(
            blocks, block_table, length=history_len, block_size=block_size,
        )
        return merged.transpose(0, 1)

    def _make_views(self, input_ids, position_ids, q_seqlens, q_start_loc,
                    block_offsets, history_lengths):
        """Split the flat native packed batch into one absolute view per request."""
        if input_ids is None:
            raise PackedBatchError("DiffusionGemma decoder requires input_ids")
        if q_seqlens is None:
            q_seqlens = [input_ids.numel()]
        return split_packed_batch(
            input_ids,
            position_ids,
            q_seqlens,
            q_start_loc=q_start_loc,
            block_offsets=block_offsets,
            history_lengths=history_lengths,
        )

    @staticmethod
    def _left_pad_valid(histories, max_kv, device):
        """Left-padded rows: each request's valid KV ends at the last column.

        HF slices the sliding window from the *right* edge of the cache using
        the cache's single scalar sequence length, so only left padding keeps
        a short request's effective window identical to the per-request
        reference.
        """
        valid = torch.zeros(
            (len(histories), max_kv), dtype=torch.bool, device=device
        )
        for row, history in enumerate(histories):
            if history:
                valid[row, max_kv - history:] = True
        return valid

    def _empty_cache(self, batch_size=1):
        """A per-layer zero-length HF cache so the decoder can run without KV."""
        cache = DynamicCache()
        weight = self.model.model.decoder.embed_tokens.weight
        text = self.config.text_config
        layer_types = getattr(text, "layer_types", None) or [
            "sliding_attention"
        ] * len(self.model.model.decoder.layers)
        for index, layer in enumerate(self.model.model.decoder.layers):
            attn = layer.self_attn
            if layer_types[index] == "full_attention":
                kv_heads = getattr(
                    text, "num_global_key_value_heads", text.num_key_value_heads
                )
                head_dim = getattr(text, "global_head_dim", attn.head_dim)
            else:
                kv_heads = text.num_key_value_heads
                head_dim = getattr(attn, "head_dim", text.head_dim)
            empty = torch.empty(
                (batch_size, kv_heads, 0, head_dim),
                dtype=weight.dtype,
                device=weight.device,
            )
            cache.update(empty, empty, index)
        return cache

    def _view_cache(self, past_key_values, view, block_size=None):
        """Reference path: build this one request's cache, no padding."""
        if past_key_values is None:
            return self._empty_cache()
        if isinstance(past_key_values, DynamicCache):
            if view.index != 0:
                raise PackedBatchError(
                    "a shared DynamicCache cannot be reused across packed requests"
                )
            return past_key_values
        if not isinstance(past_key_values, (list, tuple)):
            return _as_cache(past_key_values)
        if view.block_table is None:
            raise PackedBatchError(
                "native packed KV needs block_offsets; refusing to share a cache"
            )
        block_size = block_size or getattr(self.config, "block_size", None)
        if block_size is None:
            raise PackedBatchError(
                "native packed KV needs config.block_size for block-table gather"
            )
        cache = DynamicCache()
        for layer_idx, item in enumerate(past_key_values):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise PackedBatchError("native KV is not a per-layer K/V list")
            item = [t for t in item if isinstance(t, torch.Tensor)]
            if len(item) < 2:
                raise PackedBatchError("native KV layer has no K/V tensors")
            k = self._paged_kv_to_hf(
                item[0], view.block_table,
                history_len=view.history_len, block_size=block_size,
            )
            v = self._paged_kv_to_hf(
                item[1], view.block_table,
                history_len=view.history_len, block_size=block_size,
            )
            cache.update(k[None], v[None], layer_idx)
        return cache

    def _batched_cache(self, past_key_values, views, block_size):
        """One left-padded per-layer KV for the whole packed batch."""
        weight = self.model.model.decoder.embed_tokens.weight
        device = weight.device
        batch = len(views)
        histories = [view.history_len for view in views]
        if past_key_values is None:
            # No encoder KV at all: the cache really has zero length, even
            # though the requests declare a prefix length.
            return self._empty_cache(batch), torch.zeros(
                (batch, 0), dtype=torch.bool, device=device
            )

        if isinstance(past_key_values, DynamicCache):
            if batch != 1:
                raise PackedBatchError(
                    "a shared DynamicCache cannot be a packed batch cache"
                )
            length = past_key_values.get_seq_length()
            if length != histories[0]:
                raise PackedBatchError(
                    f"shared DynamicCache length {length} != history "
                    f"{histories[0]}"
                )
            return past_key_values, torch.ones(
                (1, length), dtype=torch.bool, device=device
            )

        if not isinstance(past_key_values, (list, tuple)):
            raise PackedBatchError("unsupported native past_key_values layout")
        if block_size is None:
            raise PackedBatchError(
                "native packed KV needs block_size for block-table gather"
            )

        max_kv = max(histories, default=0)
        valid_kv = self._left_pad_valid(histories, max_kv, device)
        cache = DynamicCache()
        for layer_idx, item in enumerate(past_key_values):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise PackedBatchError("native KV is not a per-layer K/V list")
            item = [t for t in item if isinstance(t, torch.Tensor)]
            if len(item) < 2:
                raise PackedBatchError("native KV layer has no K/V tensors")
            keys, values = [], []
            for view in views:
                if view.block_table is None:
                    raise PackedBatchError(
                        "native packed KV needs block_offsets per request"
                    )
                k = self._paged_kv_to_hf(
                    item[0], view.block_table,
                    history_len=view.history_len, block_size=block_size,
                )
                v = self._paged_kv_to_hf(
                    item[1], view.block_table,
                    history_len=view.history_len, block_size=block_size,
                )
                pad = max_kv - view.history_len
                if pad:
                    k = torch.nn.functional.pad(k, (0, 0, pad, 0))
                    v = torch.nn.functional.pad(v, (0, 0, pad, 0))
                keys.append(k)
                values.append(v)
            cache.update(torch.stack(keys), torch.stack(values), layer_idx)
        return cache, valid_kv

    # ------------------------------------------------------------------
    # attention masks
    # ------------------------------------------------------------------
    def _incoming_canvas_mask(self, incoming, views, max_q, max_kv):
        """Reduce a native ``decoder_attention_mask`` to ``[B, max_q]`` bool."""
        batch = len(views)
        device = self.model.model.decoder.embed_tokens.weight.device
        if isinstance(incoming, dict):
            raise PackedBatchError(
                "native decoder_attention_mask is already a per-layer mask "
                "dict; the adapter cannot add padding exclusion to it"
            )
        mask = torch.as_tensor(incoming, device=device).bool()
        out = torch.zeros((batch, max_q), dtype=torch.bool, device=device)
        if mask.ndim == 2 and mask.shape[0] == batch and mask.shape[1] == max_q:
            out = mask.clone()
        elif tuple(mask.shape) in (
            (sum(v.q_len for v in views),),
            (1, sum(v.q_len for v in views)),
        ):
            flat = mask.reshape(-1)
            for view in views:
                out[view.index, :view.q_len] = flat[
                    view.q_start:view.q_start + view.q_len
                ]
        elif mask.ndim == 2 and mask.shape[0] == batch and mask.shape[1] >= max_kv + max_q:
            canvas = mask[:, max_kv:max_kv + max_q]
            out = canvas.clone()
        elif mask.numel() == max_q:
            out[:] = mask.reshape(1, max_q)
        else:
            raise PackedBatchError(
                "unsupported native decoder_attention_mask shape "
                f"{tuple(mask.shape)} for batch={batch} max_q={max_q} "
                f"max_kv={max_kv}"
            )
        for view in views:
            if view.q_len < max_q:
                out[view.index, view.q_len:] = False
        return out

    def _decoder_masks(self, kv_valid, canvas_valid, views, incoming):
        """Per-layer masks, matching HF DynamicCache's retained encoder KV.

        Sliding layers retain the last window-1 encoder tokens, while full
        layers retain all history. The decoder canvas itself is bidirectional;
        this is not an AR query-relative sliding mask.
        """
        batch, max_q = canvas_valid.shape
        max_kv = kv_valid.shape[1]
        if incoming is not None:
            canvas_valid = canvas_valid & self._incoming_canvas_mask(
                incoming, views, max_q, max_kv
            )
        canvas = canvas_valid[:, None, None, :].expand(batch, 1, max_q, max_q)
        full_kv = kv_valid[:, None, None, :].expand(batch, 1, max_q, max_kv)
        full = torch.cat((full_kv, canvas), dim=-1)
        sliding_kv = kv_valid.clone()
        window = self.config.text_config.sliding_window
        if window is not None:
            keep = max(0, window - 1)
            for view in views:
                # Left-padded rows: both short and long histories end at max_kv.
                sliding_kv[view.index, :max(0, max_kv - keep)] = False
        sliding = torch.cat((
            sliding_kv[:, None, None, :].expand(batch, 1, max_q, max_kv), canvas,
        ), dim=-1)
        return {
            layer_type: sliding if layer_type == "sliding_attention" else full
            for layer_type in set(self.config.text_config.layer_types)
        }

    def _conditioning_gate(self, mask, views, *, padded=False):
        """Normalize scalar/request/token gates without reducing token flags."""
        if mask is None:
            return None
        device = self.model.model.decoder.embed_tokens.weight.device
        value = torch.as_tensor(mask, device=device, dtype=torch.bool)
        total_q = sum(v.q_len for v in views)
        max_q = max(v.q_len for v in views)
        shape = (len(views), max_q) if padded else (1, total_q)
        gate = torch.zeros(shape, dtype=torch.bool, device=device)
        for view in views:
            if value.numel() == 1:
                row = value.reshape(1).expand(view.q_len)
            elif tuple(value.shape) in ((total_q,), (1, total_q)):
                row = value.reshape(-1)[view.q_start:view.q_start + view.q_len]
            elif tuple(value.shape) in ((len(views),), (1, len(views))):
                row = value.reshape(-1)[view.index].expand(view.q_len)
            elif tuple(value.shape) == (len(views), max_q):
                row = value[view.index, :view.q_len]
            else:
                raise PackedBatchError(
                    f"unsupported self_conditioning_mask shape {tuple(value.shape)}"
                )
            if padded:
                gate[view.index, :view.q_len] = row
            else:
                gate[0, view.q_start:view.q_start + view.q_len] = row
        return gate

    def _conditioned_decoder_call(self, *, token_gate=None, **kwargs):
        """Bridge token gates to HF's batch-only conditioning API.

        Gate the *soft embeddings*, after softmax/projection and before the
        self-conditioning MLP. Zero logits would yield a uniform distribution,
        not a zero conditioning signal. The hook is local to this synchronous
        worker call and is always removed, including on decoder errors.
        """
        if token_gate is None:
            return self.model.model(**kwargs)
        # Do not apply HF's batch mask on top of the explicit token gate.
        kwargs["self_conditioning_mask"] = None
        from threading import get_ident

        calling_thread = get_ident()

        def apply_gate(module, args):
            if get_ident() != calling_thread:
                return None
            inputs, signal = args
            if signal.shape[:2] != token_gate.shape:
                raise PackedBatchError(
                    "self-conditioning signal and per-token gate shapes differ"
                )
            return inputs, signal * token_gate[..., None].to(signal.dtype)

        handle = self.model.model.decoder.self_conditioning.register_forward_pre_hook(
            apply_gate
        )
        try:
            return self.model.model(**kwargs)
        finally:
            handle.remove()

    def _decoder_reference(self, views, past_key_values, inputs_embeds,
                           self_conditioning_logits, self_conditioning_mask,
                           decoder_attention_mask, block_size):
        """Per-request comparison path; never the formal batched count."""
        outputs = []
        gate = self._conditioning_gate(self_conditioning_mask, views)
        canvas = None
        if decoder_attention_mask is not None:
            canvas = self._packed_canvas_mask(
                decoder_attention_mask, sum(v.q_len for v in views),
                sum(v.history_len for v in views) if past_key_values is not None else 0,
                self.model.model.decoder.embed_tokens.weight.device,
            )
        for view in views:
            ids = view.input_ids[None, :]
            pos = view.position_ids[None, :]
            embeds = view.slice_flat(inputs_embeds)
            if embeds is not None and embeds.ndim == 2:
                embeds = embeds[None, :, :]
            sc = view.slice_flat(self_conditioning_logits)
            if sc is not None and sc.ndim == 2:
                sc = sc[None, :, :]
            raw_cache = self._view_cache(
                past_key_values, view, block_size=block_size
            )
            # Use HF's actual per-layer cache policy, independently of the
            # packed masks. Full layers retain history, sliding layers retain
            # window-1. A config-less DynamicCache retains too much history.
            cache = DynamicCache(config=self.config.text_config)
            for index, layer in enumerate(raw_cache.layers):
                cache.update(layer.keys, layer.values, index)
            masks = None
            if canvas is not None:
                masks = {}
                for index, layer_type in enumerate(self.config.text_config.layer_types):
                    prefix = torch.ones(
                        (1, cache.layers[index].keys.shape[-2]),
                        dtype=torch.bool, device=ids.device,
                    )
                    valid = torch.cat((prefix, view.slice_flat(canvas)), dim=-1)
                    masks[layer_type] = valid[:, None, None, :].expand(
                        1, 1, view.q_len, valid.shape[-1],
                    )
            out = self._conditioned_decoder_call(
                token_gate=view.slice_flat(gate),
                decoder_input_ids=ids,
                decoder_position_ids=pos,
                inputs_embeds=embeds,
                self_conditioning_logits=sc,
                decoder_attention_mask=masks,
                past_key_values=cache,
            )
            outputs.append(out.last_hidden_state)
        return torch.cat(outputs, dim=1)

    # ------------------------------------------------------------------
    # packed varlen (preferred)
    # ------------------------------------------------------------------
    def _packed_canvas_mask(self, incoming, total_q, total_kv, device):
        """Reduce a native ``decoder_attention_mask`` to ``(1, total_q)`` bool."""
        if incoming is None:
            return torch.ones((1, total_q), dtype=torch.bool, device=device)
        if isinstance(incoming, dict):
            raise PackedBatchError(
                "native decoder_attention_mask is already a per-layer mask dict; "
                "the adapter cannot add cross-request exclusion to it"
            )
        mask = torch.as_tensor(incoming, device=device).bool()
        if mask.ndim == 2 and mask.shape[-1] == total_kv + total_q:
            canvas = mask[:, total_kv:]
        elif mask.ndim == 2 and mask.shape[-1] == total_q:
            canvas = mask
        elif mask.numel() == total_q:
            canvas = mask.reshape(1, total_q)
        else:
            raise PackedBatchError(
                "unsupported native decoder_attention_mask shape "
                f"{tuple(mask.shape)} for packed total_q={total_q} "
                f"total_kv={total_kv}"
            )
        if canvas.shape[0] != 1:
            raise PackedBatchError(
                "packed varlen expects a single packed row for the canvas mask"
            )
        return canvas

    def _packed_cache(self, past_key_values, views, block_size):
        """Concatenate every request's KV along seq: one row, no padding."""
        weight = self.model.model.decoder.embed_tokens.weight
        device = weight.device
        histories = [view.history_len for view in views]
        total_kv = sum(histories)

        if past_key_values is None:
            cache = self._empty_cache(1)
            return cache, torch.zeros((1, 0), dtype=torch.bool, device=device)

        if isinstance(past_key_values, DynamicCache):
            if len(views) != 1:
                raise PackedBatchError(
                    "a shared DynamicCache cannot back a multi-request packed call"
                )
            length = past_key_values.get_seq_length()
            if length != histories[0]:
                raise PackedBatchError(
                    f"shared DynamicCache length {length} != history "
                    f"{histories[0]}"
                )
            return past_key_values, torch.ones(
                (1, length), dtype=torch.bool, device=device
            )

        if not isinstance(past_key_values, (list, tuple)):
            raise PackedBatchError("unsupported native past_key_values layout")
        if block_size is None:
            raise PackedBatchError(
                "native packed KV needs block_size for block-table gather"
            )

        cache = DynamicCache()
        for layer_idx, item in enumerate(past_key_values):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise PackedBatchError("native KV is not a per-layer K/V list")
            item = [t for t in item if isinstance(t, torch.Tensor)]
            if len(item) < 2:
                raise PackedBatchError("native KV layer has no K/V tensors")
            keys, values = [], []
            for view in views:
                if view.block_table is None:
                    raise PackedBatchError(
                        "native packed KV needs block_offsets per request"
                    )
                keys.append(
                    self._paged_kv_to_hf(
                        item[0], view.block_table,
                        history_len=view.history_len, block_size=block_size,
                    )
                )
                values.append(
                    self._paged_kv_to_hf(
                        item[1], view.block_table,
                        history_len=view.history_len, block_size=block_size,
                    )
                )
            cache.update(
                torch.cat(keys, dim=1)[None],
                torch.cat(values, dim=1)[None],
                layer_idx,
            )
        return cache, torch.ones((1, total_kv), dtype=torch.bool, device=device)

    def _decoder_packed(self, views, past_key_values, inputs_embeds,
                        self_conditioning_logits, self_conditioning_mask,
                        decoder_attention_mask, block_size):
        """One decoder call, one row, all requests concatenated (no padding).

        The canvas is ``sum(Q)`` tokens and the KV is ``sum(history)`` tokens in
        the same request order, so nothing is padded and the GPU computes
        exactly ``sum(Q)`` physical rows.  Cross-request isolation comes from a
        block-diagonal mask: query i may attend only to its own request's KV
        and canvas slices.  That mask is ``sum(Q) x (sum(history) + sum(Q))``,
        which is why ``_forward_impl`` checks a size budget before choosing
        this path.
        """
        weight = self.model.model.decoder.embed_tokens.weight
        device = weight.device
        q_lens = [view.q_len for view in views]
        histories = [view.history_len for view in views]
        total_q = sum(q_lens)

        ids = torch.empty((1, total_q), dtype=torch.long, device=device)
        pos = torch.empty((1, total_q), dtype=torch.long, device=device)
        q_owner = torch.empty(total_q, dtype=torch.long, device=device)
        cursor = 0
        for view in views:
            end = cursor + view.q_len
            ids[0, cursor:end] = view.input_ids
            pos[0, cursor:end] = view.position_ids
            q_owner[cursor:end] = view.index
            cursor = end

        embeds = None
        if inputs_embeds is not None:
            embeds = torch.zeros(
                (1, total_q, inputs_embeds.shape[-1]),
                dtype=inputs_embeds.dtype, device=inputs_embeds.device,
            )
            cursor = 0
            for view in views:
                end = cursor + view.q_len
                embeds[0, cursor:end] = view.slice_flat(inputs_embeds)
                cursor = end

        sc = None
        if self_conditioning_logits is not None:
            sc = torch.zeros(
                (1, total_q, self_conditioning_logits.shape[-1]),
                dtype=self_conditioning_logits.dtype,
                device=self_conditioning_logits.device,
            )
            cursor = 0
            for view in views:
                end = cursor + view.q_len
                sc[0, cursor:end] = view.slice_flat(self_conditioning_logits)
                cursor = end

        sc_gate = self._conditioning_gate(self_conditioning_mask, views)

        cache, kv_valid = self._packed_cache(
            past_key_values, views, block_size
        )
        # The cache decides the real KV length: with no encoder KV the declared
        # prefix lengths are positions only, not rows.
        total_kv = int(kv_valid.shape[1])
        kv_lens = (
            histories if past_key_values is not None else [0] * len(views)
        )
        if sum(kv_lens) != total_kv:
            raise PackedBatchError(
                f"packed KV length {total_kv} != per-request histories "
                f"{kv_lens}"
            )

        kv_owner = torch.empty(total_kv, dtype=torch.long, device=device)
        cursor = 0
        for view, kv_len in zip(views, kv_lens):
            end = cursor + kv_len
            kv_owner[cursor:end] = view.index
            cursor = end

        canvas_valid = self._packed_canvas_mask(
            decoder_attention_mask, total_q, total_kv, device
        )

        same_request = q_owner[:, None] == torch.cat(
            (kv_owner, q_owner), dim=0
        )[None, :]
        same_request = same_request & torch.cat(
            (kv_valid[0], canvas_valid[0]), dim=0
        )[None, :]
        mask = same_request[None, None]
        sliding_kv = kv_valid[0].clone()
        window = self.config.text_config.sliding_window
        if window is not None:
            cursor = 0
            for kv_len in kv_lens:
                sliding_kv[cursor:cursor + max(0, kv_len - max(0, window - 1))] = False
                cursor += kv_len
        sliding_mask = mask & torch.cat(
            (sliding_kv, canvas_valid[0]), dim=0
        )[None, None, None, :]
        layer_masks = {
            layer_type: sliding_mask if layer_type == "sliding_attention" else mask
            for layer_type in set(self.config.text_config.layer_types)
        }

        out = self._conditioned_decoder_call(
            token_gate=sc_gate,
            decoder_input_ids=ids,
            decoder_position_ids=pos,
            inputs_embeds=embeds,
            self_conditioning_logits=sc,
            decoder_attention_mask=layer_masks,
            past_key_values=cache,
        )
        self.last_packed_stats = {
            "mode": "packed_varlen",
            "packed_varlen": True,
            "attention_mask_mode": "block_diagonal_per_layer_4d",
            "batch": len(views),
            "max_q": max(q_lens),
            "max_kv": total_kv,
            "useful_rows": total_q,
            "physical_compute_rows": total_q,
            "padded_rows": 0,
            "padding_present": False,
            "kv_padding_present": False,
            "mask_elements": sum(
                tensor.numel()
                for tensor in {id(value): value for value in layer_masks.values()}.values()
            ),
            "mask_matrices": len({id(value) for value in layer_masks.values()}),
            "q_lens": q_lens,
            "histories": histories,
            "kv_rows": total_kv,
        }
        return out.last_hidden_state

    def _decoder_batched(self, views, past_key_values, inputs_embeds,
                         self_conditioning_logits, self_conditioning_mask,
                         decoder_attention_mask, block_size):
        """Exactly one HF decoder call over one padded-ragged batch.

        Padded ragged (not packed varlen): HF exposes a per-batch mask, not a
        4-D per-query varlen mask.  Padding is excluded from every request's
        attention set and the real cost is ``batch * max_q`` rows, which is
        what ``last_packed_stats`` reports -- padding is never presented as
        native no-padding physical rows.
        """
        weight = self.model.model.decoder.embed_tokens.weight
        device = weight.device
        batch = len(views)
        q_lens = [view.q_len for view in views]
        max_q = max(q_lens)

        ids = torch.zeros((batch, max_q), dtype=torch.long, device=device)
        pos = torch.zeros((batch, max_q), dtype=torch.long, device=device)
        q_valid = torch.zeros((batch, max_q), dtype=torch.bool, device=device)
        for view in views:
            ids[view.index, :view.q_len] = view.input_ids
            pos[view.index, :view.q_len] = view.position_ids
            q_valid[view.index, :view.q_len] = True

        embeds = None
        if inputs_embeds is not None:
            embeds = torch.zeros(
                (batch, max_q, inputs_embeds.shape[-1]),
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )
            for view in views:
                embeds[view.index, :view.q_len] = view.slice_flat(
                    inputs_embeds
                )

        sc = None
        if self_conditioning_logits is not None:
            sc = torch.zeros(
                (batch, max_q, self_conditioning_logits.shape[-1]),
                dtype=self_conditioning_logits.dtype,
                device=self_conditioning_logits.device,
            )
            for view in views:
                sc[view.index, :view.q_len] = view.slice_flat(
                    self_conditioning_logits
                )

        sc_gate = self._conditioning_gate(
            self_conditioning_mask, views, padded=True,
        )

        cache, kv_valid = self._batched_cache(
            past_key_values, views, block_size
        )
        masks = self._decoder_masks(
            kv_valid, q_valid, views, decoder_attention_mask,
        )
        out = self._conditioned_decoder_call(
            token_gate=sc_gate,
            decoder_input_ids=ids,
            decoder_position_ids=pos,
            inputs_embeds=embeds,
            self_conditioning_logits=sc,
            decoder_attention_mask=masks,
            past_key_values=cache,
        )
        physical = torch.cat(
            [out.last_hidden_state[view.index, :view.q_len] for view in views],
            dim=0,
        )
        useful = sum(q_lens)
        self.last_packed_stats = {
            "mode": "padded_ragged",
            "packed_varlen": False,
            "attention_mask_mode": (
                "explicit_4d_per_row" if masks is not None else "none"
            ),
            "batch": batch,
            "max_q": max_q,
            "max_kv": int(kv_valid.shape[1]),
            "useful_rows": useful,
            "physical_compute_rows": batch * max_q,
            "padded_rows": batch * max_q - useful,
            "padding_present": batch * max_q > useful,
            "kv_padding_present": not bool(kv_valid.all()),
            "q_lens": q_lens,
            "histories": [view.history_len for view in views],
        }
        return physical.unsqueeze(0)

    def _forward_impl(self, input_ids, position_ids, past_key_values,
                      attn_metadata=None, inputs_embeds=None,
                      self_conditioning_logits=None,
                      self_conditioning_mask=None,
                      decoder_attention_mask=None,
                      *, q_seqlens=None, q_start_loc=None, block_offsets=None,
                      history_lengths=None, block_size=None, reference=False):
        if attn_metadata is not None:
            if q_seqlens is None:
                q_seqlens = getattr(attn_metadata, "q_seqlens", None)
            if q_start_loc is None:
                q_start_loc = getattr(attn_metadata, "q_start_loc", None)
            if block_offsets is None:
                block_offsets = getattr(attn_metadata, "block_offsets", None)
            if history_lengths is None:
                history_lengths = getattr(
                    attn_metadata, "history_lengths", None
                )
            if block_size is None:
                block_size = getattr(attn_metadata, "block_size", None)
        views = self._make_views(
            input_ids, position_ids, q_seqlens, q_start_loc,
            block_offsets, history_lengths,
        )
        if reference:
            decoder = self._decoder_reference
        else:
            layout = select_decoder_layout(
                sum(view.q_len for view in views),
                sum(view.history_len for view in views),
                self.mask_element_budget,
            )
            decoder = (
                self._decoder_packed
                if layout == "packed_varlen"
                else self._decoder_batched
            )
        return decoder(
            views, past_key_values, inputs_embeds,
            self_conditioning_logits, self_conditioning_mask,
            decoder_attention_mask, block_size,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: List[List[torch.Tensor]] = None,
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor = None,
        self_conditioning_logits: torch.Tensor = None,
        self_conditioning_mask: torch.Tensor = None,
        decoder_attention_mask: Any = None,
        q_seqlens: Any = None,
        q_start_loc: Any = None,
        block_offsets: Any = None,
        history_lengths: Any = None,
        **kwargs,
    ):
        """Formal path: exactly one batched decoder call per IBS step."""
        return self._forward_impl(
            input_ids, position_ids, past_key_values, attn_metadata,
            inputs_embeds, self_conditioning_logits, self_conditioning_mask,
            decoder_attention_mask,
            q_seqlens=q_seqlens, q_start_loc=q_start_loc,
            block_offsets=block_offsets, history_lengths=history_lengths,
            block_size=kwargs.pop("block_size", None), reference=False,
        )

    def forward_reference(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: List[List[torch.Tensor]] = None,
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor = None,
        self_conditioning_logits: torch.Tensor = None,
        self_conditioning_mask: torch.Tensor = None,
        decoder_attention_mask: Any = None,
        q_seqlens: Any = None,
        q_start_loc: Any = None,
        block_offsets: Any = None,
        history_lengths: Any = None,
        **kwargs,
    ):
        """Per-request comparison path; never the formal batched count."""
        return self._forward_impl(
            input_ids, position_ids, past_key_values, attn_metadata,
            inputs_embeds, self_conditioning_logits, self_conditioning_mask,
            decoder_attention_mask,
            q_seqlens=q_seqlens, q_start_loc=q_start_loc,
            block_offsets=block_offsets, history_lengths=history_lengths,
            block_size=kwargs.pop("block_size", None), reference=True,
        )
    def get_logits(self, hidden_states: torch.Tensor):
        logits = self.lm_head(hidden_states)
        softcap = getattr(self.config.text_config, "final_logit_softcapping", None)
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return logits

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def update_weights(self):
        """LMDeploy calls this only after all shard callbacks have finished."""
        if self._weight_load_error is not None:
            raise RuntimeError(f"weight loading previously failed: {self._weight_load_error}")
        missing = [
            names[0] for key, names in self._weight_groups.items()
            if key not in self._weight_loaded_groups
        ]
        if missing:
            raise RuntimeError(
                f"incomplete DiffusionGemma checkpoint: {len(missing)} untied "
                f"parameter/buffer groups missing, e.g. {missing[:8]}"
            )
        self.model.tie_weights()
        self.lm_head = self.model.lm_head
        # Cover nonpersistent buffers too, without destroying their values.
        self.model.to(device=self._weight_device)
        if any(v.is_meta for v in self.model.parameters()) or any(
            v.is_meta for v in self.model.buffers()
        ):
            raise RuntimeError("DiffusionGemma has unmaterialized tensors after loading")
        self._weight_load_complete = True

    def _init_weight_loading(self):
        """Record actual HF object aliases; regex tied-key guesses are unsafe."""
        self._weight_slots = {}
        self._weight_groups = {}
        for name, tensor in self.model.state_dict(keep_vars=True).items():
            parent_name, _, attr = name.rpartition(".")
            parent = self.model.get_submodule(parent_name)
            is_param = attr in parent._parameters
            key = id(tensor)
            self._weight_slots[name] = (parent, attr, is_param, key)
            self._weight_groups.setdefault(key, []).append(name)
        self._weight_seen = set()
        self._weight_loaded_groups = set()
        self._weight_load_calls = 0
        self._weight_load_complete = False
        self._weight_load_error = None

    def weight_loading_report(self):
        """Small metadata-only receipt, safe even with a meta-sized checkpoint."""
        return {
            "calls": self._weight_load_calls,
            "loaded_names": len(self._weight_seen),
            "state_names": len(self._weight_slots),
            "unique_groups": len(self._weight_groups),
            "loaded_groups": len(self._weight_loaded_groups),
            "complete": self._weight_load_complete,
            "error": self._weight_load_error,
        }

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Stream one shard; validate cumulative coverage in update_weights.

        No tensor dictionary is retained, no full state_dict copy per shard,
        and omitted tied aliases count as covered only by object identity.
        Unexpected keys, duplicate names, shape mismatches and conflicting
        redundant aliases fail immediately and poison this loading session.
        """
        if self._weight_load_complete or self._weight_load_error is not None:
            raise RuntimeError("weight loading session is already finalized or failed")
        self._weight_load_calls += 1
        try:
            for name, tensor in weights:
                if name not in self._weight_slots:
                    raise ValueError(f"unexpected checkpoint key: {name}")
                if name in self._weight_seen:
                    raise ValueError(f"duplicate checkpoint key: {name}")
                parent, attr, is_param, key = self._weight_slots[name]
                target = getattr(parent, attr)
                if tuple(tensor.shape) != tuple(target.shape):
                    raise ValueError(
                        f"shape mismatch for {name}: {tuple(tensor.shape)} "
                        f"!= {tuple(target.shape)}"
                    )
                if tensor.is_meta:
                    raise ValueError(f"checkpoint tensor is meta: {name}")
                loaded = tensor.to(
                    device=self._weight_device, dtype=target.dtype, copy=True,
                )
                if key in self._weight_loaded_groups:
                    if not torch.equal(target, loaded):
                        raise ValueError(f"conflicting tied checkpoint alias: {name}")
                else:
                    if is_param:
                        loaded = nn.Parameter(loaded, requires_grad=target.requires_grad)
                    for alias in self._weight_groups[key]:
                        owner, field, parameter, _ = self._weight_slots[alias]
                        if parameter:
                            owner._parameters[field] = loaded
                        else:
                            owner._buffers[field] = loaded
                    self._weight_loaded_groups.add(key)
                self._weight_seen.add(name)
        except Exception as exc:
            self._weight_load_error = f"{type(exc).__name__}: {exc}"
            raise

    def prepare_inputs_for_generation(
        self,
        past_key_values: List[List[torch.Tensor]],
        inputs_embeds: Optional[torch.Tensor] = None,
        context: StepContext = None,
    ):
        return dict(
            input_ids=context.input_ids,
            position_ids=context.position_ids,
            past_key_values=past_key_values,
            attn_metadata=context.attn_metadata,
            inputs_embeds=inputs_embeds,
            self_conditioning_logits=getattr(context, "self_conditioning_logits", None),
            self_conditioning_mask=getattr(context, "self_conditioning_mask", None),
            decoder_attention_mask=getattr(context, "decoder_attention_mask", None),
            q_seqlens=context.q_seqlens,
            q_start_loc=context.q_start_loc,
            block_offsets=context.block_offsets,
            history_lengths=context.history_lengths,
            block_size=context.cache_config.block_size,
        )
