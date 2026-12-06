"""Packed multi-request resident self-KV for Optimus Gemma.

This adapter wraps one packed HF decoder call.  Q rows are concatenated in
native request order.  Encoder KV is also concatenated in native request
order.  For every decoder layer, selected current Q K/V are written to that
request's own :class:`WaveKV` bank, prior resident rows are read back, and the
per-request segments are concatenated for one attention call.  Cross-request
visibility is represented by an explicit block-diagonal boolean mask; padding
is neither inserted nor counted.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import dataclass
from typing import Any, Sequence

import torch

try:
    from .gemma_wave_kv import WaveKV
except ImportError:
    try:
        from gemma_wave_kv import WaveKV
    except ImportError:
        from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV


_ALIAS = "bdlm_gemma_packed_wave_kv_sdpa"


class PackedWaveKVError(ValueError):
    """The packed native request layout violated resident self-KV."""


@dataclass(frozen=True)
class PackedRequestSpan:
    identity: tuple[int, int]
    bank: WaveKV
    q_start: int
    q_end: int
    encoder_start: int
    encoder_end: int

    @property
    def q_len(self) -> int:
        return self.q_end - self.q_start

    @property
    def encoder_len(self) -> int:
        return self.encoder_end - self.encoder_start


class PackedWaveKV:
    """Owns one WaveKV per native rid and packs their sparse decoder waves."""

    def __init__(self, spans: Sequence[PackedRequestSpan]):
        spans = tuple(spans)
        if not spans:
            raise PackedWaveKVError("packed request spans are empty")
        cursor_q = 0
        cursor_kv = 0
        normalized = []
        identities = set()
        for span in spans:
            if span.q_start != cursor_q or span.encoder_start != cursor_kv:
                raise PackedWaveKVError(
                    "packed request spans are not contiguous in native order"
                )
            if span.q_len <= 0 or span.encoder_len < 0:
                raise PackedWaveKVError(
                    f"invalid request span {span.identity!r}: "
                    f"q={span.q_len}, encoder={span.encoder_len}"
                )
            if span.identity in identities:
                raise PackedWaveKVError(
                    f"duplicate native request identity {span.identity!r}"
                )
            if not isinstance(span.bank, WaveKV):
                raise PackedWaveKVError("each request needs its own WaveKV bank")
            identities.add(span.identity)
            cursor_q = span.q_end
            cursor_kv = span.encoder_end
            normalized.append(span)
        self.spans = tuple(normalized)
        self.total_q = cursor_q
        self.total_encoder_kv = cursor_kv
        self.visited: set[int] = set()
        self.bypass = False

    def begin(self, *, device: Any = None) -> None:
        if device is None:
            raise PackedWaveKVError("device is required")
        for span in self.spans:
            if span.bank.positions is None or span.bank.live is None:
                raise PackedWaveKVError(
                    f"{span.identity!r}: selected positions were not declared"
                )
        # The actual per-request begin is performed by the model bridge with
        # native positions.  Here we only validate that all banks are armed.
        torch.device(device)

    def extend(self, layer: int, q, k, v, mask=None):
        """Write per-rid selected K/V and pack prefix+resident K/V once."""
        if self.bypass:
            raise PackedWaveKVError("packed resident self-KV cannot bypass")
        if q.ndim != 4 or q.shape[0] != 1:
            raise PackedWaveKVError(
                f"packed Q must be [1,heads,total_q,dim], got {tuple(q.shape)}"
            )
        if k.shape != v.shape:
            raise PackedWaveKVError("packed K/V shapes differ")
        if q.shape[-2] != self.total_q:
            raise PackedWaveKVError(
                f"packed Q has {q.shape[-2]} rows, expected {self.total_q}"
            )
        expected_kv = self.total_encoder_kv + self.total_q
        if k.shape[-2] != expected_kv:
            raise PackedWaveKVError(
                f"packed K has {k.shape[-2]} rows, expected "
                f"{self.total_encoder_kv} encoder + {self.total_q} Q"
            )
        if mask is not None and tuple(mask.shape) != (
            1, 1, self.total_q, expected_kv,
        ):
            raise PackedWaveKVError(
                f"packed native mask shape {tuple(mask.shape)} does not match "
                f"({self.total_q}, {expected_kv})"
            )

        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        request_masks: list[torch.Tensor] = []
        for span in self.spans:
            q_slice = q[..., span.q_start:span.q_end, :]
            current_q_start = self.total_encoder_kv + span.q_start
            current_q_end = current_q_start + span.q_len
            encoder_key = k[..., span.encoder_start:span.encoder_end, :]
            encoder_value = v[..., span.encoder_start:span.encoder_end, :]
            current_key = k[..., current_q_start:current_q_end, :]
            current_value = v[..., current_q_start:current_q_end, :]
            k_slice = torch.cat((encoder_key, current_key), dim=-2)
            v_slice = torch.cat((encoder_value, current_value), dim=-2)
            if mask is None:
                native_mask = None
            else:
                native_mask = torch.cat(
                    (
                        mask[
                            ...,
                            span.q_start:span.q_end,
                            span.encoder_start:span.encoder_end,
                        ],
                        mask[
                            ...,
                            span.q_start:span.q_end,
                            current_q_start:current_q_end,
                        ],
                    ),
                    dim=-1,
                )
            key, value, request_mask = span.bank.extend(
                layer,
                q_slice,
                k_slice,
                v_slice,
                native_mask,
            )
            # Known prompt positions may also be native Q rows in the initial
            # IBS block. Their encoder KV is authoritative; do not count the
            # decoder copy a second time in the softmax.
            overlap = sum(p < span.encoder_len for p in span.bank.live)
            if overlap:
                request_mask[..., span.encoder_len:span.encoder_len + overlap] = False
            keys.append(key)
            values.append(value)
            request_masks.append(request_mask)

        packed_key = torch.cat(keys, dim=-2)
        packed_value = torch.cat(values, dim=-2)
        total_kv = int(packed_key.shape[-2])
        packed_mask = torch.zeros(
            (1, 1, self.total_q, total_kv),
            dtype=torch.bool,
            device=packed_key.device,
        )
        q_cursor = 0
        kv_cursor = 0
        for span, request_mask in zip(self.spans, request_masks, strict=True):
            request_q = request_mask.shape[-2]
            request_kv = request_mask.shape[-1]
            if request_q != span.q_len:
                raise PackedWaveKVError("request mask Q length changed")
            packed_mask[
                ...,
                q_cursor:q_cursor + request_q,
                kv_cursor:kv_cursor + request_kv,
            ] = request_mask[0, 0]
            q_cursor += request_q
            kv_cursor += request_kv
        self.visited.add(layer)
        return packed_key, packed_value, packed_mask


@contextmanager
def packed_wave_attention(model, bank: PackedWaveKV):
    """Patch decoder SDPA for one synchronous packed resident forward."""
    if not isinstance(bank, PackedWaveKV):
        raise TypeError("bank must be PackedWaveKV")
    from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
        ALL_ATTENTION_FUNCTIONS,
    )

    if _ALIAS in ALL_ATTENTION_FUNCTIONS:
        raise RuntimeError("packed wave attention is already active")
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def packed(module, q, k, v, mask, **kwargs):
        key, value, new_mask = bank.extend(module.layer_idx, q, k, v, mask)
        return original(module, q, key, value, new_mask, **kwargs)

    with ExitStack() as stack:
        ALL_ATTENTION_FUNCTIONS[_ALIAS] = packed

        def remove_alias():
            if ALL_ATTENTION_FUNCTIONS.get(_ALIAS) is packed:
                del ALL_ATTENTION_FUNCTIONS[_ALIAS]

        stack.callback(remove_alias)
        try:
            layers = model.model.decoder.layers
        except AttributeError as exc:
            raise ValueError("model.model.decoder.layers is required") from exc
        for layer in layers:
            attention = layer.self_attn
            config = getattr(attention, "config", None)
            if config is None:
                raise ValueError("decoder attention module has no config")
            if getattr(config, "_attn_implementation", None) != "sdpa":
                raise ValueError("expected pinned SDPA decoder attention")
            stack.callback(setattr, attention, "config", config)
            attention.config = copy(config)
            attention.config._attn_implementation = _ALIAS
        bank.visited.clear()
        yield bank


