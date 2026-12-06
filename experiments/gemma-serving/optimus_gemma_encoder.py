"""True per-rid DiffusionGemma encoder KV bridge for native Optimus.

This module owns only the model-side encoder lifecycle:

* prompt prefill through the actual Transformers DiffusionGemma encoder;
* incremental encoder refresh after one completed 256-token block;
* subsequent decoder reads of per-rid encoder KV;
* variable-length reads and an explicit left-padded batch view.

It accepts request identities from
``experiments.gemma-serving.optimus_request_identity.read_identities``.  Token
IDs, positions, masks and outputs come from the native engine/model call.  This
module never selects IBS rows, unmasks tokens, decides EOS, or changes a
scheduler/threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import torch
from transformers.cache_utils import DynamicCache

try:
    from .optimus_request_identity import read_identities
except ImportError:  # direct pytest/import from experiments/gemma-serving
    from optimus_request_identity import read_identities


Identity = tuple[int, int]
BLOCK_LENGTH = 256


class OptimusGemmaEncoderError(ValueError):
    """The native engine inputs/model output violate the encoder bridge."""


def _identity(value: Identity | Sequence[Any] | Mapping[str, Any] | Any) -> Identity:
    if isinstance(value, Mapping):
        value = (value["session_id"], value["seq_id"])
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and all(type(item) is int for item in value)
    ):
        return value
    try:
        pair, = read_identities([value])
    except ValueError as exc:
        raise OptimusGemmaEncoderError(str(exc)) from exc
    return pair


def _one_tensor(value: Any, *, source: str, dtype: torch.dtype = torch.long) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        row = value.detach().to(dtype=dtype)
    else:
        row = torch.tensor(value, dtype=dtype)
    if row.ndim != 2 or row.shape[0] != 1:
        raise OptimusGemmaEncoderError(
            f"{source}: native input must be [1,length], got {tuple(row.shape)}"
        )
    return row


def _ints(row: torch.Tensor, *, source: str) -> tuple[int, ...]:
    values = tuple(int(value) for value in row.tolist())
    if not values or any(value < 0 for value in values):
        raise OptimusGemmaEncoderError(f"{source}: invalid native values {values!r}")
    if len(set(values)) != len(values):
        raise OptimusGemmaEncoderError(f"{source}: native values are not unique")
    return values


def native_prompt_prefix(
    token_ids: Any,
    engine_positions: Any,
    attention_mask: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce a native padded prefill row to its real prompt prefix.

    ``sequence.get_prefill_token_ids()`` can return real prompt IDs followed by
    masked generation placeholders through the next 256 boundary.  The model
    encoder must see only the real prefix, while the caller still supplies the
    engine-created token IDs, positions, and mask (never reconstructed data).
    """
    ids = _one_tensor(token_ids, source="sequence.get_prefill_token_ids")
    positions = _one_tensor(
        engine_positions,
        source="engine.prompt_positions",
    )
    mask = _one_tensor(
        attention_mask,
        source="engine.prompt_attention_mask",
    )
    lengths = {int(row.shape[1]) for row in (ids, positions, mask)}
    if len(lengths) != 1:
        raise OptimusGemmaEncoderError(
            f"native token/position/mask lengths differ: {sorted(lengths)}"
        )
    mask_values = set(int(value) for value in mask.flatten().tolist())
    if not mask_values <= {0, 1}:
        raise OptimusGemmaEncoderError(
            f"engine.prompt_attention_mask must contain only 0/1, got {mask_values!r}"
        )
    valid = mask[0].bool()
    if not bool(valid.any()):
        raise OptimusGemmaEncoderError("engine.prompt_attention_mask has no prompt")
    if bool((~valid)[0]):
        raise OptimusGemmaEncoderError(
            "engine.prompt_attention_mask must mark the real prompt as a prefix"
        )
    padding = (~valid).nonzero()
    if int(padding.numel()) == 0:
        prompt_length = int(valid.numel())
    else:
        first_padding = int(padding[0])
        if bool(valid[first_padding + 1:].any()):
            raise OptimusGemmaEncoderError(
                "engine.prompt_attention_mask has non-contiguous prompt geometry"
            )
        prompt_length = first_padding
    return (
        ids[:, :prompt_length].contiguous(),
        positions[:, :prompt_length].contiguous(),
        mask[:, :prompt_length].contiguous(),
    )


@dataclass(frozen=True)
class PrefillReceipt:
    identity: Identity
    prompt_length: int
    cache: DynamicCache
    source: str


@dataclass(frozen=True)
class CommitReceipt:
    identity: Identity
    block_index: int
    incremental_length: int
    cache: DynamicCache
    source: str


@dataclass(frozen=True)
class EncoderKVView:
    identity: Identity
    cache: DynamicCache
    sequence_length: int
    prompt_length: int
    committed_blocks: int

    @property
    def per_layer_shapes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(layer.keys.shape) for layer in self.cache.layers
        )


@dataclass(frozen=True)
class PaddedEncoderKVBatch:
    identities: tuple[Identity, ...]
    layer_types: tuple[str, ...]
    keys: tuple[torch.Tensor, ...]      # layer: [batch,heads,layer_max_length,dim]
    values: tuple[torch.Tensor, ...]
    kv_valid: tuple[torch.Tensor, ...]  # layer: [batch,layer_max_length], right-edge True
    sequence_lengths: tuple[int, ...]

    @property
    def max_length(self) -> int:
        """Maximum native ledger length; sliding cache layers may be shorter."""
        return max(self.sequence_lengths)

    @property
    def layer_max_lengths(self) -> tuple[int, ...]:
        return tuple(valid.shape[1] for valid in self.kv_valid)


class OptimusGemmaEncoderKVBridge:
    """Bridge actual Transformers DiffusionGemma encoder KV per native rid.

    ``model`` is the actual ``DiffusionGemmaForBlockDiffusion`` instance.  All
    token/position/mask tensors must originate from the native engine call; no
    method derives them from cache length or block width.
    """

    def __init__(
        self,
        model: Any,
        *,
        block_length: int = BLOCK_LENGTH,
        dtype: torch.dtype = torch.long,
    ):
        self.model = model
        self.block_length = int(block_length)
        self.dtype = dtype
        text_config = model.config.get_text_config(decoder=True)
        self.layer_types = tuple(text_config.layer_types)
        self._caches: dict[Identity, DynamicCache] = {}
        self._prompt_lengths: dict[Identity, int] = {}
        self._commits: dict[Identity, int] = {}
        self._tokens: dict[Identity, torch.Tensor] = {}
        self._positions: dict[Identity, torch.Tensor] = {}
        self._masks: dict[Identity, torch.Tensor] = {}
        if self.block_length <= 0:
            raise OptimusGemmaEncoderError("block_length must be positive")

    @staticmethod
    def _identity(
        identity: Any,
        *,
        model_metas: Sequence[Any] | None = None,
    ) -> Identity:
        if model_metas is not None:
            if identity is not None:
                raise OptimusGemmaEncoderError(
                    "pass either identity or model_metas, not both"
                )
            try:
                return _identity(read_identities(model_metas))
            except ValueError as exc:
                raise OptimusGemmaEncoderError(str(exc)) from exc
        return _identity(identity)

    def _cache(self, identity: Identity) -> DynamicCache:
        cache = self._caches.get(identity)
        if cache is None:
            raise OptimusGemmaEncoderError(
                f"{identity!r}: prompt prefill has not been bridged"
            )
        return cache

    @staticmethod
    def _aligned(*rows: torch.Tensor) -> None:
        lengths = {int(row.shape[1]) for row in rows}
        if len(lengths) != 1:
            raise OptimusGemmaEncoderError(
                f"native token/position/mask lengths differ: {sorted(lengths)}"
            )

    def prefill(
        self,
        *,
        identity: Identity | None = None,
        model_metas: Sequence[Any] | None = None,
        token_ids: Any,
        engine_positions: Any,
        attention_mask: Any,
    ) -> PrefillReceipt:
        """Bridge one native prompt prefill through the actual encoder.

        ``token_ids`` is the native ``sequence.get_prefill_token_ids()`` row,
        which may include masked placeholder suffix geometry.  The engine mask
        selects the contiguous real prompt; placeholder IDs are never encoded.
        """
        ident = self._identity(identity, model_metas=model_metas)
        if ident in self._caches:
            raise OptimusGemmaEncoderError(f"{ident!r}: prompt was already bridged")
        ids, positions, mask = native_prompt_prefix(
            token_ids,
            engine_positions,
            attention_mask,
        )
        ids = ids.to(dtype=self.dtype)
        prompt_length = int(ids.shape[1])
        # Use the actual native generation entrypoint.  A ``None`` generation
        # config bypasses the real cache implementation selected by the model.
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is None:
            raise OptimusGemmaEncoderError(
                "native model is missing generation_config; cannot enter "
                "DiffusionGemma cache preparation"
            )
        cache = self.model._prepare_cache_for_generation(
            generation_config,
            1,
            prompt_length + self.block_length,
        )
        if not isinstance(cache, DynamicCache):
            raise OptimusGemmaEncoderError(
                f"actual encoder cache must be DynamicCache, got {type(cache).__name__}"
            )
        _prepared_ids, mapping = self.model._prepare_encoder_inputs(
            ids,
            mask,
            positions,
            cache,
            True,
            self.block_length,
            1,
        )
        if not torch.equal(_prepared_ids, ids):
            raise OptimusGemmaEncoderError(
                "native encoder preparation did not preserve the prompt"
            )
        output = self.model.model.encoder(
            input_ids=_prepared_ids,
            attention_mask=mapping,
            past_key_values=cache,
            position_ids=positions,
        )
        cache = output.past_key_values
        if cache is None or cache.get_seq_length() != prompt_length:
            raise OptimusGemmaEncoderError(
                "actual encoder did not produce one KV row per prompt position"
            )
        self._caches[ident] = cache
        self._prompt_lengths[ident] = prompt_length
        self._commits[ident] = 0
        self._tokens[ident] = ids
        self._positions[ident] = positions
        self._masks[ident] = mask
        return PrefillReceipt(
            identity=ident,
            prompt_length=prompt_length,
            cache=cache,
            source="native.prompt_prefill.unpadded_prefix",
        )

    def commit_block(
        self,
        *,
        identity: Identity | None = None,
        model_metas: Sequence[Any] | None = None,
        full_token_ids: Any,
        full_engine_positions: Any,
        full_attention_mask: Any,
    ) -> CommitReceipt:
        """Bridge one completed native block's incremental encoder refresh."""
        ident = self._identity(identity, model_metas=model_metas)
        cache = self._cache(ident)
        previous_length = int(cache.get_seq_length())
        old_ids = self._tokens.get(ident)
        old_positions = self._positions.get(ident)
        old_mask = self._masks.get(ident)
        if old_ids is None or old_positions is None or old_mask is None:
            raise OptimusGemmaEncoderError(f"{ident!r}: native prompt ledger is missing")

        ids = _one_tensor(full_token_ids, source="engine.full_token_ids", dtype=self.dtype)
        positions = _one_tensor(
            full_engine_positions,
            source="engine.full_encoder_positions",
            dtype=torch.long,
        )
        mask = _one_tensor(
            full_attention_mask,
            source="engine.full_encoder_attention_mask",
            dtype=torch.long,
        )
        ids = ids.to(old_ids.device)
        positions = positions.to(old_positions.device)
        mask = mask.to(old_mask.device)
        self._aligned(ids, positions, mask)
        if int(cache.get_seq_length()) != int(old_ids.shape[1]):
            raise OptimusGemmaEncoderError("cache and native input ledger disagree")
        if int(old_ids.shape[1]) >= int(ids.shape[1]):
            raise OptimusGemmaEncoderError(
                "commit did not append native positions "
                f"(cache={previous_length}, old={old_ids.shape[1]}, new={ids.shape[1]})"
            )
        appended = int(ids.shape[1]) - int(old_ids.shape[1])
        partial_first = (self._commits[ident] == 0 and appended == -previous_length % self.block_length)
        if appended != self.block_length and not partial_first:
            raise OptimusGemmaEncoderError(
                f"native commit appended {appended} positions, expected {self.block_length}"
            )
        if not torch.equal(ids[:, :old_ids.shape[1]], old_ids):
            raise OptimusGemmaEncoderError("full token ledger changed before commit")
        if not torch.equal(positions[:, :old_positions.shape[1]], old_positions):
            raise OptimusGemmaEncoderError("full position ledger changed before commit")
        if not torch.equal(mask[:, :old_mask.shape[1]], old_mask):
            raise OptimusGemmaEncoderError("full mask ledger changed before commit")
        incremental_positions = positions[:, old_positions.shape[1]:]

        _prepared_ids, mapping = self.model._prepare_encoder_inputs(
            ids,
            mask,
            incremental_positions,
            cache,
            False,
            appended,
            1,
        )
        if not torch.equal(_prepared_ids, ids[:, -appended:]):
            raise OptimusGemmaEncoderError(
                "native encoder preparation did not preserve the commit block"
            )
        output = self.model.model.encoder(
            input_ids=_prepared_ids,
            attention_mask=mapping,
            past_key_values=cache,
            position_ids=incremental_positions,
        )
        cache = output.past_key_values
        expected = previous_length + appended
        if cache is None or int(cache.get_seq_length()) != expected:
            raise OptimusGemmaEncoderError(
                f"encoder KV length after commit is "
                f"{None if cache is None else cache.get_seq_length()}, expected {expected}"
            )
        self._caches[ident] = cache
        self._tokens[ident] = ids
        self._positions[ident] = positions
        self._masks[ident] = mask
        self._commits[ident] = self._commits.get(ident, 0) + 1
        return CommitReceipt(
            identity=ident,
            block_index=self._commits[ident] - 1,
            incremental_length=appended,
            cache=cache,
            source="native.block_commit_encoder",
        )

    def view(
        self,
        identity: Any = None,
        *,
        model_metas: Sequence[Any] | None = None,
    ) -> EncoderKVView:
        ident = self._identity(identity, model_metas=model_metas)
        cache = self._cache(ident)
        return EncoderKVView(
            identity=ident,
            cache=cache,
            sequence_length=int(cache.get_seq_length()),
            prompt_length=self._prompt_lengths[ident],
            committed_blocks=self._commits[ident],
        )

    def views(
        self,
        identities: Iterable[Any] | None = None,
        *,
        model_metas: Sequence[Any] | None = None,
    ) -> tuple[EncoderKVView, ...]:
        if model_metas is not None:
            idents = read_identities(model_metas)
        elif identities is not None:
            idents = tuple(_identity(value) for value in identities)
        else:
            raise OptimusGemmaEncoderError("identities or model_metas are required")
        return tuple(self.view(ident) for ident in idents)

    def padded_batch(
        self,
        identities: Iterable[Any] | None = None,
        *,
        model_metas: Sequence[Any] | None = None,
    ) -> PaddedEncoderKVBatch:
        """Return left-padded per-layer encoder KV for a subsequent decoder.

        This is for a padded/batched decoder call.  Per-rid ``view()`` remains
        unpadded and preserves each request's exact length and sliding/full
        layer shapes.  Padding is explicit and is never counted as useful KV.
        """
        views = self.views(identities, model_metas=model_metas)
        if not views:
            raise OptimusGemmaEncoderError("encoder batch is empty")
        max_length = max(view.sequence_length for view in views)
        batch = len(views)
        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        validity: list[torch.Tensor] = []
        layer_types: list[str] = []
        for layer_index, layer in enumerate(views[0].cache.layers):
            key, value = layer.keys, layer.values
            if key.ndim != 4 or value.ndim != 4 or key.shape[0] != 1 or value.shape[0] != 1:
                raise OptimusGemmaEncoderError(
                    f"layer {layer_index}: expected cache rows shaped [1,heads,length,dim]"
                )
            heads, _, head_dim = key.shape[1], key.shape[2], key.shape[3]
            layer_max_length = max(
                view.cache.layers[layer_index].keys.shape[2] for view in views
            )
            padded_key = key.new_zeros((batch, heads, layer_max_length, head_dim))
            padded_value = value.new_zeros(
                (batch, heads, layer_max_length, head_dim)
            )
            layer_valid = torch.zeros((batch, layer_max_length), dtype=torch.bool)
            for row, view in enumerate(views):
                layer_key = view.cache.layers[layer_index].keys
                layer_value = view.cache.layers[layer_index].values
                if layer_key.shape[0] != 1 or layer_value.shape[0] != 1:
                    raise OptimusGemmaEncoderError(
                        f"layer {layer_index}: request {row} cache shape differs"
                    )
                length = int(layer_key.shape[2])
                if length != int(layer_value.shape[2]):
                    raise OptimusGemmaEncoderError(
                        f"layer {layer_index}: request {row} key/value lengths differ"
                    )
                if length > layer_max_length:
                    raise OptimusGemmaEncoderError(
                        f"layer {layer_index}: request {row} exceeds layer batch width"
                    )
                # Each layer has its own native geometry.  Sliding layers are
                # rolling caches and must not be force-aligned to the global
                # ledger; full layers can use a wider padded width.
                padded_key[row, :, layer_max_length - length:, :] = layer_key[0]
                padded_value[row, :, layer_max_length - length:, :] = layer_value[0]
                layer_valid[row, layer_max_length - length:] = True
            keys.append(padded_key)
            values.append(padded_value)
            validity.append(layer_valid)
            layer_types.append(self.layer_types[layer_index])
        return PaddedEncoderKVBatch(
            identities=tuple(view.identity for view in views),
            layer_types=tuple(layer_types),
            keys=tuple(keys),
            values=tuple(values),
            kv_valid=tuple(validity),
            sequence_lengths=tuple(view.sequence_length for view in views),
        )

    def forget(self, identity: Any = None, *, model_metas: Sequence[Any] | None = None) -> None:
        ident = self._identity(identity, model_metas=model_metas)
        self._caches.pop(ident, None)
        self._prompt_lengths.pop(ident, None)
        self._commits.pop(ident, None)
        self._tokens.pop(ident, None)
        self._positions.pop(ident, None)
        self._masks.pop(ident, None)
