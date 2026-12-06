"""Model-side lifecycle state for native Optimus DiffusionGemma.

This module is intentionally narrow.  It records engine-owned request IDs and
positions, exposes request-scoped self-conditioning, and records the encoder KV
handle produced by prompt prefill or a committed 256-token canvas.  It does not
select rows, choose a budget, unmask tokens, decide EOS, change a scheduler, or
execute a model.

The historical Optimus IBS reference is
``bdlm_serving/runtime/diffusiongemma_optimus.py``.  The lifecycle semantics
preserved here are:

* one request-scoped self-conditioning bank;
* raw previous decoder logits for visited positions;
* zero soft embeddings for fresh positions;
* no cross-request state;
* one native 256-token block commit before the next encoder refresh;
* prompt prefill excluded from decoder lifecycle bookkeeping.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import torch


BLOCK_LENGTH = 256
PROMPT_SOURCE = "engine.prompt_positions"
DECODER_SOURCE = "engine.decoder_positions"
COMMIT_SOURCE = "engine.commit_positions"


class LifecycleContractError(ValueError):
    """The native engine output does not satisfy the model-side lifecycle."""


def _engine_rid(value: Any) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise LifecycleContractError(
            f"request id must be a nonempty native string, got {value!r}"
        )
    return value


def _engine_ints(values: Any, *, source: str) -> tuple[int, ...]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise LifecycleContractError(
                f"{source}: native positions must be 1-D, got {tuple(values.shape)}"
            )
        values = values.detach().cpu().tolist()
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise LifecycleContractError(f"{source}: native positions must be a sequence")
    rows = tuple(values)
    if not rows or any(type(row) is not int or row < 0 for row in rows):
        raise LifecycleContractError(
            f"{source}: native positions must be nonnegative Python ints, got {rows!r}"
        )
    if len(set(rows)) != len(rows):
        raise LifecycleContractError(f"{source}: native positions contain duplicates")
    return rows


@dataclass(frozen=True)
class EngineSpan:
    """A position span copied from a native engine context, never inferred."""

    rid: str
    positions: tuple[int, ...]
    source: str

    @classmethod
    def make(cls, rid: Any, positions: Any, *, source: str) -> "EngineSpan":
        return cls(
            rid=_engine_rid(rid),
            positions=_engine_ints(positions, source=source),
            source=source,
        )


@dataclass(frozen=True)
class PrefillReceipt:
    rid: str
    prompt_positions: tuple[int, ...]
    prompt_token_count: int
    encoder_kv_handle: Any
    source: str


@dataclass(frozen=True)
class SelfConditioningInputs:
    rid: str
    positions: tuple[int, ...]
    logits: torch.Tensor | None
    visited: tuple[bool, ...]
    raw_previous_logits: tuple[torch.Tensor | None, ...]

    @property
    def has_visited(self) -> bool:
        return any(self.visited)


@dataclass(frozen=True)
class CommitReceipt:
    rid: str
    block_index: int
    engine_positions: tuple[int, ...]
    encoder_token_ids: tuple[int, ...]
    encoder_kv_handle: Any
    source: str


@dataclass
class _RequestState:
    rid: str
    block_length: int
    prompt: PrefillReceipt
    encoder_kv_handle: Any
    self_conditioning: dict[int, torch.Tensor] = field(default_factory=dict)
    committed_positions: set[int] = field(default_factory=set)
    committed_blocks: tuple[CommitReceipt, ...] = ()


class OptimusGemmaLifecycle:
    """Model-side lifecycle adapter for native Optimus DiffusionGemma requests.

    A runner passes the request ID and positions exactly as supplied by the
    native engine.  Model execution remains outside this class: callers pass
    the output of prompt prefill, decoder forward/get-logits, or block-commit
    encoder forward.  No method selects rows or changes IBS thresholds.
    """

    def __init__(self, *, block_length: int = BLOCK_LENGTH):
        if type(block_length) is not int or block_length <= 0:
            raise LifecycleContractError("block_length must be a positive integer")
        self.block_length = block_length
        self._states: dict[str, _RequestState] = {}

    @staticmethod
    def _span(
        rid: Any,
        positions: EngineSpan,
        *,
        source: str,
        expected_rid: str | None = None,
    ) -> EngineSpan:
        if not isinstance(positions, EngineSpan):
            raise LifecycleContractError(
                "positions must be an EngineSpan copied from the native engine; "
                f"got {positions!r}"
            )
        if positions.rid != rid:
            raise LifecycleContractError(
                f"native rid mismatch: engine span has {positions.rid!r}, expected {rid!r}"
            )
        if not positions.source.startswith("engine."):
            raise LifecycleContractError(
                f"positions must carry a native engine source, got {positions.source!r}"
            )
        span = EngineSpan(
            rid=rid,
            positions=tuple(positions.positions),
            source=positions.source,
        )
        if expected_rid is not None and span.rid != expected_rid:
            raise LifecycleContractError(
                f"native rid mismatch: engine supplied {span.rid!r}, expected {expected_rid!r}"
            )
        return span

    @staticmethod
    def _tensor_ints(values: Any, *, source: str, count: int | None = None) -> tuple[int, ...]:
        if isinstance(values, torch.Tensor):
            if values.ndim != 1:
                raise LifecycleContractError(
                    f"{source}: engine token ids must be 1-D, got {tuple(values.shape)}"
                )
            values = values.detach().cpu().tolist()
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
            raise LifecycleContractError(f"{source}: engine token ids must be a sequence")
        rows = tuple(values)
        if not rows or any(type(row) is not int or row < 0 for row in rows):
            raise LifecycleContractError(
                f"{source}: engine token ids must be nonnegative Python ints, got {rows!r}"
            )
        if count is not None and len(rows) != count:
            raise LifecycleContractError(
                f"{source}: token count {len(rows)} != engine position count {count}"
            )
        return rows

    @staticmethod
    def _model_output(output: Any) -> Any:
        if output is None:
            raise LifecycleContractError("native model output is required")
        if isinstance(output, Mapping):
            return output
        if hasattr(output, "encoder_past_key_values"):
            # Common native wrapper naming for the separately encoded prompt.
            return SimpleNamespaceLike(output)
        return output

    @staticmethod
    def _field(output: Any, name: str) -> Any:
        if isinstance(output, Mapping):
            return output.get(name)
        return getattr(output, name, None)

    @staticmethod
    def _require_kv(output: Any, *, phase: str) -> Any:
        value = OptimusGemmaLifecycle._field(
            output, "encoder_past_key_values"
        )
        if value is None:
            value = OptimusGemmaLifecycle._field(output, "past_key_values")
        if value is None:
            raise LifecycleContractError(
                f"{phase}: native model output has no encoder/past KV handle"
            )
        if isinstance(value, (list, tuple)) and not value:
            raise LifecycleContractError(f"{phase}: native encoder KV is empty")
        return value

    @staticmethod
    def _require_logits(
        output: Any,
        *,
        logits: torch.Tensor | None,
        phase: str,
        count: int,
    ) -> torch.Tensor:
        value = logits
        if value is None and output is not None:
            value = OptimusGemmaLifecycle._field(output, "logits")
        if value is None:
            raise LifecycleContractError(
                f"{phase}: output has no logits; call the native model slot's "
                "get_logits before recording request-scoped self-conditioning"
            )
        if not isinstance(value, torch.Tensor):
            raise LifecycleContractError(f"{phase}: logits must be a torch.Tensor")
        if value.ndim != 2 or value.shape[0] != count:
            raise LifecycleContractError(
                f"{phase}: logits must be [engine_position_count, vocab], got "
                f"{tuple(value.shape)} for {count} positions"
            )
        return value

    def prefill(
        self,
        rid: Any,
        *,
        token_ids: Sequence[int] | torch.Tensor,
        engine_positions: EngineSpan,
        model_output: Any,
    ) -> PrefillReceipt:
        """Record one native prompt-prefill output and its encoder KV handle."""
        rid = _engine_rid(rid)
        if rid in self._states:
            raise LifecycleContractError(f"{rid!r}: request is already prefilled")
        span = self._span(
            rid,
            engine_positions,
            source=PROMPT_SOURCE,
            expected_rid=rid,
        )
        tokens = self._tensor_ints(
            token_ids,
            source="engine.prompt_token_ids",
            count=len(span.positions),
        )
        output = self._model_output(model_output)
        encoder_kv = self._require_kv(output, phase="prompt prefill")
        receipt = PrefillReceipt(
            rid=rid,
            prompt_positions=span.positions,
            prompt_token_count=len(tokens),
            encoder_kv_handle=encoder_kv,
            source=span.source,
        )
        self._states[rid] = _RequestState(
            rid=rid,
            block_length=self.block_length,
            prompt=receipt,
            encoder_kv_handle=encoder_kv,
        )
        return receipt

    def _state(self, rid: Any) -> _RequestState:
        rid = _engine_rid(rid)
        state = self._states.get(rid)
        if state is None:
            raise LifecycleContractError(f"{rid!r}: prompt prefill has not been recorded")
        return state

    def self_conditioning_inputs(
        self,
        rid: Any,
        *,
        engine_positions: EngineSpan,
    ) -> SelfConditioningInputs:
        """Build archived raw-logit/zero-soft-embedding inputs for one request.

        Positions and their ordering come from the native engine.  Fresh
        positions receive zeros; previously observed positions receive their
        raw previous logits.  This is per-request and never selects positions.
        """
        span = self._span(
            rid,
            engine_positions,
            source=DECODER_SOURCE,
            expected_rid=rid,
        )
        state = self._state(span.rid)
        visited = tuple(position in state.self_conditioning for position in span.positions)
        if not any(visited):
            return SelfConditioningInputs(
                rid=state.rid,
                positions=span.positions,
                logits=None,
                visited=visited,
                raw_previous_logits=(None,) * len(span.positions),
            )
        reference = next(
            state.self_conditioning[position]
            for position, seen in zip(span.positions, visited)
            if seen
        )
        logits = torch.zeros(
            (1, len(span.positions), reference.shape[-1]),
            dtype=reference.dtype,
            device=reference.device,
        )
        raw_previous: list[torch.Tensor | None] = []
        for index, (position, seen) in enumerate(zip(span.positions, visited)):
            previous = state.self_conditioning.get(position)
            raw_previous.append(previous)
            if seen:
                logits[0, index] = previous
        return SelfConditioningInputs(
            rid=state.rid,
            positions=span.positions,
            logits=logits,
            visited=visited,
            raw_previous_logits=tuple(raw_previous),
        )

    def observe_decoder(
        self,
        rid: Any,
        *,
        engine_positions: EngineSpan,
        model_output: Any = None,
        logits: torch.Tensor | None = None,
    ) -> tuple[SelfConditioningInputs, tuple[torch.Tensor, ...]]:
        """Record decoder logits for engine-selected positions.

        ``logits`` must be produced by the native model slot from the real
        engine positions (normally ``model.forward(...).last_hidden_state`` followed
        by ``model.get_logits``).  The method records all supplied rows, exactly
        as the archived IBS bank records fresh and visited rows after forward.
        """
        span = self._span(
            rid,
            engine_positions,
            source=DECODER_SOURCE,
            expected_rid=rid,
        )
        state = self._state(span.rid)
        logits = self._require_logits(
            model_output,
            logits=logits,
            phase="decoder observation",
            count=len(span.positions),
        )
        current = self.self_conditioning_inputs(state.rid, engine_positions=span)
        if current.logits is not None:
            logits = logits.to(
                dtype=current.logits.dtype, device=current.logits.device
            )
        recorded: list[torch.Tensor] = []
        for position, row in zip(span.positions, logits):
            state.self_conditioning[position] = row.detach().clone()
            recorded.append(state.self_conditioning[position])
        return current, tuple(recorded)

    def commit_block(
        self,
        rid: Any,
        *,
        engine_positions: EngineSpan,
        encoder_token_ids: Sequence[int] | torch.Tensor,
        model_output: Any,
    ) -> CommitReceipt:
        """Record one native encoder refresh for a completed 256-token block.

        The caller supplies the finalized token IDs and positions exactly as
        produced by the engine.  ``model_output`` must contain the encoder KV
        produced by that real refresh.  This method does not verify resolution,
        select the next block, or decide EOS.
        """
        span = self._span(
            rid,
            engine_positions,
            source=COMMIT_SOURCE,
            expected_rid=rid,
        )
        state = self._state(span.rid)
        tokens = self._tensor_ints(
            encoder_token_ids,
            source="engine.encoder_token_ids",
            count=len(span.positions),
        )
        prompt_end = state.prompt.prompt_positions[-1] + 1
        first_suffix = tuple(range(prompt_end, prompt_end + (-prompt_end % state.block_length)))
        if len(span.positions) != state.block_length and not (
            not state.committed_blocks and span.positions == first_suffix and first_suffix
        ):
            raise LifecycleContractError(
                f"{rid!r}: Optimus IBS commits exactly {state.block_length} "
                f"engine positions, got {len(span.positions)}"
            )
        overlap = sorted(set(span.positions) & state.committed_positions)
        if overlap:
            raise LifecycleContractError(
                f"{rid!r}: block commit repeats native positions {overlap[:8]}"
            )
        output = self._model_output(model_output)
        encoder_kv = self._require_kv(output, phase="block-commit encoder")
        receipt = CommitReceipt(
            rid=rid,
            block_index=len(state.committed_blocks),
            engine_positions=span.positions,
            encoder_token_ids=tokens,
            encoder_kv_handle=encoder_kv,
            source=span.source,
        )
        state.committed_positions.update(span.positions)
        state.committed_blocks += (receipt,)
        # Archived encode(False) replaces the shared encoder cache handle.
        state.encoder_kv_handle = encoder_kv
        return receipt

    def encoder_kv_handle(self, rid: Any) -> Any:
        return self._state(rid).encoder_kv_handle

    def committed_positions(self, rid: Any) -> tuple[int, ...]:
        return tuple(sorted(self._state(rid).committed_positions))

    def committed_block_count(self, rid: Any) -> int:
        return len(self._state(rid).committed_blocks)

    def close(self, rid: Any) -> None:
        self._states.pop(_engine_rid(rid), None)


class SimpleNamespaceLike:
    """Minimal read-only adapter for an output object plus override mapping."""

    def __init__(self, output: Any):
        self._output = output

    def __getattr__(self, name: str) -> Any:
        return getattr(self._output, name)
