"""Lifecycle glue between the native LMDeploy engine and Gemma model bridge.

This module does not edit FIFO/config/controller code.  In a serving run it
supplies the two objects normally passed to ``NativeOptimusFifoRunner``:

* ``batch_tap`` -- subclasses the FIFO batch tap, installs
  ``optimus_request_identity.identity_transport`` around the live
  ``InputsMakerAsync``, and records the engine's true prompt plus masked
  prefill suffix.
* ``unmask_tap`` -- wraps the live ``DLLMSequenceStrategy.update_running`` and
  emits accepted outcomes and completed-block commit events from the native
  output mask/tokens.

Gemma's generated EOS is inclusive and precedes a later length stop. No
confidence threshold, acceptance decision, row selection or ordering changes.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

try:
    import optimus_lmdeploy_fifo as fifo
    from optimus_request_identity import identity_transport
except ImportError:  # same model-side package in deployment
    from . import optimus_lmdeploy_fifo as fifo
    from .optimus_request_identity import identity_transport


DLLM_MASKED = int(fifo.DLLM_MASKED)
DLLM_UNMASKED = int(fifo.DLLM_UNMASKED)


class EngineLifecycleGlueError(ValueError):
    """The real engine did not provide a coherent lifecycle event."""


def gemma_commit_stops(snapshots, outputs, block_size, stop_ids):
    """Set the stop metadata *before* native update_running publishes a block."""
    masks = outputs.extra_outputs.dllm_mask.view(len(snapshots), block_size).numpy()
    ids = outputs.next_token_ids.view(len(snapshots), block_size).numpy()
    complete = np.flatnonzero((masks == DLLM_UNMASKED).all(axis=1))
    changes = 0
    for i in complete:
        s = snapshots[i]
        # Prefill can span several physical blocks; only its last block is returned.
        origin = s["history_start"] + len(s["mask"]) - block_size
        first_new = s["num_valid_ids"] - origin
        if not 0 <= first_new <= block_size:
            raise EngineLifecycleGlueError("Gemma publication outside native valid interval")
        suffix = ids[i, first_new:]
        hits = np.flatnonzero(np.isin(suffix, stop_ids))
        if hits.size:
            pos = first_new + int(hits[0])
            if not bool(outputs.stopped[i]) or pos < int(outputs.stop_pos[i]):
                outputs.stopped[i] = True
                outputs.stop_pos[i] = pos
                changes += 1
    return changes


@dataclass(frozen=True)
class EnginePrefillEvent:
    identity: tuple[int, int]
    rid: str
    session_id: int
    seq_id: int
    true_prompt_ids: tuple[int, ...]
    dispatched_count: int
    mask_suffix_count: int
    suffix_dllm_mask: tuple[int, ...]
    seed: int | None
    source: str = "engine.InputsMakerAsync"


@dataclass(frozen=True)
class EngineUnmaskEvent:
    identity: tuple[int, int]
    rid: str
    absolute_positions: tuple[int, ...]
    proposal_ids: tuple[int, ...]
    accepted: tuple[bool, ...]
    source: str = "engine.DLLMSequenceStrategy"


@dataclass(frozen=True)
class EngineBlockCommitEvent:
    identity: tuple[int, int]
    rid: str
    block_start: int
    block_length: int
    token_ids: tuple[int, ...]
    source: str = "engine.DLLMSequenceStrategy"


class _EngineLifecycleBatchTap(fifo.ModelBatchTap):
    """FIFO batch tap plus engine prefill-lifecycle observation."""

    def __init__(self, glue: "EngineLifecycleGlue") -> None:
        super().__init__(
            identity_keys=("bdlm_gemma_native_identity",),
            identity_container=None,
            prefill_geometry=self._prefill_geometry,
        )
        self.glue = glue
        self._inputs_maker: Any = None
        self._identity_stack: ExitStack | None = None
        self._original_create_inputs: Any = None

    def install(self, inputs_maker: Any) -> None:
        if self._original_create_inputs is not None:
            raise fifo.NativeFifoUnavailable("engine lifecycle batch already installed")
        self._original_create_inputs = getattr(
            inputs_maker, "create_model_inputs", None
        )
        self._identity_stack = ExitStack()
        self._identity_stack.enter_context(identity_transport(inputs_maker))
        super().install(inputs_maker)
        self._inputs_maker = inputs_maker

    def uninstall(self) -> None:
        try:
            super().uninstall()
            if self._identity_stack is not None:
                self._identity_stack.close()
                self._identity_stack = None
        finally:
            self._inputs_maker = None
            self._original_create_inputs = None

    def _prefill_geometry(self, index: int, messages: Any, model_inputs: Any):
        """FIFO-owned geometry callback: report true prompt rows only."""
        rows = []
        for message in messages:
            event = self.glue._event_for_message(message)
            if event is None:
                return len(tuple(getattr(message, "token_ids", ()) or ())), 0
            rows.append(len(event.true_prompt_ids))
        return sum(rows), 0

    def _record(self, messages: Any, is_prefill: bool, model_inputs: Any) -> None:
        if is_prefill:
            self.glue.observe_prefill(messages, model_inputs)
        super()._record(messages, is_prefill, model_inputs)
        # to_device constructs a new ModelInputs; its model_metas survive.
        record = self.records[-1]
        for meta, row in zip(model_inputs.model_metas, record.rows, strict=True):
            meta[fifo.DISPATCH_KEY] = (record.index, row.session_id, row.seq_id)


class EngineLifecycleUnmaskTap:
    """Contract-compatible unmask tap emitting native lifecycle outcomes."""

    def __init__(self, glue: "EngineLifecycleGlue") -> None:
        self.glue = glue
        self._owner: Any = None
        self._original: Callable[..., Any] | None = None
        self.errors: list[str] = []
        self.forward_steps = 0
        self.prefill_steps = 0
        self.prompt_only_steps = 0
        self.unmask_events: list[EngineUnmaskEvent] = []
        self.commit_events: list[EngineBlockCommitEvent] = []

    def install(self, strategy: Any) -> None:
        if self._original is not None:
            raise fifo.NativeFifoUnavailable("engine lifecycle unmask already installed")
        if not hasattr(strategy, "__dict__"):
            raise fifo.NativeFifoUnavailable("DLLM strategy has no __dict__")
        original = getattr(strategy, "update_running", None)
        if not callable(original):
            raise fifo.TapContractError("DLLM strategy has no update_running()")
        self._original = original
        self._owner = strategy

        def tapped(running: Any, batched_outputs: Any, model_inputs: Any) -> Any:
            snapshots = self._snapshots(running)
            if self.glue.generation_stop_ids:
                self.glue.adjusted_eos_rows += gemma_commit_stops(
                    snapshots, batched_outputs, int(running[0].dllm_block_length),
                    self.glue.generation_stop_ids,
                )
            result = original(running, batched_outputs, model_inputs)
            self.forward_steps += 1
            if not bool(getattr(model_inputs, "is_decoding", True)):
                self.prefill_steps += 1
            try:
                self._emit_events(
                    snapshots, running, batched_outputs, model_inputs
                )
            except Exception as exc:  # observation must not break engine
                self.errors.append(f"{type(exc).__name__}: {exc}")
            return result

        strategy.update_running = tapped

    def uninstall(self) -> None:
        if self._owner is not None and self._original is not None:
            self._owner.update_running = self._original
        self._owner = None
        self._original = None

    def _snapshots(self, running: Sequence[Any]) -> list[dict[str, Any]]:
        snapshots = []
        for message in running:
            seq_id = self._as_int(getattr(message, "seq_id", None))
            session_id = self._as_int(getattr(message, "session_id", None))
            if seq_id is None or session_id is None:
                raise EngineLifecycleGlueError(
                    "native DLLM message lacks seq_id/session_id"
                )
            snapshots.append(
                {
                    "seq_id": seq_id,
                    "session_id": session_id,
                    "mask": self._mask(message),
                    "history_start": int(message.num_history_ids),
                    "valid_ids": self._valid_ids(message),
                    "num_valid_ids": self._as_int(
                        getattr(message, "num_valid_ids", None)
                    ),
                }
            )
        return snapshots

    def _emit_events(self, snapshots: Sequence[Mapping[str, Any]],
                     running: Sequence[Any], batched_outputs: Any,
                     model_inputs: Any) -> None:
        extra = getattr(batched_outputs, "extra_outputs", None)
        output_mask = getattr(extra, "dllm_mask", None) if extra else None
        next_ids = getattr(batched_outputs, "next_token_ids", None)
        if output_mask is None or next_ids is None:
            return
        output_mask = output_mask.detach().cpu().view(len(running), -1)
        next_ids = next_ids.detach().cpu().view(len(running), -1)
        # Optimus returns a dense output mask even when sampling only a
        # subset. Untouched MASK rows have no proposal and keep their noise.
        offsets = getattr(model_inputs, "processing_mask_dense_offsets", None)
        sampled = None
        if offsets is not None:
            sampled = [[] for _ in running]
            width = output_mask.shape[1]
            for offset in offsets.tolist():
                seq, row = divmod(int(offset), width)
                if not 0 <= seq < len(running) or row in sampled[seq]:
                    raise EngineLifecycleGlueError("invalid native sparse sampling offsets")
                sampled[seq].append(row)
        elif getattr(model_inputs, "processing_indices", None) is not None:
            raise EngineLifecycleGlueError("missing native IBS sampling offsets")
        deltas: dict[int, int] = {}
        for position, (snapshot, message) in enumerate(
            zip(snapshots, running, strict=True)
        ):
            identity = self.glue.identity_for_message(message)
            rid = self.glue.rid_for_identity(identity)
            block_length = int(getattr(message, "dllm_block_length", 0) or 0)
            if block_length <= 0:
                raise EngineLifecycleGlueError(
                    "native DLLM message lacks block length"
                )
            row_mask = output_mask[position].tolist()
            proposals = next_ids[position].tolist()
            prior_mask = list(snapshot["mask"])
            start = len(prior_mask) - block_length
            if start < 0:
                raise EngineLifecycleGlueError(
                    f"{rid!r}: native active window shorter than block"
                )
            active_prior = prior_mask[start:]
            block_start = snapshot["history_start"] + start
            block_end = block_start + block_length
            if len(active_prior) != len(row_mask):
                raise EngineLifecycleGlueError(
                    f"{rid!r}: prior/output active mask widths differ"
                )
            evaluated = [
                index for index, old in enumerate(active_prior)
                if int(old) == DLLM_MASKED
            ]
            if sampled is not None:
                selected = sampled[position]
                masked = set(evaluated)
                if not set(selected).issubset(masked) or any(
                    int(row_mask[i]) != DLLM_MASKED for i in masked.difference(selected)
                ):
                    raise EngineLifecycleGlueError("native unmask disagrees with sampling offsets")
                evaluated = selected
            accepted_flags = tuple(
                int(row_mask[index]) != DLLM_MASKED for index in evaluated
            )
            if evaluated:
                event = EngineUnmaskEvent(
                    identity=identity,
                    rid=rid,
                    absolute_positions=tuple(
                        block_start + index
                        for index in evaluated
                    ),
                    proposal_ids=tuple(
                        int(proposals[index]) for index in evaluated
                    ),
                    accepted=accepted_flags,
                )
                self.unmask_events.append(event)
                self.glue.on_native_unmask(
                    identity,
                    absolute_positions=event.absolute_positions,
                    proposal_ids=torch.tensor(event.proposal_ids, dtype=torch.long),
                    accepted=torch.tensor(event.accepted, dtype=torch.bool),
                )
                deltas[int(snapshot["seq_id"])] = sum(accepted_flags)

            deltas.setdefault(int(snapshot["seq_id"]), 0)
            if int(message.num_history_ids) == block_end:
                # Only the CACHED transition advances the IBS history cursor.
                # An exactly aligned prompt can be cached without new tokens.
                if block_end <= len(self.glue.true_prompt_for_session(snapshot["session_id"])):
                    continue
                valid = self._valid_ids(message)[:block_end]
                if len(valid) != block_end:
                    raise EngineLifecycleGlueError(f"{rid!r}: cached block exceeds valid token ledger")
                committed = valid[block_start:block_end]
                event = EngineBlockCommitEvent(
                    identity=identity,
                    rid=rid,
                    block_start=block_start,
                    block_length=block_length,
                    token_ids=committed,
                )
                self.commit_events.append(event)
                self.glue.bridge.commit_native_block(
                    identity=identity,
                    full_encoder_token_ids=torch.tensor(
                        valid, dtype=torch.long
                    ),
                    full_engine_positions=torch.arange(
                        block_end, dtype=torch.long
                    ),
                )
        if self.glue.batch_tap is not None:
            self.glue.batch_tap.attach_m2t(model_inputs, deltas)

    @staticmethod
    def _as_int(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, (tuple, list)) and len(value) == 1:
            value = value[0]
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _mask(message: Any) -> tuple[int, ...]:
        value = getattr(message, "dllm_mask", None)
        if value is None:
            raise EngineLifecycleGlueError("native message lacks dllm_mask")
        if isinstance(value, np.ndarray):
            value = value.tolist()
        elif hasattr(value, "tolist"):
            value = value.detach().cpu().tolist()
        return tuple(int(item) for item in value)

    @staticmethod
    def _valid_ids(message: Any) -> tuple[int, ...]:
        value = getattr(message, "valid_ids", None)
        if value is None:
            raise EngineLifecycleGlueError("native message lacks valid_ids")
        if isinstance(value, np.ndarray):
            value = value.tolist()
        elif hasattr(value, "tolist"):
            value = value.detach().cpu().tolist()
        return tuple(int(item) for item in value)


class EngineLifecycleGlue:
    """Own the lifecycle taps and forward engine-owned events to bridge."""

    def __init__(
        self,
        bridge: Any,
        *,
        prompt_by_session: Mapping[int, Sequence[int]] | Callable[[int], Sequence[int] | None] | None = None,
        seed_by_session: Mapping[int, int] | Callable[[int], int | None] | None = None,
    ) -> None:
        self.bridge = bridge
        self.generation_stop_ids = ()
        self.adjusted_eos_rows = 0
        self._prompt_by_session = prompt_by_session
        self._seed_by_session = seed_by_session
        self._runner: Any = None
        self.batch_tap = _EngineLifecycleBatchTap(self)
        self.unmask_tap = EngineLifecycleUnmaskTap(self)
        self.prefill_events: list[EnginePrefillEvent] = []
        self._pending_prefill: dict[tuple[int, int], EnginePrefillEvent] = {}
        self._identity_by_message: dict[tuple[int, int], tuple[int, int]] = {}
        self._rid_by_identity: dict[tuple[int, int], str] = {}
        self._live_sessions: dict[int, tuple[int, int]] = {}

    def bind_runner(self, runner: Any) -> None:
        """Attach to an already-constructed FIFO runner without editing it."""
        if runner is None:
            raise EngineLifecycleGlueError("FIFO runner is required")
        self._runner = runner
        runner.batch_tap = self.batch_tap
        runner.unmask_tap = self.unmask_tap
        runner.finish_native_session = self.finish_native_session
        self.bridge.bind_engine_glue(self)

    async def finish_native_session(self, session_id: int) -> None:
        identity = self._live_sessions.pop(session_id)
        await self._runner.instance.async_end(session_id)
        self.bridge.release_native_request(identity)

    def attach_forward_tap(self, forward_tap: Any) -> None:
        self.bridge.attach(forward_tap)

    def identity_for_message(self, message: Any) -> tuple[int, int]:
        seq_id = int(getattr(message, "seq_id", 0))
        session_id = int(getattr(message, "session_id", 0))
        key = (seq_id, session_id)
        identity = self._identity_by_message.get(key)
        if identity is not None:
            return identity
        # Native identity transport is authoritative.  Once model_metas are
        # materialized this is validated; before that the FIFO admission's
        # session->rid mapping supplies the requested logical identity.
        rid = self.rid_for_session(session_id)
        # The scheduler's seq_id is engine-owned and becomes seq_id in the
        # native identity pair.  session_id is likewise engine-owned.
        identity = (session_id, seq_id)
        self._identity_by_message[key] = identity
        self._register_rid(identity, rid)
        return identity

    def _event_for_message(self, message: Any) -> EnginePrefillEvent | None:
        try:
            identity = self.identity_for_message(message)
        except EngineLifecycleGlueError:
            return None
        return self._pending_prefill.get(identity)

    def rid_for_message(self, message: Any) -> str:
        return self.rid_for_identity(self.identity_for_message(message))

    def observe_prefill(self, messages: Any, model_inputs: Any) -> None:
        identities = self.bridge.identities(
            getattr(model_inputs, "model_metas", None)
        )
        if len(identities) != len(messages):
            raise EngineLifecycleGlueError(
                "native identities and engine prefill batch are not aligned"
            )
        for identity, message in zip(identities, messages, strict=True):
            registered = self.identity_for_message(message)
            if registered != identity:
                raise EngineLifecycleGlueError(
                    f"identity transport mismatch: native {identity!r} != "
                    f"message {registered!r}"
                )
            rid = self.rid_for_identity(identity)
            session_id = int(getattr(message, "session_id", 0))
            seq_id = int(getattr(message, "seq_id", 0))
            dispatched = tuple(
                int(value) for value in getattr(message, "token_ids", ())
            )
            true_prompt = tuple(self.true_prompt_for_session(session_id))
            if len(dispatched) < len(true_prompt):
                raise EngineLifecycleGlueError(
                    f"{rid!r}: engine dispatched fewer rows than true prompt"
                )
            native_mask = tuple(EngineLifecycleUnmaskTap._mask(message))
            if len(native_mask) < len(dispatched):
                raise EngineLifecycleGlueError(
                    f"{rid!r}: native prefill mask is shorter than dispatched rows"
                )
            suffix_dllm_mask = native_mask[len(true_prompt):]
            seed = self.seed_for_session(session_id)
            event = EnginePrefillEvent(
                identity=identity,
                rid=rid,
                session_id=session_id,
                seq_id=seq_id,
                true_prompt_ids=true_prompt,
                dispatched_count=len(dispatched),
                mask_suffix_count=len(dispatched) - len(true_prompt),
                suffix_dllm_mask=suffix_dllm_mask,
                seed=seed,
            )
            self.prefill_events.append(event)
            self.bridge.offer_engine_prefill(identity, event)
            self._pending_prefill[identity] = event

    def consume_prefill_event(self, identity: tuple[int, int]) -> EnginePrefillEvent:
        return self._pending_prefill.pop(identity)

    def on_native_unmask(
        self,
        identity: tuple[int, int],
        *,
        absolute_positions,
        proposal_ids,
        accepted,
    ) -> None:
        """Bridge hook; the actual implementation is the model bridge API."""
        self.bridge.settle_native_unmask(
            identity,
            absolute_positions=absolute_positions,
            proposal_ids=proposal_ids,
            accepted=accepted,
        )

    def true_prompt_for_session(self, session_id: int) -> Sequence[int]:
        if callable(self._prompt_by_session):
            value = self._prompt_by_session(session_id)
        else:
            value = (
                self._prompt_by_session.get(session_id)
                if self._prompt_by_session is not None
                else None
            )
        if value is None and self._runner is not None:
            admission = self._runner._admissions.get(session_id)
            value = admission.plan.input_ids if admission else None
        if value is None:
            raise EngineLifecycleGlueError(
                f"session {session_id}: native true prompt is unavailable"
            )
        return tuple(int(item) for item in value)

    def seed_for_session(self, session_id: int) -> int | None:
        if callable(self._seed_by_session):
            return self._seed_by_session(session_id)
        if self._seed_by_session is not None:
            return self._seed_by_session.get(session_id)
        if self._runner is not None:
            admission = self._runner._admissions.get(session_id)
            return getattr(admission.plan, "seed", None) if admission else None
        return None

    def rid_for_session(self, session_id: int) -> str:
        if self._runner is not None:
            admission = self._runner._admissions.get(session_id)
            if admission is not None:
                return str(admission.plan.rid)
        raise EngineLifecycleGlueError(
            f"session {session_id}: native rid is unavailable before admission"
        )

    def rid_for_identity(self, identity: tuple[int, int]) -> str:
        return self._rid_by_identity.get(identity)

    def _register_rid(self, identity: tuple[int, int], rid: str) -> None:
        existing = self._rid_by_identity.get(identity)
        if existing is not None and existing != rid:
            raise EngineLifecycleGlueError(
                f"native identity {identity!r} changed rid {existing!r}->{rid!r}"
            )
        self._rid_by_identity[identity] = rid
        self._live_sessions[identity[0]] = identity

