"""Native Optimus FIFO runner and acceptance CLI for Gemma IBS serving.

What this module observes (read-only, never decides)
    * **F and physical Q** come from the real decoder batch entry,
      ``InputsMakerAsync.create_model_inputs(messages, is_prefill)``.  In the
      delayed-cache decode path the engine sets
      ``seq_length = full(batch, max_q)``, so the physical rows really are
      ``batch * max_q``; ``processing_q_lens`` gives the non-padded rows.
      A physical forward is one call to that entry -- **not** one call to
      ``Scheduler.schedule``.
    * **M2T** comes from ``DLLMSequenceStrategy.update_running`` by diffing each
      sequence's own ``get_dllm_mask_for_iteration()`` before/after the step:
      ``count(prev == DLLM_MASKED and now != DLLM_MASKED)``.  Prompt tokens
      take the prefill path (never counted) and block rollover re-masks a
      whole block (never counted, because it goes MASKED, not unmasked).
    * **Request identity / admission** come from ``Scheduler.schedule``'s own
      ``SchedulerOutput.running``.  It is used only to reconcile which
      sessions the scheduler admitted -- never to count forwards and never to
      size Q.

What this module decides (serving harness only)
    which admitted request gets which session id, and when the next request
    enters the queue (finite FIFO closed loop).  Row selection, unmasking
    choice, the DLLM controller, sampling and EOS remain entirely inside the
    frozen upstream engine.

Everything is hooked by replacing a *bound method on an object the engine
already owns* (``inputs_maker.create_model_inputs``,
``strategy.update_running``, ``scheduler.schedule``).  Each wrapper returns the
original value unchanged.  No source file is edited and no class is patched.

The module imports no torch/numpy at module level, so the tests run without a
GPU, without a torch wheel, and without disturbing a live queue.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


NATIVE_COMMIT = "7343a37b2a69337caa452f17b59727dc6665f039"
DLLM_UNMASKING_STRATEGY = "low_confidence_dynamic"
IBS_Q_TIERS = (32, 64, 128, 256)
RESERVED_GPUS = (0, 4)
DEFAULT_BATCH_SIZE = 8

# lmdeploy.pytorch.consts
DLLM_MASKED = 0
DLLM_UNMASKED = 1
DLLM_CACHED = 2

# Request identity is read from the scheduler's own messages, which are always
# present and authoritative here.  A separate ``optimus_request_identity``
# module injects the same identity into ``model_inputs.model_metas[*]`` for the
# model side to read back through ``StepContext.model_metas``; this module does
# NOT inject anything and never writes model_metas, processing_indices or
# processing_q_lens.  When the injection is present the two are cross-checked,
# so a disagreement is reported instead of silently preferred.
IDENTITY_META_KEYS = ("seq_id", "session_id")
IDENTITY_META_CONTAINER: str | None = None

# Native chunk budget: the engine's own ``chunked_decode_scheduler.schedule(
# actual_batch_size)`` returns a raw integer (17..23 are observed at BS64, so the
# four IBS tiers are NOT the value space).  The x8 mapping and the whole budget
# decision live in ``optimus_budget_units.from_live_scheduler(native,
# calibration)``,
# which is owned elsewhere.  This module only mounts that object onto the live
# ``InputsMakerAsync.chunked_decode_scheduler`` and never computes, rounds, or
# substitutes a budget of its own.
BUDGET_UNITS_MODULE = "optimus_budget_units"
# The live-mount entry point takes the already-built native scheduler instance
# plus the calibration handle: from_live_scheduler(native, calibration).
# The old ``from_original`` took (source: Path, calibration: Path) and must NOT
# be called with a live object -- doing so raised, was swallowed, and left the
# engine running on a wrong budget.  Everything here now fails closed instead.
BUDGET_UNITS_FACTORY = "from_live_scheduler"
BUDGET_UNITS_REJECTED = ("from_original",)

SCHEMA = "optimus-lmdeploy-fifo-runner-v2"
PROBE_SCHEMA = "optimus-lmdeploy-fifo-preflight-v2"
LEDGER_SCHEMA = "optimus-lmdeploy-fifo-ledger-v2"


class NativeFifoUnavailable(RuntimeError):
    """The native LMDeploy entry point cannot be driven as required."""


class FifoGuardError(RuntimeError):
    """Refused to run: GPU reservation or missing explicit permission."""


class TapContractError(RuntimeError):
    """A native hook no longer matches the shape this runner relies on."""


class FifoLedgerError(RuntimeError):
    """The recorded ledger cannot be reconciled with the admissions."""


# ----------------------------------------------------------------------
# observed records
# ----------------------------------------------------------------------
def audit_delivery(
    raw: Sequence[int], delivered: Sequence[int], special_ids: Sequence[int]
) -> dict[str, Any]:
    """Re-derive the delivered stream from the raw ids and audit both counts.

    The measurement point is the only place that can prove the split, so the
    delivered ids are recomputed here instead of being trusted.
    """
    specials = {int(t) for t in special_ids}
    raw_ids = [int(t) for t in raw]
    delivered_ids = [int(t) for t in delivered]
    expected = [t for t in raw_ids if t not in specials]
    removed = [t for t in raw_ids if t in specials]
    matches = expected == delivered_ids
    return {
        "raw_tokens": len(raw_ids),
        "delivered_tokens": len(delivered_ids),
        "raw_count_matches_ids": len(raw_ids) == len(raw),
        "delivered_recomputed": expected,
        "special_removed": removed,
        "special_ids_applied": sorted(specials),
        "delivered_matches_filter": matches,
        "cap_basis": "raw" if specials else "delivered",
    }


@dataclass(frozen=True)
class ObservedRow:
    """One request row inside one physical decoder forward."""

    seq_id: int
    session_id: int
    q: int
    useful_q: int
    history: int

    @property
    def padded(self) -> int:
        return self.q - self.useful_q


@dataclass(frozen=True)
class ObservedForward:
    """One call to the real decoder batch entry = one physical forward.

    ``encoder_calls``/``encoder_q`` record what was actually invoked.  A
    prefill forward always runs the prefix pass, and may *also* run the decoder
    over the padded generated suffix (``_update_token_ids_prefill`` calls
    ``_update_token_ids_decode``), so ``encoder_q`` is not automatically the
    physical row count: it needs the native prefill geometry.  Until that
    helper is supplied, ``encoder_q`` is an upper bound and
    ``encoder_q_exact`` is False so nothing downstream silently trusts it.
    """

    index: int
    is_prefill: bool
    rows: tuple[ObservedRow, ...]
    m2t: Mapping[int, int] = field(default_factory=dict)
    encoder_calls: int = 0
    encoder_q: int = 0
    encoder_q_exact: bool = True

    @property
    def active(self) -> int:
        return len(self.rows)

    @property
    def physical_q(self) -> int:
        return sum(row.q for row in self.rows)

    @property
    def useful_q(self) -> int:
        return sum(row.useful_q for row in self.rows)

    @property
    def padding_q(self) -> int:
        return self.physical_q - self.useful_q


def decoding_phase(model_inputs: Any) -> bool:
    """Prefill and decode share update_running; only the mode differs."""
    return bool(getattr(model_inputs, "is_decoding", True))


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _tolist(value: Any) -> list[int]:
    """Accept a torch tensor, numpy array, or plain sequence."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return [int(v) for v in value.tolist()]
    return [int(v) for v in value]


def _identity_from_meta(
    meta: Any,
    keys: Sequence[str],
    container: str | None,
) -> tuple[int, ...] | None:
    """Read ``(seq_id, session_id)`` out of one ``model_metas`` entry.

    All keys must be present or nothing is returned, so a half-written entry
    can never be mistaken for an identity.
    """
    if not isinstance(meta, Mapping):
        return None
    if tuple(keys) == ("bdlm_gemma_native_identity",):
        pair = meta.get(keys[0])
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(type(x) is int for x in pair):
            return (pair[1], pair[0])  # Native transport stores (session_id, seq_id).
        return None
    if container is not None:
        nested = meta.get(container)
        if isinstance(nested, Mapping):
            meta = nested
    values: list[int] = []
    for key in keys:
        if key not in meta:
            return None
        value = _as_int(meta[key])
        if value is None:
            return None
        values.append(value)
    return tuple(values)


# ----------------------------------------------------------------------
# hook 1: the real decoder batch entry (F and physical Q)
# ----------------------------------------------------------------------
DISPATCH_KEY = "_gemma_fifo_dispatch"


def _dispatch_rows(inputs):
    metas = getattr(inputs, "model_metas", None) or ()
    tags = [m.get(DISPATCH_KEY) if isinstance(m, Mapping) else None for m in metas]
    if not any(tag is not None for tag in tags):
        return None
    if not all(isinstance(tag, tuple) and len(tag) == 3 for tag in tags):
        raise FifoLedgerError("incomplete dispatch metadata")
    return tuple(tags)


class ModelBatchTap:
    """Wrap ``InputsMakerAsync.create_model_inputs``.

    This is the only place that defines a physical forward.  Two forwards with
    the same request ids are two forwards, which is exactly what the previous
    ``schedule()``-based counter got wrong.
    """

    def __init__(
        self,
        identity_keys: Sequence[str] = IDENTITY_META_KEYS,
        identity_container: str | None = IDENTITY_META_CONTAINER,
        prefill_geometry: Callable[[int, Any, Any], tuple[int, int]] | None = None,
    ) -> None:
        # ``prefill_geometry(index, messages, model_inputs) -> (encoder_q,
        # decoder_q)`` is owned separately; when absent the encoder share is an
        # upper bound and is flagged inexact.
        self.prefill_geometry = prefill_geometry
        self.identity_keys = tuple(identity_keys)
        self.identity_container = identity_container
        self.identity_rows = 0
        self.identity_mismatches: list[tuple[int, tuple, tuple]] = []
        self._owner: Any = None
        self._original: Callable[..., Any] | None = None
        self.records: list[ObservedForward] = []
        self.index_by_inputs: dict[int, int] = {}
        self.m2t_by_forward: dict[int, dict[int, int]] = {}
        self.errors: list[str] = []
        self.pending_after: list[int] = []
        self._pending: Callable[[], int] | None = None

    def install(self, inputs_maker: Any) -> None:
        if self._original is not None:
            raise NativeFifoUnavailable("model batch tap already installed")
        if not hasattr(inputs_maker, "__dict__"):
            raise NativeFifoUnavailable("inputs_maker has no __dict__")
        original = getattr(inputs_maker, "create_model_inputs", None)
        if not callable(original):
            raise TapContractError(
                "inputs_maker has no create_model_inputs(); the decoder batch "
                "entry changed"
            )
        self._original = original
        self._owner = inputs_maker

        def tapped(messages: Any, is_prefill: bool) -> Any:
            model_inputs = original(messages, is_prefill)
            try:
                self._record(messages, is_prefill, model_inputs)
            except Exception as exc:  # noqa: BLE001 - never break the engine
                self.errors.append(f"{type(exc).__name__}: {exc}")
            return model_inputs

        inputs_maker.create_model_inputs = tapped

    def uninstall(self) -> None:
        if self._owner is not None and self._original is not None:
            self._owner.create_model_inputs = self._original
        self._owner = None
        self._original = None

    def bind_pending(self, counter: Callable[[], int]) -> None:
        self._pending = counter

    def _record(self, messages: Any, is_prefill: bool, model_inputs: Any) -> None:
        seq_length = getattr(model_inputs, "seq_length", None)
        if seq_length is None:
            raise TapContractError(
                "ModelInputs has no seq_length; cannot size physical Q"
            )
        q_rows = _tolist(seq_length)
        if len(q_rows) != len(messages):
            raise TapContractError(
                f"seq_length has {len(q_rows)} rows for {len(messages)} messages"
            )
        history = _tolist(getattr(model_inputs, "history_lengths", None))
        processing = getattr(model_inputs, "processing_q_lens", None)
        useful = _tolist(processing) if processing is not None else list(q_rows)
        if len(useful) != len(q_rows):
            useful = list(q_rows)
        else:
            clamped = [min(u, q) for u, q in zip(useful, q_rows)]
            if clamped != useful:
                # processing_q_lens can never exceed the padded row width.
                self.errors.append(
                    "processing_q_lens exceeded seq_length for "
                    f"{[i for i, (a, b) in enumerate(zip(useful, q_rows)) if a > b]}"
                )
            useful = clamped

        metas = getattr(model_inputs, "model_metas", None)
        if not isinstance(metas, (list, tuple)):
            metas = None

        rows = []
        for position, message in enumerate(messages):
            seq_id = _as_int(getattr(message, "seq_id", None))
            session_id = _as_int(getattr(message, "session_id", None))
            if seq_id is None or session_id is None:
                raise TapContractError(
                    "message is missing seq_id/session_id; cannot attribute rows"
                )
            if metas is not None and position < len(metas):
                declared = _identity_from_meta(
                    metas[position], self.identity_keys, self.identity_container
                )
                if declared is not None:
                    self.identity_rows += 1
                    if declared != (seq_id, session_id):
                        self.identity_mismatches.append(
                            (position, declared, (seq_id, session_id))
                        )
            rows.append(
                ObservedRow(
                    seq_id=seq_id,
                    session_id=session_id,
                    q=q_rows[position],
                    useful_q=useful[position],
                    history=history[position] if position < len(history) else 0,
                )
            )
        index = len(self.records)
        physical_q = sum(row.q for row in rows)
        encoder_calls = 1 if is_prefill else 0
        encoder_q = 0
        encoder_q_exact = True
        if is_prefill:
            if self.prefill_geometry is not None:
                try:
                    encoder_q = int(self.prefill_geometry(index, messages, model_inputs)[0])
                except Exception as exc:  # noqa: BLE001
                    self.errors.append(f"prefill_geometry: {type(exc).__name__}: {exc}")
                    encoder_q, encoder_q_exact = physical_q, False
            else:
                encoder_q, encoder_q_exact = physical_q, False
        self.records.append(
            ObservedForward(
                index=index,
                is_prefill=bool(is_prefill),
                rows=tuple(rows),
                encoder_calls=encoder_calls,
                encoder_q=encoder_q,
                encoder_q_exact=encoder_q_exact,
            )
        )
        self.index_by_inputs[id(model_inputs)] = index
        if self._pending is not None:
            self.pending_after.append(int(self._pending()))

    def dispatch_index(self, tags, inputs_id):
        if tags is None:
            return self.index_by_inputs.get(inputs_id)
        index = tags[0][0]
        if not (type(index) is int and 0 <= index < len(self.records)):
            raise FifoLedgerError("unknown dispatch index")
        expected = tuple((index, r.session_id, r.seq_id) for r in self.records[index].rows)
        if tags != expected:
            raise FifoLedgerError("dispatch request order or identity changed")
        return index

    def attach_m2t(self, model_inputs: Any, m2t: Mapping[int, int]) -> None:
        index = self.dispatch_index(_dispatch_rows(model_inputs), id(model_inputs))
        if index is None:
            return
        self.m2t_by_forward[index] = dict(m2t)

    @property
    def forwards(self) -> tuple[ObservedForward, ...]:
        return tuple(
            ObservedForward(
                index=record.index,
                is_prefill=record.is_prefill,
                rows=record.rows,
                m2t=self.m2t_by_forward.get(record.index, {}),
                encoder_calls=record.encoder_calls,
                encoder_q=record.encoder_q,
                encoder_q_exact=record.encoder_q_exact,
            )
            for record in self.records
        )


# ----------------------------------------------------------------------
# hook 1b: the REAL model call (F and physical rows)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class DecoderStep:
    """What the model bridge reports for ONE real decoder execution.

    The bridge (model side) calls ``ModelForwardTap.report_decoder(...)`` from
    inside the adapter while the decoder is actually running.  ``decoder_rows``
    is the canvas the decoder executed, which is *not* the input row count: a
    prefill that only runs the encoder reports ``decoder_rows=0``.
    """

    phase: str
    decoder_rows: int
    encoder_rows: int = 0
    m2t: int | None = None
    # Per-request ownership of the decoder rows for this forward.  Without it a
    # batched wave cannot be attributed, and the FIFO side refuses rather than
    # splitting by prompt/suffix ratio.
    rows_by_seq: Mapping[int, int] | None = None


@dataclass
class ModelForwardRecord:
    index: int
    inputs_id: int
    is_decoding: bool
    physical_rows: int
    token_rows: int
    seq_length: list[int]
    processing_rows: int | None
    dispatch_rows: tuple | None = None

    @property
    def rows_agree(self) -> bool:
        return self.physical_rows == self.token_rows


class ModelForwardTap:
    """Wrap ``lmdeploy.pytorch.engine.model_agent.model_forward``.

    This is the only authority for F and physical rows.  One scheduler step can
    run several real forwards (``loop_count = prefill_interval`` while decoding
    and ``get_num_loops`` for DLLM), so counting input dispatches or maker calls
    would undercount.  The record is taken **after** the model call returns, from
    the very ``ModelInputs`` object the model consumed -- padding is never
    inferred on the CPU side.
    """

    def __init__(
        self,
        *,
        optimus_source: str | Path | None = None,
        controls: str | Path | None = None,
        verify_controller: Callable[..., Any] | None = None,
        require_controller: bool | None = None,
    ) -> None:
        # Controller provenance is checked against the modules that were really
        # imported, so it has to run in this process: once before the engine is
        # created and again at the first real decoder callback.
        self.optimus_source = (
            Path(optimus_source) if optimus_source is not None else None
        )
        self.controls = Path(controls) if controls is not None else None
        self.verify_controller = verify_controller
        self.require_controller = (
            self.optimus_source is not None
            if require_controller is None
            else bool(require_controller)
        )
        self.controller_check: dict[str, Any] | None = None
        # Verification is per call site: pre_engine and first_decoder each run
        # exactly once, and neither suppresses the other.
        self.controller_stages: dict[str, dict[str, Any]] = {}
        self._module: Any = None
        self._original: Callable[..., Any] | None = None
        self.records: list[ModelForwardRecord] = []
        self.index_by_inputs: dict[int, int] = {}
        self.decoder_by_forward: dict[int, DecoderStep] = {}
        self.forward_ns: dict[int, tuple[int, int]] = {}
        self.errors: list[str] = []
        self.model_calls = 0
        self._current_index: int | None = None
        self.encoder_only_forwards = 0

    def install(self, module: Any = None) -> None:
        if self._original is not None:
            raise NativeFifoUnavailable("model forward tap already installed")
        target = module
        if target is None:
            from lmdeploy.pytorch.engine import model_agent as target  # noqa: PLC0415
        original = getattr(target, "model_forward", None)
        if not callable(original):
            raise TapContractError("model_agent has no model_forward()")
        self._module = target
        self._original = original

        def tapped(model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            index = len(self.records)
            self._current_index = index
            started = time.monotonic_ns()
            try:
                output = original(model, inputs, *args, **kwargs)
            finally:
                self._current_index = None
            try:
                self._record(inputs, index, started, time.monotonic_ns())
            except Exception as exc:  # noqa: BLE001 - never break the engine
                self.errors.append(f"{type(exc).__name__}: {exc}")
            return output

        target.model_forward = tapped

    def uninstall(self) -> None:
        if self._module is not None and self._original is not None:
            self._module.model_forward = self._original
        self._module = None
        self._original = None

    def check_controller(self, stage: str) -> dict[str, Any]:
        """Verify the imported Optimus modules at one call site.

        ``pre_engine`` and ``first_decoder`` are independent: both must run, and
        either failure stops the run.
        """
        if stage in self.controller_stages:
            return self.controller_stages[stage]
        if not self.require_controller:
            record = {"status": "not_required", "stage": stage}
            self.controller_stages[stage] = record
            self._refresh_controller_view()
            return record
        if self.optimus_source is None:
            record = {"status": "missing_source", "stage": stage}
            self.controller_stages[stage] = record
            self._refresh_controller_view()
            raise NativeFifoUnavailable(
                "controller verification requires an explicit Optimus source "
                "(--optimus-source or OPTIMUS_SOURCE); refusing to run unverified"
            )
        verify = self.verify_controller
        if verify is None:
            try:
                from optimus_row_check import verify_loaded_controller as verify  # noqa: PLC0415
            except Exception as exc:  # noqa: BLE001
                record = {
                    "status": "verifier_unavailable",
                    "stage": stage,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                self.controller_stages[stage] = record
                self._refresh_controller_view()
                raise NativeFifoUnavailable(
                    f"optimus_row_check.verify_loaded_controller unavailable: {exc}"
                ) from exc
        try:
            modules = verify(self.optimus_source, self.controls)
        except Exception as exc:  # noqa: BLE001 - fail closed
            record = {
                "status": "failed",
                "stage": stage,
                "source": str(self.optimus_source),
                "controls": str(self.controls) if self.controls else None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            self.controller_stages[stage] = record
            self._refresh_controller_view()
            raise NativeFifoUnavailable(
                f"controller verification failed ({stage}): {exc}"
            ) from exc
        record = {
            "status": "ok",
            "stage": stage,
            "source": str(self.optimus_source),
            "controls": str(self.controls) if self.controls else None,
            "modules": modules,
        }
        self.controller_stages[stage] = record
        self._refresh_controller_view()
        return record

    def _refresh_controller_view(self) -> None:
        statuses = [record["status"] for record in self.controller_stages.values()]
        if any(status == "failed" for status in statuses):
            overall = "failed"
        elif any(status == "missing_source" for status in statuses):
            overall = "missing_source"
        elif any(status == "verifier_unavailable" for status in statuses):
            overall = "verifier_unavailable"
        elif all(status == "not_required" for status in statuses):
            overall = "not_required"
        else:
            overall = "ok"
        self.controller_check = {
            "status": overall,
            "stages": dict(self.controller_stages),
        }

    def report_decoder(self, step: DecoderStep) -> None:
        """Bridge entry point: one call per real decoder execution."""
        # First real decoder callback: re-verify the loaded controller here, not
        # only at engine construction.
        self.check_controller("first_decoder")
        index = self._current_index
        if index is None:
            raise TapContractError(
                "decoder reported outside a real model forward; the bridge must "
                "call report_decoder from inside the adapter forward"
            )
        if index in self.decoder_by_forward:
            raise TapContractError(
                f"forward {index} reported the decoder twice; one report per "
                "forward"
            )
        self.decoder_by_forward[index] = step

    def _record(self, inputs: Any, index: int, started: int, ended: int) -> None:
        seq_length = getattr(inputs, "seq_length", None)
        if seq_length is None:
            raise TapContractError("ModelInputs has no seq_length at the model call")
        lengths = _tolist(seq_length)
        input_ids = getattr(inputs, "input_ids", None)
        if input_ids is not None and hasattr(input_ids, "numel"):
            token_rows = int(input_ids.numel())
        else:
            token_rows = sum(lengths)
        processing = getattr(inputs, "processing_q_lens", None)
        record = ModelForwardRecord(
            index=index,
            inputs_id=id(inputs),
            is_decoding=bool(getattr(inputs, "is_decoding", True)),
            physical_rows=sum(lengths),
            token_rows=token_rows,
            seq_length=lengths,
            processing_rows=(sum(_tolist(processing)) if processing is not None else None),
            dispatch_rows=_dispatch_rows(inputs),
        )
        if not record.rows_agree:
            self.errors.append(
                f"forward {record.index}: sum(seq_length)={record.physical_rows} != "
                f"input_ids.numel()={record.token_rows}"
            )
        self.model_calls += 1
        self.records.append(record)
        self.index_by_inputs[id(inputs)] = record.index
        self.forward_ns[record.index] = (started, ended)
        if record.index not in self.decoder_by_forward:
            self.encoder_only_forwards += 1

    @property
    def forwards(self) -> tuple[ModelForwardRecord, ...]:
        return tuple(self.records)


# ----------------------------------------------------------------------
# hook 2: M2T from the native per-sequence mask transition
# ----------------------------------------------------------------------
class DllmUnmaskTap:
    """Wrap ``DLLMSequenceStrategy.update_running`` and diff the masks.

    ``update_running`` runs once per physical forward and receives the very
    ``ModelInputs`` object the batch tap recorded, so the two observations are
    joined on object identity.
    """

    def __init__(self, batch_tap: ModelBatchTap) -> None:
        self.batch_tap = batch_tap
        self._owner: Any = None
        self._original: Callable[..., Any] | None = None
        self.errors: list[str] = []
        self.forward_steps = 0
        self.prefill_steps = 0
        self.prompt_only_steps = 0

    def install(self, strategy: Any) -> None:
        if self._original is not None:
            raise NativeFifoUnavailable("unmask tap already installed")
        if not hasattr(strategy, "__dict__"):
            raise NativeFifoUnavailable("DLLM strategy has no __dict__")
        original = getattr(strategy, "update_running", None)
        if not callable(original):
            raise TapContractError("DLLM strategy has no update_running()")
        self._original = original
        self._owner = strategy

        def tapped(running: Any, batched_outputs: Any, model_inputs: Any) -> Any:
            # The native aligned mask is what the model actually accepted for
            # this forward: ``batched_outputs.extra_outputs.dllm_mask`` is
            # reshaped to (batch, rows) inside update_running.  Comparing it
            # with the PRIOR per-sequence window avoids ever mixing a
            # post-rollover mask into the comparison.
            prior: dict[int, list[int]] = {}
            for seq in running:
                seq_id = _as_int(getattr(seq, "seq_id", None))
                mask = self._mask_list(seq)
                if seq_id is not None and mask is not None:
                    prior[seq_id] = mask
            accepted_rows = self._aligned_rows(batched_outputs, len(running))
            result = original(running, batched_outputs, model_inputs)
            self.forward_steps += 1
            if not decoding_phase(model_inputs):
                self.prefill_steps += 1
            try:
                deltas: dict[int, int] = {}
                for position, seq in enumerate(running):
                    seq_id = _as_int(getattr(seq, "seq_id", None))
                    previous = prior.get(seq_id)
                    accepted = accepted_rows[position] if position < len(accepted_rows) else None
                    if previous is None or accepted is None:
                        continue
                    if len(previous) != len(accepted):
                        self.errors.append(
                            f"seq {seq_id}: prior mask {len(previous)} rows != "
                            f"accepted mask {len(accepted)} rows"
                        )
                        continue
                    # prior MASKED -> accepted token.  True prompt is already
                    # non-MASKED before the step and rollover never re-masks
                    # into this direction, so both stay out.
                    deltas[seq_id] = sum(
                        1
                        for old, new in zip(previous, accepted)
                        if old == DLLM_MASKED and new != DLLM_MASKED
                    )
                if not decoding_phase(model_inputs) and not any(deltas.values()):
                    self.prompt_only_steps += 1
                self.batch_tap.attach_m2t(model_inputs, deltas)
            except Exception as exc:  # noqa: BLE001 - observation only
                self.errors.append(f"{type(exc).__name__}: {exc}")
            return result

        strategy.update_running = tapped

    def uninstall(self) -> None:
        if self._owner is not None and self._original is not None:
            self._owner.update_running = self._original
        self._owner = None
        self._original = None

    @staticmethod
    def _aligned_rows(batched_outputs: Any, batch: int) -> list[list[int]]:
        extra = getattr(batched_outputs, "extra_outputs", None)
        mask = getattr(extra, "dllm_mask", None) if extra is not None else None
        if mask is None:
            return []
        if hasattr(mask, "view") and hasattr(mask, "numel"):
            mask = mask.view(batch, -1)
        rows = []
        for row in mask:
            values = row.tolist() if hasattr(row, "tolist") else list(row)
            rows.append([int(v) for v in values])
        return rows

    @staticmethod
    def _mask_list(seq: Any) -> list[int] | None:
        getter = getattr(seq, "get_dllm_mask_for_iteration", None)
        if not callable(getter):
            return None
        try:
            mask = getter()
        except Exception:  # noqa: BLE001 - fall back to "unknown"
            return None
        if mask is None:
            return None
        return [int(v) for v in mask]


# ----------------------------------------------------------------------
# hook 3: scheduler admission reconciliation only
# ----------------------------------------------------------------------
class AdmissionTap:
    """Record which sessions the scheduler admitted.  Never counts forwards."""

    def __init__(self) -> None:
        self._owner: Any = None
        self._original: Callable[..., Any] | None = None
        self.calls: list[list[tuple[int, int]]] = []
        self.errors: list[str] = []

    def install(self, scheduler: Any) -> None:
        if self._original is not None:
            raise NativeFifoUnavailable("admission tap already installed")
        if not hasattr(scheduler, "__dict__"):
            raise NativeFifoUnavailable("scheduler has no __dict__")
        original = getattr(scheduler, "schedule", None)
        if not callable(original):
            raise TapContractError("scheduler has no schedule()")
        self._original = original
        self._owner = scheduler

        def tapped(*args: Any, **kwargs: Any) -> Any:
            output = original(*args, **kwargs)
            try:
                running = getattr(output, "running", None) or []
                self.calls.append(
                    [
                        (
                            _as_int(getattr(seq, "seq_id", None)) or 0,
                            _as_int(getattr(seq, "session_id", None)) or 0,
                        )
                        for seq in running
                    ]
                )
            except Exception as exc:  # noqa: BLE001
                self.errors.append(f"{type(exc).__name__}: {exc}")
            return output

        scheduler.schedule = tapped

    def uninstall(self) -> None:
        if self._owner is not None and self._original is not None:
            self._owner.schedule = self._original
        self._owner = None
        self._original = None

    @property
    def admitted_sessions(self) -> set[int]:
        return {session for call in self.calls for _, session in call}


# ----------------------------------------------------------------------
# serving plan (FIFO admission, not model selection)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class PlannedRequest:
    rid: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    seed: int | None = None


@dataclass
class PhaseWindow:
    """One timed measurement window (warmup or measurement)."""

    name: str
    seeds: dict[int, int] = field(default_factory=dict)
    started_ns: int | None = None
    ended_ns: int | None = None
    decoder_forwards: int = 0
    decoder_rows: int = 0
    encoder_forwards: int = 0
    encoder_rows: int = 0
    m2t_total: int = 0
    forward_indices: list[int] = field(default_factory=list)

    def close(self, ended_ns: int) -> None:
        self.ended_ns = ended_ns

    @property
    def wall_seconds(self) -> float | None:
        if self.started_ns is None or self.ended_ns is None:
            return None
        return (self.ended_ns - self.started_ns) / 1e9

    def snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.name,
            "started_ns": self.started_ns,
            "ended_ns": self.ended_ns,
            "wall_seconds": self.wall_seconds,
            "decoder_forwards": self.decoder_forwards,
            "decoder_rows": self.decoder_rows,
            "encoder_forwards": self.encoder_forwards,
            "encoder_rows": self.encoder_rows,
            "m2t_total": self.m2t_total,
            "seeds": dict(sorted(self.seeds.items())),
            "forwards": len(self.forward_indices),
        }


@dataclass
class Admission:
    plan: PlannedRequest
    session_id: int
    admit_index: int
    finished: bool = False
    output_len: int = 0
    error: str | None = None
    finish_forward_count: int | None = None
    arrival_ns: int | None = None
    first_token_ns: int | None = None
    finish_ns: int | None = None
    output_ids: list[int] = field(default_factory=list)
    raw_output_ids: list[int] = field(default_factory=list)
    special_filtered: bool = False
    cap_exact: bool = True
    delivery_audit: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    stream_semantics: str | None = None
    cap_hit: bool = False


def accumulate_stream(
    chunks: Sequence[Sequence[int]], *, mode: str = "incremental"
) -> list[int]:
    """Join stream chunks under a fixed, documented semantic.

    ``EngineInstance.async_stream_infer`` yields ``token_ids[output_offset:]``
    (engine_instance.py 184-190/198), i.e. deltas, so the production entry pins
    ``mode="incremental"``.  A heuristic on the payload is not used: two deltas
    whose text happens to repeat a prefix would be misread as cumulative.
    """
    if mode not in ("incremental", "cumulative"):
        raise TapContractError(f"unknown stream mode {mode!r}")
    acc: list[int] = []
    for chunk in chunks:
        values = [int(t) for t in chunk]
        if not values:
            continue
        if mode == "incremental":
            acc.extend(values)
            continue
        if values[: len(acc)] != acc:
            raise TapContractError("cumulative stream is not a prefix extension")
        acc = values
    return acc
    mode = "incremental"
    acc = first
    for chunk in seen[1:]:
        acc = acc + chunk
    return acc, mode


def plan_from_contract(contract: Any) -> list[PlannedRequest]:
    requests = getattr(contract, "measurement_requests", None)
    if requests is None:
        raise FifoLedgerError("contract has no measurement_requests")
    return [
        PlannedRequest(
            rid=str(request.rid),
            input_ids=tuple(int(t) for t in request.input_ids),
            max_new_tokens=int(request.max_new_tokens),
            seed=getattr(request, "seed", None),
        )
        for request in requests
    ]


# ----------------------------------------------------------------------
# runner
# ----------------------------------------------------------------------
class NativeOptimusFifoRunner:
    def __init__(
        self,
        instance: Any,
        plan: Sequence[PlannedRequest],
        *,
        batch_size: int,
        inputs_maker: Any = None,
        model_agent_module: Any = None,
        strategy: Any = None,
        scheduler: Any = None,
        batch_tap: ModelBatchTap | None = None,
        forward_tap: ModelForwardTap | None = None,
        optimus_source: str | Path | None = None,
        controls: str | Path | None = None,
        unmask_tap: DllmUnmaskTap | None = None,
        admission_tap: AdmissionTap | None = None,
        gen_config_factory: Callable[[PlannedRequest], Any] | None = None,
        session_id_base: int = 1,
        budget_mount: ChunkedBudgetMount | None = None,
        special_ids: Sequence[int] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.instance = instance
        self.plan = list(plan)
        self.batch_size = int(batch_size)
        self.inputs_maker = inputs_maker
        self.model_agent_module = model_agent_module
        self.strategy = strategy
        self.scheduler = scheduler
        self.batch_tap = batch_tap or ModelBatchTap()
        self.forward_tap = forward_tap or ModelForwardTap(
            optimus_source=optimus_source, controls=controls
        )
        self.unmask_tap = unmask_tap or DllmUnmaskTap(self.batch_tap)
        self.admission_tap = admission_tap or AdmissionTap()
        self.gen_config_factory = gen_config_factory
        self.special_ids = tuple(int(t) for t in (special_ids or ()))
        self.session_id_base = session_id_base
        self.budget_mount = budget_mount

        self._pending: deque[PlannedRequest] = deque(self.plan)
        self._admissions: dict[int, Admission] = {}
        self.admit_order: list[str] = []
        self.finish_order: list[str] = []
        self.client_dispatches: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.phase_windows: list[PhaseWindow] = []
        self.run_started_ns: int | None = None
        self.run_finished_ns: int | None = None
        self.current_phase: str | None = None
        self._phase_start_index = 0

    # -- phases -------------------------------------------------------
    def begin_phase(self, name: str) -> PhaseWindow:
        """Open a timed window and bind each request's seed for this phase."""
        window = PhaseWindow(
            name=name,
            started_ns=time.monotonic_ns(),
            seeds={
                plan.rid: plan.seed
                for plan in self.plan
                if plan.seed is not None
            },
        )
        self.phase_windows.append(window)
        self.current_phase = name
        self._phase_start_index = len(self.forward_tap.records)
        return window

    def end_phase(self) -> dict[str, Any]:
        """Close the window and aggregate what the decoder really executed."""
        if not self.phase_windows:
            raise FifoLedgerError("end_phase() without begin_phase()")
        window = self.phase_windows[-1]
        for forward in self.forward_tap.forwards[self._phase_start_index:]:
            step = self.forward_tap.decoder_by_forward.get(forward.index)
            window.forward_indices.append(forward.index)
            if step is None:
                continue                      # encoder-only: no decoder F
            window.decoder_forwards += 1
            window.decoder_rows += int(step.decoder_rows)
            if step.encoder_rows:
                window.encoder_forwards += 1
                window.encoder_rows += int(step.encoder_rows)
            if step.m2t is not None:
                window.m2t_total += int(step.m2t)
            else:
                # bridge did not supply it; use the aligned-mask delta recorded
                # for this forward
                batch_index = self.batch_tap.dispatch_index(forward.dispatch_rows, forward.inputs_id)
                if batch_index is not None:
                    window.m2t_total += sum(
                        self.batch_tap.m2t_by_forward.get(batch_index, {}).values()
                    )
        # Stop the clock at the last real completion (or the end of the run
        # loop), never after the offline snapshot/reconcile work.
        finished = self.run_finished_ns or time.monotonic_ns()
        completions = [
            admission.finish_ns
            for admission in self._admissions.values()
            if admission.finish_ns is not None
        ]
        if completions:
            finished = min(finished, max(completions))
        if window.started_ns is None and self.run_started_ns is not None:
            window.started_ns = self.run_started_ns
        window.close(finished)
        self.current_phase = None
        return window.snapshot()

    def reset_counters(self) -> None:
        """Zero every observation and timing counter (used between phases)."""
        self.batch_tap.records.clear()
        self.batch_tap.index_by_inputs.clear()
        self.batch_tap.m2t_by_forward.clear()
        self.batch_tap.pending_after.clear()
        self.batch_tap.identity_rows = 0
        self.batch_tap.identity_mismatches.clear()
        self.forward_tap.records.clear()
        self.forward_tap.index_by_inputs.clear()
        self.forward_tap.decoder_by_forward.clear()
        self.forward_tap.forward_ns.clear()
        self.forward_tap.model_calls = 0
        self.forward_tap.encoder_only_forwards = 0
        self.admission_tap.calls.clear()
        self.unmask_tap.forward_steps = 0
        self.unmask_tap.prefill_steps = 0
        self.unmask_tap.prompt_only_steps = 0
        self._phase_start_index = 0

    # -- helpers ------------------------------------------------------
    def _pending_count(self) -> int:
        return len(self._pending)

    def _gen_config(self, plan: PlannedRequest) -> Any:
        if self.gen_config_factory is not None:
            return self.gen_config_factory(plan)
        from lmdeploy.messages import GenerationConfig

        kwargs = {"max_new_tokens": plan.max_new_tokens, "temperature": 0.0}
        if plan.seed is not None:
            kwargs["random_seed"] = int(plan.seed)
        return GenerationConfig(**kwargs)

    async def _run_one(self, admission: Admission) -> None:
        chunks: list[list[int]] = []
        try:
            async for output in self.instance.async_stream_infer(
                session_id=admission.session_id,
                input_ids=list(admission.plan.input_ids),
                gen_config=self._gen_config(admission.plan),
            ):
                status = getattr(output, "status", None)
                name = getattr(status, "name", str(status))
                tokens = list(getattr(output, "token_ids", ()) or ())
                if name == "SUCCESS":
                    chunks.append(tokens)
                    if tokens and admission.first_token_ns is None:
                        admission.first_token_ns = time.monotonic_ns()
                    continue
                if name == "FINISH":
                    chunks.append(tokens)
                    admission.finish_reason = "eos"
                    break
                if name == "CANCEL":
                    raise NativeFifoUnavailable(
                        f"request {admission.plan.rid} was cancelled"
                    )
                raise NativeFifoUnavailable(
                    f"request {admission.plan.rid} failed with {name}"
                )
            if admission.finish_reason != "eos":
                # A stream that never delivered FINISH is broken, not a length
                # stop; refuse instead of archiving a fake truncation.
                raise NativeFifoUnavailable(
                    f"request {admission.plan.rid} ended without FINISH"
                )
            raw = accumulate_stream(chunks, mode="incremental")
            admission.raw_output_ids = raw
            specials = set(self.special_ids or ())
            delivered = [t for t in raw if t not in specials]
            admission.output_ids = delivered
            admission.stream_semantics = "incremental"
            admission.special_filtered = bool(specials)
            admission.output_len = len(delivered)
            cap = int(admission.plan.max_new_tokens)
            if len(raw) >= cap:
                admission.finish_reason = "length"
                admission.cap_hit = True
            else:
                admission.finish_reason = "eos"
            admission.delivery_audit = audit_delivery(raw, delivered, specials)
            if not admission.delivery_audit["delivered_matches_filter"]:
                raise NativeFifoUnavailable(
                    f"request {admission.plan.rid}: delivered ids do not match the "
                    "special-id filter over the raw stream"
                )
            # The frozen reference caps at max_new_tokens with no exceptions, so
            # the only validated length basis is an exact hit.
            admission.cap_exact = (
                len(raw) == cap if admission.finish_reason == "length" else True
            )
            finish = getattr(self, "finish_native_session", None)
            if finish is not None:
                await finish(admission.session_id)
            admission.finished = True
        except Exception as exc:  # noqa: BLE001
            admission.error = f"{type(exc).__name__}: {exc}"
            self.errors.append(f"{admission.plan.rid}: {admission.error}")
        finally:
            admission.finish_ns = time.monotonic_ns()
            admission.finish_forward_count = len(self.forward_tap.records)
            self.finish_order.append(admission.plan.rid)

    def verify_before_engine(self) -> dict[str, Any]:
        """Call before the engine is created; failures stop the run."""
        return self.forward_tap.check_controller("pre_engine")

    async def run(self) -> dict[str, Any]:
        installed: list[Any] = []
        try:
            if self.inputs_maker is not None:
                self.batch_tap.install(self.inputs_maker)
                self.batch_tap.bind_pending(self._pending_count)
                installed.append(self.batch_tap)
            if self.model_agent_module is not None:
                self.forward_tap.install(self.model_agent_module)
                installed.append(self.forward_tap)
            if self.strategy is not None:
                self.unmask_tap.install(self.strategy)
                installed.append(self.unmask_tap)
            if self.scheduler is not None:
                self.admission_tap.install(self.scheduler)
                installed.append(self.admission_tap)

            self.run_started_ns = time.monotonic_ns()
            active: dict[asyncio.Task[None], Admission] = {}
            while self._pending or active:
                first = len(self.admit_order)
                while self._pending and len(active) < self.batch_size:
                    plan = self._pending.popleft()
                    session_id = self.session_id_base + len(self.admit_order)
                    admission = Admission(
                        plan=plan,
                        session_id=session_id,
                        admit_index=len(self.admit_order),
                        arrival_ns=time.monotonic_ns(),
                    )
                    self._admissions[session_id] = admission
                    self.admit_order.append(plan.rid)
                    active[asyncio.create_task(self._run_one(admission))] = admission
                if not active:
                    break
                done, _ = await asyncio.wait(
                    active.keys(), return_when=asyncio.FIRST_COMPLETED
                )
                finished = [active.pop(task).plan.rid for task in done]
                self.client_dispatches.append(dict(
                    admitted=self.admit_order[first:], completed=finished,
                    pending=len(self._pending), active_before_wait=len(active) + len(done)))
            self.run_finished_ns = time.monotonic_ns()
        finally:
            for tap in reversed(installed):
                try:
                    tap.uninstall()
                except Exception:  # noqa: BLE001
                    pass
        return self.snapshot()

    # -- ledger -------------------------------------------------------
    def _rid_by_session(self) -> dict[int, str]:
        return {
            session_id: admission.plan.rid
            for session_id, admission in self._admissions.items()
        }

    def build_waves(self) -> list[dict[str, Any]]:
        """One wave per REAL decoder execution (encoder-only forwards excluded).

        The decoder row count comes from the bridge's ``DecoderStep``, never
        from the input rows: a prefill that only runs the encoder contributes
        no decoder wave at all.
        """
        rid_by_session = self._rid_by_session()
        waves: list[dict[str, Any]] = []
        for forward in self.forward_tap.forwards:
            step = self.forward_tap.decoder_by_forward.get(forward.index)
            if step is None or int(step.decoder_rows) <= 0:
                # No decoder execution: encoder-only prefill.  A zero-row
                # report is treated the same as no report so a defensive
                # bridge cannot create a phantom decoder forward.
                continue
            batch_index = self.batch_tap.dispatch_index(forward.dispatch_rows, forward.inputs_id)
            if batch_index is None:
                raise FifoLedgerError(
                    f"decoder forward {forward.index} has no matching batch entry; "
                    "identity cannot be attributed"
                )
            batch = self.batch_tap.records[batch_index]
            groups = []
            for row in batch.rows:
                rid = rid_by_session.get(row.session_id)
                if rid is None:
                    raise FifoLedgerError(
                        f"forward {forward.index} references unknown session "
                        f"{row.session_id}"
                    )
                groups.append(
                    {
                        "rid": rid,
                        "q": None,             # filled below from the decoder split
                        "useful_q": row.useful_q,
                        "padded_q": 0,
                        "m2t": self.batch_tap.m2t_by_forward.get(batch_index, {}).get(row.seq_id),
                        "seq_id": row.seq_id,
                    }
                )
            decoder_rows = int(step.decoder_rows)
            ownership = getattr(step, "rows_by_seq", None)
            if ownership is not None:
                missing = [row.seq_id for row in batch.rows if row.seq_id not in ownership]
                if missing:
                    raise FifoLedgerError(
                        f"forward {forward.index}: decoder ownership missing for "
                        f"seq {missing}"
                    )
                if sum(int(ownership[row.seq_id]) for row in batch.rows) != decoder_rows:
                    raise FifoLedgerError(
                        f"forward {forward.index}: ownership sums to "
                        f"{sum(int(ownership[r.seq_id]) for r in batch.rows)} but the "
                        f"decoder ran {decoder_rows} rows"
                    )
                for group, row in zip(groups, batch.rows):
                    group["q"] = int(ownership[row.seq_id])
                    group["q_source"] = "decoder_ownership"
            elif len(batch.rows) == 1:
                groups[0]["q"] = decoder_rows
                groups[0]["q_source"] = "single_request_wave"
            else:
                # Splitting by prompt/suffix ratio is not the real per-request
                # decoder Q, so we refuse instead of inventing one.
                raise FifoLedgerError(
                    f"forward {forward.index}: {len(batch.rows)} requests share "
                    f"{decoder_rows} decoder rows with no per-request ownership; "
                    "the bridge must report rows_by_seq"
                )
            for group in groups:
                group["padded_q"] = max(0, int(group["q"]) - group["useful_q"])
            pending_after = (
                self.batch_tap.pending_after[batch_index]
                if batch_index < len(self.batch_tap.pending_after)
                else 0
            )
            waves.append(
                {
                    "groups": groups,
                    "active": len(groups),
                    "physical_forward": 1,
                    "q": decoder_rows,
                    "useful_q": min(sum(g["useful_q"] for g in groups), decoder_rows),
                    "padded_q": max(0, decoder_rows - sum(g["useful_q"] for g in groups)),
                    "m2t": (
                        step.m2t
                        if step.m2t is not None
                        else (
                            None
                            if any(g["m2t"] is None for g in groups)
                            else sum(int(g["m2t"]) for g in groups)
                        )
                    ),
                    "m2t_source": "bridge" if step.m2t is not None else "aligned_mask",
                    "encoder_calls": 1 if step.encoder_rows else 0,
                    "encoder_q": int(step.encoder_rows),
                    "encoder_q_exact": bool(step.encoder_rows) or not batch.is_prefill,
                    "decoder_q": decoder_rows,
                    "work_remaining_after": int(pending_after),
                    "is_prefill": step.phase == "prefill",
                    "input_rows": forward.physical_rows,
                    "token_rows": forward.token_rows,
                    "rows_agree": forward.rows_agree,
                }
            )
        return waves

    def reconcile(self, waves: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Check identity, admission order and EOS against the native evidence."""
        problems: list[str] = []
        rid_by_session = self._rid_by_session()

        seen_sessions = {
            group_session
            for wave in waves
            for group_session in [
                self._session_of(group, rid_by_session) for group in wave["groups"]
            ]
        }
        admitted = self.admission_tap.admitted_sessions
        if admitted:
            unknown = seen_sessions - admitted
            if unknown:
                problems.append(f"forwards reference unadmitted sessions {sorted(unknown)}")
            unused = admitted - set(rid_by_session)
            if unused:
                problems.append(f"scheduler admitted unknown sessions {sorted(unused)}")

        # FIFO order of first appearance.
        first_seen: list[str] = []
        for wave in waves:
            for group in wave["groups"]:
                if group["rid"] not in first_seen:
                    first_seen.append(group["rid"])
        problems.extend(self._admission_order_problems(first_seen))

        missing = [rid for rid in self.admit_order if rid not in first_seen]
        if missing:
            problems.append(f"admitted but never ran: {missing[:8]}")

        # EOS: a finished request must not appear in a forward recorded after
        # its stream ended.  ``finish_forward_count`` is the forward count at
        # the moment its FINISH was observed.
        for session_id, admission in self._admissions.items():
            if not admission.finished or admission.finish_forward_count is None:
                continue
            rid = admission.plan.rid
            for index, wave in enumerate(waves):
                if index < admission.finish_forward_count:
                    continue
                if any(group["rid"] == rid for group in wave["groups"]):
                    problems.append(
                        f"{rid} still scheduled in forward {index} after EOS at "
                        f"{admission.finish_forward_count}"
                    )
                    break

        if self.batch_tap.identity_mismatches:
            problems.append(
                "model_metas identity disagrees with scheduler messages on "
                f"{len(self.batch_tap.identity_mismatches)} row(s)"
            )

        return {"ok": not problems, "problems": problems}

    def _admission_order_problems(self, first_seen):
        if first_seen != self.admit_order[: len(first_seen)]:
            return [f"first-appearance order {first_seen[:8]} != admission order "
                    f"{self.admit_order[:8]}"]
        return []

    @staticmethod
    def _session_of(group: Mapping[str, Any], rid_by_session: Mapping[int, str]) -> int:
        for session_id, rid in rid_by_session.items():
            if rid == group["rid"]:
                return session_id
        return -1

    def snapshot(self) -> dict[str, Any]:
        waves = self.build_waves()
        reconciliation = self.reconcile(waves)
        m2t_complete = all(
            group["m2t"] is not None for wave in waves for group in wave["groups"]
        )
        return {
            "schema": LEDGER_SCHEMA,
            "native_commit": NATIVE_COMMIT,
            "batch_size": self.batch_size,
            "planned": [plan.rid for plan in self.plan],
            "admitted": list(self.admit_order),
            "client_dispatches": self.client_dispatches,
            "finished": list(self.finish_order),
            "fifo_admission_ok": list(self.admit_order)
            == [plan.rid for plan in self.plan],
            "waves": waves,
            "physical_forwards": len(waves),
            "model_calls": self.forward_tap.model_calls,
            "encoder_only_forwards": (
                self.forward_tap.model_calls - len(waves)
            ),
            "phase_windows": [w.snapshot() for w in self.phase_windows],
            "physical_q_total": sum(wave["q"] for wave in waves),
            "useful_q_total": sum(wave["useful_q"] for wave in waves),
            "padding_q_total": sum(wave["padded_q"] for wave in waves),
            "hooks": {
                "f_and_q": "model_agent.model_forward, recorded AFTER the real model "
                           "call (one scheduler step may run several forwards)",
                "m2t": "DLLMSequenceStrategy.update_running mask transition",
                "admission": "Scheduler.schedule (reconciliation only)",
                "batch_tap_errors": list(self.batch_tap.errors),
                "forward_tap_errors": list(self.forward_tap.errors),
                "controller_check": self.forward_tap.controller_check,
                "unmask_steps": self.unmask_tap.forward_steps,
                "prefill_steps_observed": self.unmask_tap.prefill_steps,
                "prompt_only_steps": self.unmask_tap.prompt_only_steps,
                "prefill_geometry": (
                    "supplied" if self.batch_tap.prefill_geometry is not None else "absent"
                ),
                "unmask_errors": list(self.unmask_tap.errors),
                "admission_errors": list(self.admission_tap.errors),
                "schedule_calls": len(self.admission_tap.calls),
                "identity": {
                    "source": "scheduler messages (authoritative); "
                              "model_metas cross-checked, never written",
                    "meta_keys": list(self.batch_tap.identity_keys),
                    "meta_container": self.batch_tap.identity_container,
                    "rows_with_meta_identity": self.batch_tap.identity_rows,
                    "mismatches": [
                        {
                            "row": row,
                            "model_metas": list(declared),
                            "messages": list(actual),
                        }
                        for row, declared, actual in self.batch_tap.identity_mismatches[:8]
                    ],
                },
                "chunk_budget": (
                    self.budget_mount.snapshot()
                    if self.budget_mount is not None
                    else {"mounted": False, "note": "no budget mount attached"}
                ),
            },
            "reconciliation": reconciliation,
            "m2t_complete": m2t_complete,
            "open_conditions": _open_conditions(
                m2t_complete,
                reconciliation,
                self.errors,
                encoder_q_inexact=any(
                    not forward.encoder_q_exact
                    for forward in self.batch_tap.forwards
                ),
            ),
            "requests": self.delivery_rows(),
            "runner_errors": list(self.errors),
            "gpu_started": True,
        }

    def delivery_rows(self) -> list[dict[str, Any]]:
        """Per-request delivery ledger in the contract's request-row shape."""
        q_by_rid: dict[str, int] = {}
        m2t_by_rid: dict[str, int] = {}
        forwards_by_rid: dict[str, int] = {}
        enc_calls: dict[str, int] = {}
        enc_q: dict[str, int] = {}
        for wave in self.build_waves():
            for position, group in enumerate(wave["groups"]):
                rid = group["rid"]
                forwards_by_rid[rid] = forwards_by_rid.get(rid, 0) + 1
                q_by_rid[rid] = q_by_rid.get(rid, 0) + int(group["q"])
                if group["m2t"] is not None:
                    m2t_by_rid[rid] = m2t_by_rid.get(rid, 0) + int(group["m2t"])
                if position == 0:
                    # Encoder work belongs to the forward, not to each row; the
                    # contract compares wave and request encoder *totals*, so it
                    # is attributed to the first owner of the wave exactly once.
                    enc_calls[rid] = enc_calls.get(rid, 0) + int(wave["encoder_calls"])
                    enc_q[rid] = enc_q.get(rid, 0) + int(wave["encoder_q"])
        rows = []
        for session_id, admission in sorted(self._admissions.items()):
            if admission.arrival_ns is None:
                continue
            rows.append(
                {
                    "rid": admission.plan.rid,
                    "session_id": session_id,
                    "phase": self.current_phase,
                    "arrival_ns": admission.arrival_ns,
                    "first_token_ns": admission.first_token_ns,
                    "finish_ns": admission.finish_ns,
                    "latency_seconds": (
                        (admission.finish_ns - admission.arrival_ns) / 1e9
                        if admission.finish_ns
                        else None
                    ),
                    "output_tokens": len(admission.output_ids),
                    "output_ids": list(admission.output_ids),
                    "raw_output_tokens": len(admission.raw_output_ids),
                    "raw_output_ids": list(admission.raw_output_ids),
                    "special_filtered": admission.special_filtered,
                    "cap_exact": admission.cap_exact,
                    "delivery_audit": dict(admission.delivery_audit),
                    "finish_reason": admission.finish_reason,
                    "cap_hit": admission.cap_hit,
                    "stream_semantics": admission.stream_semantics,
                    "decoder_forwards": forwards_by_rid.get(admission.plan.rid, 0),
                    "decoder_q": q_by_rid.get(admission.plan.rid, 0),
                    "m2t": m2t_by_rid.get(admission.plan.rid, 0),
                    "encoder_calls": enc_calls.get(admission.plan.rid, 0),
                    "encoder_q": enc_q.get(admission.plan.rid, 0),
                    "error": admission.error,
                }
            )
        return rows

    def phase_receipt(self, name: str = "warmup") -> dict[str, Any]:
        return {
            "status": "complete" if not self.errors else "failed",
            "separate": True,
            "phase": name,
            "rids": list(self.admit_order),
            "oom": False,
            "requests": len(self.admit_order),
        }

    def to_contract_result(
        self,
        *,
        contract_sha256: str,
        warmup: Mapping[str, Any],
        requests: Sequence[Mapping[str, Any]],
        allow_incomplete_m2t: bool = False,
    ) -> dict[str, Any]:
        snapshot = self.snapshot()
        if not snapshot["m2t_complete"] and not allow_incomplete_m2t:
            raise FifoLedgerError(
                "m2t is missing for at least one group; supply the DLLM unmask "
                "hook or pass allow_incomplete_m2t=True for a non-summarisable "
                "ledger."
            )
        if self.errors:
            raise FifoLedgerError(f"runner recorded errors: {self.errors[:3]}")
        if not snapshot["reconciliation"]["ok"]:
            raise FifoLedgerError(
                f"native reconciliation failed: {snapshot['reconciliation']['problems']}"
            )
        return {
            "status": "complete",
            "batch_size": self.batch_size,
            "contract_sha256": contract_sha256,
            "warmup": dict(warmup),
            "waves": snapshot["waves"],
            "requests": list(requests),
            "native_ledger": snapshot,
        }


def _open_conditions(
    m2t_complete: bool,
    reconciliation: Mapping[str, Any],
    errors: Sequence[str],
    encoder_q_inexact: bool = False,
) -> list[str]:
    conditions: list[str] = []
    if not m2t_complete:
        conditions.append(
            "m2t_incomplete: the DLLM unmask hook saw no mask transition for at "
            "least one group"
        )
    if not reconciliation.get("ok"):
        conditions.append(f"reconciliation_failed: {reconciliation.get('problems')}")
    if encoder_q_inexact:
        conditions.append(
            "encoder_q_inexact: a prefill forward ran without the native "
            "prefill geometry helper, so its encoder/decoder split is an upper "
            "bound (encoder_q == physical_q, decoder_q unknown)"
        )
    if errors:
        conditions.append(f"runner_errors: {len(errors)}")
    return conditions


# ----------------------------------------------------------------------
# native chunk budget: mount the caller-owned scheduler (never rewrite it)
# ----------------------------------------------------------------------
def chunked_decode_overrides(block_length: int = 256, chunk_size: int = 256) -> dict:
    """PytorchEngineConfig flags that make the native scheduler path active.

    ``PytorchEngineConfig.__post_init__`` asserts
    ``chunked_decode requires --dllm-enable-delayed-cache``, so the delayed
    cache flag belongs here, not only in the wider DLLM block.
    """
    return {
        "dllm_enable_delayed_cache": True,
        "dllm_chunked_decode_enabled": True,
        "dllm_chunk_size": int(chunk_size),
        "dllm_chunked_decode_use_scheduler": True,
    }


def load_budget_units(module_name: str = BUDGET_UNITS_MODULE) -> Any:
    """Import the caller-owned budget module without providing any fallback."""
    try:
        return __import__(module_name, fromlist=[BUDGET_UNITS_FACTORY])
    except ImportError as exc:
        raise NativeFifoUnavailable(
            f"{module_name} is not importable ({exc}); the native chunk budget "
            "is owned outside this runner and will not be reimplemented here"
        ) from exc


class ChunkedBudgetMount:
    """Mount ``from_live_scheduler(native_scheduler, calibration)`` on the live maker.

    The native ``build_chunked_decode_scheduler`` runs inside
    ``build_inputs_maker`` (called from ``build_engine_loop`` during
    ``engine.start()``).  Patching the *module attribute* is enough because
    ``build_engine_loop`` imports it at call time, so the wrapper sees the real
    ``InputsMakerAsync`` and the real native scheduler object.
    """

    def __init__(
        self,
        budget_units: Any,
        calibration: Any = None,
        *,
        expected_source_type: type | None = None,
    ) -> None:
        self.budget_units = budget_units
        self.calibration = calibration
        self.expected_source_type = expected_source_type
        self._module: Any = None
        self._original: Callable[..., Any] | None = None
        self.mounted: Any = None
        self.live_inputs_maker: Any = None
        self.native_source: Any = None
        self.errors: list[str] = []

    def install(self, inputs_maker_module: Any = None) -> None:
        if self._original is not None:
            raise NativeFifoUnavailable("budget mount already installed")

        module_name = getattr(self.budget_units, "__name__", "budget module")
        factory = getattr(self.budget_units, BUDGET_UNITS_FACTORY, None)
        if not callable(factory):
            raise NativeFifoUnavailable(
                f"{module_name} has no callable {BUDGET_UNITS_FACTORY}(native, "
                f"calibration); refusing to fall back to "
                f"{', '.join(BUDGET_UNITS_REJECTED) or 'any other entry point'}"
            )

        module = inputs_maker_module
        if module is None:
            from lmdeploy.pytorch.engine import inputs_maker as module  # noqa: PLC0415
        original = getattr(module, "build_inputs_maker", None)
        if not callable(original):
            raise TapContractError("inputs_maker module has no build_inputs_maker()")
        self._module = module
        self._original = original

        def patched(engine: Any) -> Any:
            maker = original(engine)
            native = getattr(maker, "chunked_decode_scheduler", None)
            if native is None:
                # Fail closed: mounting nothing here would silently keep the
                # engine on the un-budgeted path.
                raise NativeFifoUnavailable(
                    "native chunked_decode_scheduler is None; either the "
                    "chunked-decode flags are inactive or "
                    "build_chunked_decode_scheduler() could not load its "
                    "estimator artifacts (it resolves them relative to the "
                    "process CWD, so run from the source repo root)"
                )
            if (
                self.expected_source_type is not None
                and not isinstance(native, self.expected_source_type)
            ):
                raise NativeFifoUnavailable(
                    "native scheduler type "
                    f"{type(native).__name__} != "
                    f"{self.expected_source_type.__name__}"
                )
            try:
                mounted = factory(native, self.calibration)
            except Exception as exc:  # noqa: BLE001 - fail closed, never continue
                raise NativeFifoUnavailable(
                    f"{BUDGET_UNITS_FACTORY}(native, calibration) failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            if mounted is None:
                raise NativeFifoUnavailable(
                    f"{BUDGET_UNITS_FACTORY} returned None; the engine would run "
                    "without a budget"
                )
            if not callable(getattr(mounted, "schedule", None)):
                raise NativeFifoUnavailable(
                    f"{BUDGET_UNITS_FACTORY} returned "
                    f"{type(mounted).__name__} without schedule(batch_size)"
                )
            self.native_source = native
            self.mounted = mounted
            maker.chunked_decode_scheduler = mounted
            self.live_inputs_maker = maker
            return maker

        module.build_inputs_maker = patched

    def uninstall(self) -> None:
        if self._module is not None and self._original is not None:
            self._module.build_inputs_maker = self._original
        self._module = None
        self._original = None

    def snapshot(self) -> dict[str, Any]:
        return {
            "module": BUDGET_UNITS_MODULE,
            "factory": BUDGET_UNITS_FACTORY,
            "mounted": self.mounted is not None,
            "native_source_type": (
                type(self.native_source).__name__ if self.native_source is not None else None
            ),
            "mounted_type": type(self.mounted).__name__ if self.mounted is not None else None,
            "calibration": repr(self.calibration)[:120],
            "errors": list(self.errors),
            "note": "the x8 mapping lives in from_live_scheduler; this module "
                    "never computes a budget",
        }


# ----------------------------------------------------------------------
# preflight against the real API (no CUDA, no weights)
# ----------------------------------------------------------------------
_PROBE = r'''
import inspect, json

BUDGET_UNITS_FACTORY_NAME = "from_live_scheduler"

report = {"checks": {}, "versions": {}, "warnings": []}


def check(name, fn):
    try:
        report["checks"][name] = {"ok": True, "detail": fn()}
    except Exception as exc:
        report["checks"][name] = {"ok": False,
                                  "error": f"{type(exc).__name__}: {exc}"}


def check_optional(name, fn):
    """Reported but never fatal: owned by another module."""
    try:
        report["checks"][name] = {"ok": True, "optional": True, "detail": fn()}
    except Exception as exc:
        report["checks"][name] = {"ok": False, "optional": True,
                                  "error": f"{type(exc).__name__}: {exc}"}
        report["warnings"].append(f"{name}: {type(exc).__name__}: {exc}")


def versions():
    import torch, transformers, lmdeploy
    found = {"lmdeploy": lmdeploy.__version__,
             "torch": torch.__version__,
             "transformers": transformers.__version__}
    report["versions"].update(found)
    return found


def pipeline_entry():
    from lmdeploy.api import pipeline
    return str(inspect.signature(pipeline))


def engine_entry():
    from lmdeploy.pytorch.engine.engine import Engine
    return {"from_pretrained": str(inspect.signature(Engine.from_pretrained)),
            "methods": [m for m in ("start", "create_instance", "end_session")
                        if callable(getattr(Engine, m, None))]}


def instance_entry():
    from lmdeploy.pytorch.engine.engine_instance import EngineInstance
    sig = inspect.signature(EngineInstance.async_stream_infer)
    return {"params": list(sig.parameters)}


def engine_config():
    from lmdeploy.messages import PytorchEngineConfig
    cfg = PytorchEngineConfig()
    return {"dllm_block_length": cfg.dllm_block_length,
            "dllm_unmasking_strategy": cfg.dllm_unmasking_strategy,
            "has_dllm_fields": all(hasattr(cfg, a) for a in
                ("dllm_block_length", "dllm_unmasking_strategy",
                 "dllm_denoising_steps", "dllm_enable_delayed_cache"))}


def scheduler_entry():
    import dataclasses
    from lmdeploy.pytorch.paging.scheduler import Scheduler, SchedulerOutput
    return {"schedule": str(inspect.signature(Scheduler.schedule)),
            "output_fields": [f.name for f in dataclasses.fields(SchedulerOutput)]}


def batch_entry():
    """Hook 1: the real decoder batch entry that defines a physical forward."""
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
    sig = inspect.signature(InputsMakerAsync.create_model_inputs)
    return {"create_model_inputs": str(sig)}


def model_inputs_fields():
    import dataclasses
    from lmdeploy.pytorch.model_inputs import ModelInputs
    fields = {f.name for f in dataclasses.fields(ModelInputs)}
    need = {"seq_length", "history_lengths", "is_decoding",
            "processing_q_lens", "model_metas", "processing_indices"}
    return {"present": sorted(need & fields), "missing": sorted(need - fields)}


def unmask_entry():
    """Hook 2: the per-forward mask transition used for M2T."""
    from lmdeploy.pytorch.strategies.dllm.sequence import (
        DLLMSequenceStrategy, SchedulerSequenceDLLM)
    import inspect as _i
    return {"update_running": str(_i.signature(DLLMSequenceStrategy.update_running)),
            "has_mask_getter": callable(
                getattr(SchedulerSequenceDLLM, "get_dllm_mask_for_iteration", None))}


def prefill_update_path():
    """Prefill is not prompt-only: it pads to the block boundary and then
    runs the decode update, so MASK->token can be accepted at prefill."""
    import inspect as _i
    from lmdeploy.pytorch.strategies.dllm.sequence import SchedulerSequenceDLLM
    need = ("_update_token_ids_prefill", "_update_token_ids_decode",
            "apply_decode_step")
    present = [n for n in need if callable(getattr(SchedulerSequenceDLLM, n, None))]
    src = _i.getsource(SchedulerSequenceDLLM._update_token_ids_prefill)
    return {
        "present": present,
        "missing": [n for n in need if n not in present],
        "prefill_calls_decode_update": "_update_token_ids_decode" in src,
        "note": "the runner therefore observes BOTH phases and never skips a "
                "prefill forward",
    }


def mask_consts():
    from lmdeploy.pytorch import consts
    return {"DLLM_MASKED": consts.DLLM_MASKED,
            "DLLM_UNMASKED": consts.DLLM_UNMASKED,
            "DLLM_CACHED": consts.DLLM_CACHED}


def chunked_flags():
    from lmdeploy.messages import PytorchEngineConfig
    cfg = PytorchEngineConfig()
    need = ("dllm_chunked_decode_enabled", "dllm_chunk_size",
            "dllm_chunked_decode_use_scheduler",
            "dllm_chunked_decode_use_fix_scheduling")
    return {"present": [a for a in need if hasattr(cfg, a)],
            "missing": [a for a in need if not hasattr(cfg, a)]}


def _ensure_repo_root():
    """Native ``build_inputs_maker`` computes a root one level short of the
    package, so make sure the real repo root (the one holding ``scheduler/``)
    is importable and report where it was found."""
    import os as _os
    import sys as _sys
    from lmdeploy.pytorch.engine import inputs_maker as im

    here = _os.path.abspath(im.__file__)
    candidates = []
    for _ in range(7):
        here = _os.path.dirname(here)
        candidates.append(here)
        if _os.path.isfile(_os.path.join(here, "scheduler", "scheduler.py")):
            if here not in _sys.path:
                _sys.path.insert(0, here)
            return here, candidates
    return None, candidates


def native_repo_root():
    """Reproduce the native ``_repo_root`` and check it can see ``scheduler``.

    ``build_inputs_maker`` computes the root three levels above
    ``lmdeploy/pytorch/engine``, which lands on ``<source>/engine`` -- one level
    short of the package.  With ``dllm_chunked_decode_use_scheduler=True`` the
    import inside the engine loop therefore needs the real repo root on
    ``sys.path`` already.
    """
    import os as _os
    import sys as _sys
    from lmdeploy.pytorch.engine import inputs_maker as im

    here = _os.path.dirname(_os.path.abspath(im.__file__))
    native_root = _os.path.normpath(_os.path.join(here, "..", "..", ".."))
    ok = _os.path.isfile(_os.path.join(native_root, "scheduler", "scheduler.py"))
    real_root, _ = _ensure_repo_root()
    importable = False
    try:
        import scheduler.scheduler  # noqa: F401
        importable = True
    except Exception:
        importable = False
    if not importable:
        raise RuntimeError(
            "scheduler package is not importable in this process; with "
            "dllm_chunked_decode_use_scheduler=True the engine loop import "
            "will fail. Add the source repo root to PYTHONPATH."
        )
    return {
        "native_repo_root": native_root,
        "native_root_has_scheduler": ok,
        "resolved_repo_root": real_root,
        "scheduler_importable": importable,
        "requires_repo_root_on_pythonpath": not ok,
    }


def chunked_provider():
    """The native integer scheduler the x8 wrapper wraps."""
    import inspect as _i
    root, candidates = _ensure_repo_root()
    if root is None:
        raise RuntimeError(
            "no scheduler/scheduler.py found above the lmdeploy tree; "
            f"searched {candidates}"
        )
    from scheduler.scheduler import build_chunked_decode_scheduler
    return {"signature": str(_i.signature(build_chunked_decode_scheduler)),
            "module": build_chunked_decode_scheduler.__module__,
            "repo_root": root}


def chunked_native_schedule():
    """Does the native scheduler actually return an integer for a batch size?"""
    _ensure_repo_root()
    from scheduler.scheduler import build_chunked_decode_scheduler
    sched = build_chunked_decode_scheduler()
    if sched is None:
        return {"built": False}
    values = {bs: sched.schedule(bs) for bs in (2, 8, 32, 64)}
    return {"built": True,
            "returns_int": all(isinstance(v, int) and not isinstance(v, bool)
                               for v in values.values()),
            "sample": values}


def budget_units():
    """Owned elsewhere; absence is a warning, not a runner defect."""
    import inspect as _i
    import optimus_budget_units as bu

    factory = getattr(bu, BUDGET_UNITS_FACTORY_NAME, None)
    if not callable(factory):
        stale = [n for n in ("from_original",)
                 if callable(getattr(bu, n, None))]
        raise RuntimeError(
            f"optimus_budget_units has no {BUDGET_UNITS_FACTORY_NAME}"
            f"(native, calibration)"
            + (f"; it only exposes {stale}, which takes Path arguments and must "
               "not receive a live scheduler" if stale else "")
        )
    params = list(_i.signature(factory).parameters)
    return {"module": bu.__file__, "signature": str(_i.signature(factory)),
            "parameters": params,
            "accepts_live_scheduler": len(params) >= 1}


def gemma_config_entry():
    """The engine must be built through install() + engine_config(), not by hand."""
    import inspect as _i
    import optimus_gemma_config as g
    need = ("install", "engine_config", "Policy")
    missing = [n for n in need if not callable(getattr(g, n, None))]
    if missing:
        raise RuntimeError(f"optimus_gemma_config missing {missing}")
    policy = g.Policy(max_batches=2, cache_owner="hf")
    return {
        "BLOCK": getattr(g, "BLOCK", None),
        "policy_fields": sorted(policy.__dict__),
        "cache_owner": policy.cache_owner,
        "install": str(_i.signature(g.install)),
        "engine_config": str(_i.signature(g.engine_config)),
        "policy_logical_blocks": policy.logical_blocks,
    }


def bridge_chain():
    """Confirm the live-object path: executor -> model_agent -> patched_model
    -> GraphRunner.model, using the native sources (no GPU needed)."""
    import inspect as _i
    from lmdeploy.pytorch.backends.graph_runner import GraphRunner
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
    from lmdeploy.pytorch.engine.model_agent import BaseModelAgent

    executor_src = _i.getsource(UniExecutor)
    agent_src = _i.getsource(BaseModelAgent)
    runner_src = _i.getsource(GraphRunner.__init__)
    checks = {
        "executor.model_agent": "self.model_agent" in executor_src,
        "model_agent.patched_model": "self.patched_model" in agent_src,
        "graph_runner.model": "self.model = model" in runner_src,
    }
    if not all(checks.values()):
        raise RuntimeError(f"bridge chain changed: {checks}")
    return {
        "chain": [
            "engine.executor",
            "engine.executor.model_agent",
            "engine.executor.model_agent.patched_model",
            "engine.executor.model_agent.patched_model.model  (GraphRunner)",
        ],
        "checks": checks,
        "note": "adapter_class is a type and is never used as a bridge source",
    }


def gemma_bridge_entry():
    from optimus_gemma_model_bridge import OptimusGemmaModelBridge
    return {"adapter_class": OptimusGemmaModelBridge.__name__,
            "is_class": isinstance(OptimusGemmaModelBridge, type)}


def dllm_strategy():
    from lmdeploy.pytorch.strategies.dllm.engine import DLLMEngineStrategy
    return DLLMEngineStrategy.__name__


def adapter_registered():
    from lmdeploy.pytorch.models.module_map import MODULE_MAP
    return {"registered": MODULE_MAP.get("DiffusionGemmaForBlockDiffusion")}


def step_context():
    import dataclasses
    from lmdeploy.pytorch.model_inputs import StepContext
    names = {f.name for f in dataclasses.fields(StepContext)}
    need = {"q_seqlens", "q_start_loc", "block_offsets", "history_lengths"}
    return {"present": sorted(need & names), "missing": sorted(need - names)}


check_optional("budget_units", budget_units)

for name, fn in (("versions", versions), ("pipeline", pipeline_entry),
                 ("engine", engine_entry), ("instance", instance_entry),
                 ("engine_config", engine_config),
                 ("scheduler", scheduler_entry),
                 ("batch_entry", batch_entry),
                 ("model_inputs_fields", model_inputs_fields),
                 ("unmask_entry", unmask_entry),
                 ("prefill_update_path", prefill_update_path),
                 ("mask_consts", mask_consts),
                 ("chunked_flags", chunked_flags),
                 ("native_repo_root", native_repo_root),
                 ("chunked_provider", chunked_provider),
                 ("chunked_native_schedule", chunked_native_schedule),
                 ("gemma_config", gemma_config_entry),
                 ("gemma_bridge", gemma_bridge_entry),
                 ("bridge_chain", bridge_chain),
                 ("dllm_strategy", dllm_strategy),
                 ("adapter", adapter_registered),
                 ("step_context", step_context)):
    check(name, fn)

print(json.dumps(report))
'''


def probe_native_api(native_python: str | Path, *, timeout: int = 180) -> dict[str, Any]:
    binary = Path(native_python)
    if not binary.is_file():
        raise NativeFifoUnavailable(f"native python not found: {binary}")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    # the probe must see the same sibling modules this CLI imports from
    here = str(Path(__file__).resolve().parent)
    parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if here not in parts:
        env["PYTHONPATH"] = os.pathsep.join([here, *parts])
    completed = subprocess.run(
        [str(binary), "-c", _PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    if completed.returncode != 0:
        raise NativeFifoUnavailable(
            "native API probe failed: "
            f"{(completed.stderr or completed.stdout).strip()[-1200:]}"
        )
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    checks = payload.get("checks", {})
    problems = [
        f"{name}: {entry.get('error')}"
        for name, entry in checks.items()
        if not entry.get("ok") and not entry.get("optional")
    ]
    return {
        "schema": PROBE_SCHEMA,
        "native_python": str(binary),
        "gpu_used": False,
        "versions": payload.get("versions", {}),
        "checks": checks,
        "warnings": payload.get("warnings", []),
        "problems": problems,
        "ok": not problems,
    }


# ----------------------------------------------------------------------
# guards
# ----------------------------------------------------------------------
def validate_gpu(gpu: int, *, allow_reserved: bool) -> None:
    if gpu < 0:
        raise FifoGuardError("gpu must be >= 0")
    if gpu in RESERVED_GPUS and not allow_reserved:
        raise FifoGuardError(
            f"GPU {gpu} is reserved for the current Gemma/SGLang tasks; pass "
            "--allow-gpu-0-4 only after the main thread releases it"
        )


def require_run_permission(*, allow_gpu: bool, mode: str = "run") -> None:
    if not allow_gpu:
        raise FifoGuardError(
            f"--mode {mode} needs --allow-gpu; the acceptance CLI never starts "
            "a GPU job on its own"
        )


# ----------------------------------------------------------------------
# run mode (wired, gated, not enabled by this harness)
# ----------------------------------------------------------------------
def native_dllm_kwargs(
    block_length: int = 256,
    chunk_size: int = 256,
    denoising_steps: int | None = None,
    confidence_threshold: float = 0.9,
) -> dict:
    """DLLM flags handed to the Gemma engine config (never its bounded keys).

    Mirrors the historical Optimus IBS engine configuration
    (integrations/optimus/fifo.py): delayed cache + chunked decode + the native
    chunk scheduler, denoising steps equal to the block length, and the
    low-confidence dynamic unmasking strategy.  The block length stays owned by
    ``optimus_gemma_config`` (``dllm_block_length=BLOCK``).
    """
    return {
        "dllm_unmasking_strategy": DLLM_UNMASKING_STRATEGY,
        "dllm_denoising_steps": int(
            block_length if denoising_steps is None else denoising_steps
        ),
        "dllm_confidence_threshold": float(confidence_threshold),
        "dllm_track": True,
        **chunked_decode_overrides(block_length, chunk_size),
    }


def build_native_engine(
    model_path: str,
    *,
    batch_size: int,
    block_length: int = 256,
    chunk_size: int = 256,
    budget_units: Any = None,
    calibration: Any = None,
    adapter_class: Any = None,
    adapter_file: str | None = None,
    policy_overrides: Mapping[str, Any] | None = None,
    gemma_config: Any = None,
    engine_factory: Any = None,
):
    """Build the engine the Gemma way: install -> engine_config -> from_pretrained.

    The bounded policy (max_batches, session_len, block_size, num_gpu_blocks,
    eager_mode, max_prefill_token_num, dllm_block_length) must come from
    ``optimus_gemma_config``; hand-rolling ``PytorchEngineConfig(...)`` here
    bypassed that policy and could pass arguments the Gemma config rejects.
    """
    gcfg = gemma_config
    if gcfg is None:
        import optimus_gemma_config as gcfg  # noqa: PLC0415

    block = getattr(gcfg, "BLOCK", 256)
    if int(block_length) != int(block):
        raise NativeFifoUnavailable(
            f"dllm_block_length {block_length} != Gemma BLOCK {block}"
        )
    if adapter_class is None:
        from optimus_gemma_model_bridge import OptimusGemmaModelBridge as adapter_class  # noqa: PLC0415

    # Fail closed: install() raises if another adapter is already registered.
    installation = gcfg.install(adapter_class=adapter_class, adapter_file=adapter_file)

    policy_kwargs = dict(policy_overrides or {})
    policy_kwargs.setdefault("max_batches", batch_size)
    policy_kwargs["cache_owner"] = "hf"
    policy = gcfg.Policy(**policy_kwargs)
    config = gcfg.engine_config(
        policy, **native_dllm_kwargs(block_length, chunk_size)
    )

    factory = engine_factory
    if factory is None:
        from lmdeploy.pytorch.engine.engine import Engine as factory  # noqa: PLC0415

    mount = None
    if budget_units is not None:
        mount = ChunkedBudgetMount(budget_units, calibration)
        mount.install()
    try:
        engine = factory.from_pretrained(model_path, engine_config=config)
    except BaseException:
        if mount is not None:
            mount.uninstall()
        raise
    return engine, config, mount, installation


def run_native_fifo(
    model_path: str,
    contract: Any,
    *,
    batch_size: int,
    block_length: int = 256,
    chunk_size: int = 256,
    budget_units: Any = None,
    calibration: Any = None,
) -> dict[str, Any]:
    """One native FIFO arm.  Requires a GPU; never invoked by default."""
    engine, config, mount, _installation = build_native_engine(
        model_path,
        batch_size=batch_size,
        block_length=block_length,
        chunk_size=chunk_size,
        budget_units=budget_units,
        calibration=calibration,
    )
    engine.start()
    try:
        instance = engine.create_instance()
        runner = NativeOptimusFifoRunner(
            instance,
            plan_from_contract(contract),
            batch_size=batch_size,
            inputs_maker=getattr(engine, "inputs_maker", None),
            strategy=getattr(engine, "seq_strategy", None),
            scheduler=getattr(engine, "scheduler", None),
            budget_mount=mount,
        )
        snapshot = asyncio.run(runner.run())
        snapshot["engine_config"] = {
            "max_batch_size": config.max_batch_size,
            "dllm_block_length": config.dllm_block_length,
            "dllm_unmasking_strategy": config.dllm_unmasking_strategy,
            "block_size": config.block_size,
            "session_len": config.session_len,
            "num_gpu_blocks": config.num_gpu_blocks,
            "max_prefill_token_num": config.max_prefill_token_num,
            "dllm_chunked_decode_enabled": config.dllm_chunked_decode_enabled,
            "dllm_chunk_size": config.dllm_chunk_size,
            "dllm_chunked_decode_use_scheduler": config.dllm_chunked_decode_use_scheduler,
        }
        return snapshot
    finally:
        try:
            engine.stop()
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _synthetic_waves(batch_size: int) -> list[dict[str, Any]]:
    """Ledger used only to prove schema compatibility in preflight."""
    size = max(2, int(batch_size))
    total = size * 3 + 1
    rids = [f"r{i}" for i in range(total)]
    waves: list[dict[str, Any]] = []
    index = 0
    while index < total:
        chunk = rids[index:index + size]
        index = min(index + size, total)
        groups = [
            {"rid": rid, "q": 256, "useful_q": 256, "padded_q": 0, "m2t": 256}
            for rid in chunk
        ]
        waves.append(
            {
                "groups": groups,
                "active": len(groups),
                "physical_forward": 1,
                "q": 256 * len(groups),
                "m2t": 256 * len(groups),
                "encoder_calls": 0,
                "encoder_q": 0,
                "work_remaining_after": total - index,
            }
        )
    return waves


def _contract_validators() -> tuple[Callable[..., Any], Callable[..., Any]]:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import fifo_contract  # noqa: PLC0415 - keeps this module torch-free

    return fifo_contract._expected_wave_view, fifo_contract._validate_occupancy


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "run"), default="preflight")
    parser.add_argument("--native-python", type=Path, default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--block-length", type=int, default=256)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--allow-gpu-0-4", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "preflight":
        if args.native_python is None:
            parser.error("--native-python is required for --mode preflight")
        report = probe_native_api(args.native_python)
        expected, occupancy = _contract_validators()
        waves = _synthetic_waves(args.batch_size)
        try:
            views = [expected(i, wave) for i, wave in enumerate(waves)]
            occupancy(waves, views, max(1, args.batch_size))
            report["contract_schema"] = {"ok": True, "waves": len(waves)}
        except Exception as exc:  # noqa: BLE001
            report["contract_schema"] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        report["ok"] = bool(report["ok"] and report["contract_schema"]["ok"])
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0 if report["ok"] else 1

    try:
        require_run_permission(allow_gpu=args.allow_gpu)
        if args.gpu is None:
            raise FifoGuardError("--mode run needs --gpu")
        validate_gpu(args.gpu, allow_reserved=args.allow_gpu_0_4)
        if args.model_path is None or args.corpus is None or args.output is None:
            raise FifoGuardError("--mode run needs --model-path, --corpus and --output")
    except FifoGuardError as exc:
        print(json.dumps({"schema": SCHEMA, "ok": False, "error": str(exc)}))
        return 2
    raise NativeFifoUnavailable(
        "--mode run is wired to the native engine but not enabled by this "
        "harness: encoder/decoder wiring, self-conditioning and checkpoint "
        "load must land first. Queue the preflight command with the main thread."
    )


if __name__ == "__main__":
    raise SystemExit(main())
