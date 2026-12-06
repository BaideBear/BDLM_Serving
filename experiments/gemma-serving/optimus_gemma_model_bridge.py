"""Native-metadata bridge between Optimus Gemma state and the model slot.

This file is an outer registration subclass: it never edits the main
``optimus_diffusion_gemma_adapter.py`` or any controller.  A deployment can
map ``DiffusionGemmaForBlockDiffusion`` to
``<module>.OptimusGemmaModelBridge`` instead.  The bridge supplies native
request identity/positions, encoder prefill/cache, block commit, request-local
canvas noise, self-conditioning, and archived resident block self-KV.

All token IDs, positions, masks, proposal IDs, and accepted flags passed into
public methods come from the native engine/controller.  The bridge does not
choose rows, evaluate confidence, decide acceptance, unmask tokens, decide EOS,
or change a scheduler.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch

try:
    from .optimus_canvas import GemmaCanvas
    from .optimus_gemma_encoder import (
        OptimusGemmaEncoderKVBridge,
        native_prompt_prefix,
    )
    from .optimus_gemma_state import (
        EngineSpan,
        OptimusGemmaLifecycle,
        CommitReceipt,
        PrefillReceipt,
        SelfConditioningInputs,
    )
    from .optimus_request_identity import read_identities
except ImportError:  # direct import from experiments/gemma-serving
    from optimus_canvas import GemmaCanvas
    from optimus_gemma_encoder import (
        OptimusGemmaEncoderKVBridge,
        native_prompt_prefix,
    )
    from optimus_gemma_state import (
        EngineSpan,
        OptimusGemmaLifecycle,
        CommitReceipt,
        PrefillReceipt,
        SelfConditioningInputs,
    )
    from optimus_request_identity import read_identities

try:
    # The deployment copies the adapter into the registered model package.
    from .diffusion_gemma import DiffusionGemmaForBlockDiffusion as ModelSlot
except ImportError:
    try:
        from .optimus_diffusion_gemma_adapter import (
            DiffusionGemmaForBlockDiffusion as ModelSlot,
        )
    except ImportError:
        ModelSlot = object  # type: ignore[assignment,misc]

try:
    from .gemma_wave_kv import WaveKV, wave_attention
except ImportError:
    try:
        from experiments.t2t.serving_slots.gemma_wave_kv import (
            WaveKV,
            wave_attention,
        )
    except ImportError:
        WaveKV = None
        wave_attention = None

try:
    from .optimus_gemma_packed_wave_kv import (
        PackedRequestSpan,
        PackedWaveKV,
        packed_wave_attention,
    )
except ImportError:
    from optimus_gemma_packed_wave_kv import (
        PackedRequestSpan,
        PackedWaveKV,
        packed_wave_attention,
    )


IDENTITY_KEY = "bdlm_gemma_native_identity"
SEED_KEY = "bdlm_gemma_native_seed"
DEFAULT_OUTPUT_CAP = 2048


class OptimusGemmaModelBridgeError(ValueError):
    """The model-slot call violated the native Optimus model bridge."""


def native_rid(identity: tuple[int, int]) -> str:
    """Map the native (session_id, seq_id) pair to the lifecycle rid."""
    if (
        not isinstance(identity, tuple)
        or len(identity) != 2
        or any(type(item) is not int for item in identity)
    ):
        raise OptimusGemmaModelBridgeError(
            f"native identity must be (session_id, seq_id), got {identity!r}"
        )
    return f"{identity[0]}:{identity[1]}"


def _require_wave_kv() -> None:
    if WaveKV is None or wave_attention is None:
        raise OptimusGemmaModelBridgeError(
            "gemma_wave_kv.WaveKV is required for sparse block self-KV"
        )


@dataclass(frozen=True)
class NativeDecodePlan:
    identity: tuple[int, int]
    rid: str
    decoder_positions: tuple[int, ...]
    relative_positions: tuple[int, ...]
    token_ids: torch.Tensor
    encoder_cache: Any
    self_conditioning: SelfConditioningInputs
    block_origin: int
    source: str


@dataclass(frozen=True)
class NativePackedRequestPlan:
    identity: tuple[int, int]
    rid: str
    decoder_positions: tuple[int, ...]
    relative_positions: tuple[int, ...]
    token_ids: torch.Tensor
    encoder_cache: Any
    self_conditioning: SelfConditioningInputs
    block_origin: int
    source: str

    @property
    def q_len(self) -> int:
        return len(self.decoder_positions)


@dataclass(frozen=True)
class NativePackedDecodePlan:
    requests: tuple[NativePackedRequestPlan, ...]
    token_ids: torch.Tensor
    positions: torch.Tensor
    q_starts: tuple[int, ...]
    encoder_lengths: tuple[int, ...]
    encoder_cache: Any
    self_conditioning_logits: torch.Tensor | None
    self_conditioning_mask: torch.Tensor | None
    source: str
    native_sampling_rows: torch.Tensor | None = None

    @property
    def total_q(self) -> int:
        return int(self.token_ids.numel())

    @property
    def identities(self) -> tuple[tuple[int, int], ...]:
        return tuple(request.identity for request in self.requests)


@dataclass(frozen=True)
class NativePrefillResult:
    identity: tuple[int, int]
    rid: str
    encoder_receipt: PrefillReceipt
    lifecycle_receipt: PrefillReceipt
    canvas: GemmaCanvas | None


@dataclass(frozen=True)
class NativePrefillPlan:
    identity: tuple[int, int]
    rid: str
    token_ids: torch.Tensor
    positions: torch.Tensor
    attention_mask: torch.Tensor
    true_prompt_ids: tuple[int, ...]
    mask_suffix_count: int
    seed: int | None
    source: str


@dataclass(frozen=True)
class NativePackedPrefillPlan:
    requests: tuple[NativePrefillPlan, ...]
    original_token_ids: torch.Tensor
    original_positions: torch.Tensor
    original_q_starts: tuple[int, ...]
    original_q_lengths: tuple[int, ...]
    decode_plan: NativePackedDecodePlan
    source: str = "engine.prefill_context"

    @property
    def prompt_encoder_rows(self) -> int:
        return sum(len(request.true_prompt_ids) for request in self.requests)

    @property
    def suffix_decoder_rows(self) -> int:
        return int(self.decode_plan.total_q)


@dataclass(frozen=True)
class NativeCommitResult:
    identity: tuple[int, int]
    rid: str
    encoder_receipt: CommitReceipt
    lifecycle_receipt: CommitReceipt


class OptimusGemmaModelBridge(ModelSlot):
    """Outer model-slot subclass carrying native Optimus lifecycle state."""

    # Zero-native-pool qualification requires this declaration.  Encoder and
    # resident decoder KV live in bridge-owned HF DynamicCache/WaveKV state;
    # native paged buffers and block-table sentinels are quarantined.
    optimus_kv_cache_owner = "hf"

    def __init__(
        self,
        config: Any,
        ctx_mgr: Any = None,
        *,
        block_length: int | None = None,
        output_cap: int = DEFAULT_OUTPUT_CAP,
        **kwargs: Any,
    ):
        super().__init__(config, ctx_mgr, **kwargs)
        self.block_length = int(
            block_length or getattr(config, "canvas_length", 256)
        )
        self.output_cap = int(output_cap)
        if self.block_length <= 0 or self.output_cap <= 0:
            raise OptimusGemmaModelBridgeError("block/output cap must be positive")
        self.encoder_bridge = OptimusGemmaEncoderKVBridge(
            self.model,
            block_length=self.block_length,
        )
        self.lifecycle = OptimusGemmaLifecycle(block_length=self.block_length)
        self._canvases: dict[tuple[int, int], GemmaCanvas] = {}
        self._banks: dict[tuple[int, int], Any] = {}
        self._prompt_lengths: dict[tuple[int, int], int] = {}
        self._pending: tuple[tuple[int, int], NativeDecodePlan, torch.Tensor] | None = None
        self._active_plan: NativeDecodePlan | None = None
        self._bridge_depth = 0
        self._forward_tap: Any = None
        self._reported_forwards: set[int] = set()
        self._engine_glue: Any = None
        self._engine_prefill_events: dict[
            tuple[int, int], Any
        ] = {}
        self._last_paged_kv_audit: dict[str, Any] = {
            "owner": self.optimus_kv_cache_owner,
            "native_cache_seen": False,
            "native_cache_forwarded": False,
            "block_table_seen": False,
            "paged_sentinel_count": 0,
            "block_table_forwarded": False,
            "hf_cache_source": None,
        }
        self._last_input_expression_audit: dict[
            tuple[int, int], dict[str, Any]
        ] = {}

    # ------------------------------------------------------------------
    # Native identity / canvas interfaces
    # ------------------------------------------------------------------
    def release_native_request(self, identity: tuple[int, int]) -> None:
        self.encoder_bridge.forget(identity)
        self.lifecycle.close(native_rid(identity))
        for owned in (self._canvases, self._banks, self._prompt_lengths,
                      self._engine_prefill_events, self._last_input_expression_audit):
            owned.pop(identity, None)

    @staticmethod
    def identities(model_metas: Sequence[Any] | None) -> tuple[tuple[int, int], ...]:
        if model_metas is None:
            raise OptimusGemmaModelBridgeError(
                "native model_metas are required; request IDs are never guessed"
            )
        try:
            return read_identities(model_metas)
        except ValueError as exc:
            raise OptimusGemmaModelBridgeError(str(exc)) from exc

    def create_canvas(
        self,
        identity: tuple[int, int],
        *,
        seed: int,
        output_cap: int | None = None,
        device: Any = None,
    ) -> GemmaCanvas:
        """Create a request-local seed/noise canvas from caller-owned seed."""
        if not isinstance(identity, tuple) or len(identity) != 2:
            raise OptimusGemmaModelBridgeError(
                f"invalid native identity {identity!r}"
            )
        if type(seed) is not int or seed < 0:
            raise OptimusGemmaModelBridgeError(
                f"native canvas seed must be a nonnegative int, got {seed!r}"
            )
        canvas = GemmaCanvas(
            seed=seed,
            vocab_size=int(self.config.text_config.vocab_size),
            block_size=self.block_length,
            output_cap=int(output_cap or self.output_cap),
            device=device or self._weight_device,
        )
        self._canvases[identity] = canvas
        return canvas

    def canvas(self, identity: tuple[int, int]) -> GemmaCanvas:
        canvas = self._canvases.get(identity)
        if canvas is None:
            raise OptimusGemmaModelBridgeError(
                f"{identity!r}: request-local canvas has not been created"
            )
        return canvas

    def canvas_inputs(
        self,
        identity: tuple[int, int],
        relative_positions: Sequence[int] | torch.Tensor,
    ) -> torch.Tensor:
        """Draw existing request-local noise for native relative positions."""
        values = torch.as_tensor(
            relative_positions,
            dtype=torch.long,
            device=self._weight_device,
        )
        if values.ndim != 1:
            raise OptimusGemmaModelBridgeError("relative positions must be 1-D")
        canvas = self.canvas(identity)
        canvas.cover_native_window(
            int(values.max().item()) + 1 if values.numel() else 1
        )
        return canvas.inputs(values)

    def settle_native_unmask(
        self,
        identity: tuple[int, int],
        *,
        absolute_positions: Sequence[int] | torch.Tensor,
        proposal_ids: torch.Tensor,
        accepted: torch.Tensor,
    ) -> None:
        """Apply native unmask results; acceptance itself is never changed."""
        positions = torch.as_tensor(
            absolute_positions,
            dtype=torch.long,
            device=self._weight_device,
        )
        if positions.ndim != 1:
            raise OptimusGemmaModelBridgeError("unmask positions must be 1-D")
        origin = self.prompt_length(identity)
        if bool(((positions - origin) < 0).any()):
            raise OptimusGemmaModelBridgeError(
                "unmask position is before the active canvas origin"
            )
        canvas = self.canvas(identity)
        canvas.cover_native_window(
            int((positions - origin).max().item()) + 1
            if positions.numel() else 1
        )
        canvas.settle_evaluated_masks(
            positions - origin,
            proposal_ids.to(device=canvas.device, dtype=torch.long),
            accepted.to(device=canvas.device, dtype=torch.bool),
        )

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------
    def prompt_length(self, identity: tuple[int, int]) -> int:
        value = self._prompt_lengths.get(identity)
        if value is None:
            raise OptimusGemmaModelBridgeError(
                f"{identity!r}: prompt prefill has not been recorded"
            )
        return value

    def active_block_origin(self, identity: tuple[int, int]) -> int:
        return int(self.lifecycle.encoder_kv_handle(native_rid(identity)).get_seq_length())

    def ensure_bank(self, identity: tuple[int, int]) -> Any:
        _require_wave_kv()
        bank = self._banks.get(identity)
        if bank is None:
            bank = WaveKV(self.block_length)
            self._banks[identity] = bank
        return bank

    def prefill_native(
        self,
        *,
        identity: tuple[int, int] | None = None,
        model_metas: Sequence[Any] | None = None,
        token_ids: Any,
        engine_positions: Any,
        attention_mask: Any,
        seed: int | None = None,
        output_cap: int | None = None,
    ) -> NativePrefillResult:
        """Run actual prompt prefill and record encoder cache/lifecycle state."""
        identities = (
            (identity,)
            if identity is not None
            else self.identities(model_metas)
        )
        if identity is not None and model_metas is not None:
            raise OptimusGemmaModelBridgeError(
                "pass either identity or model_metas, not both"
            )
        if len(identities) != 1:
            raise OptimusGemmaModelBridgeError("prefill is one native request")
        native_identity = identities[0]
        rid = native_rid(native_identity)
        self._banks.pop(native_identity, None)  # defensive request-local reset
        prompt_ids, prompt_positions, prompt_mask = native_prompt_prefix(
            token_ids,
            engine_positions,
            attention_mask,
        )
        encoder_receipt = self.encoder_bridge.prefill(
            identity=native_identity,
            token_ids=prompt_ids,
            engine_positions=prompt_positions,
            attention_mask=prompt_mask,
        )
        self._prompt_lengths[native_identity] = int(
            encoder_receipt.prompt_length
        )
        lifecycle_receipt = self.lifecycle.prefill(
            rid,
            token_ids=prompt_ids.flatten().tolist(),
            engine_positions=EngineSpan.make(
                rid,
                prompt_positions.flatten().tolist(),
                source="engine.prompt_positions",
            ),
            model_output=SimpleNamespace(
                encoder_past_key_values=encoder_receipt.cache
            ),
        )
        canvas = None
        if seed is not None:
            canvas = self.create_canvas(
                native_identity,
                seed=seed,
                output_cap=output_cap,
                device=prompt_ids.device,
            )
        return NativePrefillResult(
            identity=native_identity,
            rid=rid,
            encoder_receipt=encoder_receipt,
            lifecycle_receipt=lifecycle_receipt,
            canvas=canvas,
        )

    def commit_native_block(
        self,
        *,
        identity: tuple[int, int],
        full_encoder_token_ids: Any,
        full_engine_positions: Any,
    ) -> NativeCommitResult:
        """Run the actual block encoder refresh and update lifecycle state."""
        rid = native_rid(identity)
        positions = torch.as_tensor(full_engine_positions, dtype=torch.long)
        if positions.ndim != 1:
            raise OptimusGemmaModelBridgeError(
                "commit engine_positions must be 1-D"
            )
        tokens = torch.as_tensor(full_encoder_token_ids, dtype=torch.long)
        if tokens.ndim != 1 or tokens.numel() != positions.numel():
            raise OptimusGemmaModelBridgeError(
                "commit token/position counts differ"
            )
        previous = self.active_block_origin(identity)
        encoder_receipt = self.encoder_bridge.commit_block(
            identity=identity,
            full_token_ids=tokens.unsqueeze(0),
            full_engine_positions=positions.unsqueeze(0),
            full_attention_mask=torch.ones_like(positions).unsqueeze(0),
        )
        lifecycle_receipt = self.lifecycle.commit_block(
            rid,
            engine_positions=EngineSpan.make(
                rid,
                positions[previous:].tolist(),
                source="engine.commit_positions",
            ),
            encoder_token_ids=tokens[previous:].tolist(),
            model_output=SimpleNamespace(
                encoder_past_key_values=encoder_receipt.cache
            ),
        )
        bank = self._banks.get(identity)
        if bank is not None:
            bank.drop_before(int(self.active_block_origin(identity)))
        return NativeCommitResult(
            identity=identity,
            rid=rid,
            encoder_receipt=encoder_receipt,
            lifecycle_receipt=lifecycle_receipt,
        )

    # ------------------------------------------------------------------
    # Real engine tap/lifecycle bindings
    # ------------------------------------------------------------------
    def attach(self, forward_tap: Any) -> None:
        """Attach the FIFO ``ModelForwardTap`` decoder reporting contract."""
        if not callable(getattr(forward_tap, "report_decoder", None)):
            raise OptimusGemmaModelBridgeError(
                "FIFO decoder_bridge must expose report_decoder(DecoderStep)"
            )
        self._forward_tap = forward_tap
        # FIFO reset_counters clears forward indices at phase boundaries.  A
        # reused tap may present index 0 again; dedup state belongs to one
        # attached phase, not process lifetime.
        self._reported_forwards.clear()

    @staticmethod
    def _rows_by_seq(
        requests: Sequence[NativePackedRequestPlan],
    ) -> dict[int, int]:
        """Build FIFO ownership from native IDs and actual executed rows."""
        rows: dict[int, int] = {}
        for request in requests:
            seq_id = request.identity[1]
            row_count = int(request.q_len)
            if type(seq_id) is not int:
                raise OptimusGemmaModelBridgeError(
                    f"{request.rid!r}: native seq_id is not an int: {seq_id!r}"
                )
            if row_count <= 0:
                raise OptimusGemmaModelBridgeError(
                    f"{request.rid!r}: decoder rows must be positive"
                )
            if seq_id in rows:
                raise OptimusGemmaModelBridgeError(
                    f"native seq_id {seq_id} occurs more than once in packed plan"
                )
            rows[seq_id] = row_count
        return rows

    def bind_engine_glue(self, glue: Any) -> None:
        """Bind the dedicated engine lifecycle glue (seed/prefill/unmask)."""
        if glue is None:
            raise OptimusGemmaModelBridgeError("engine glue is required")
        self._engine_glue = glue

    def offer_engine_prefill(self, identity: tuple[int, int], event: Any) -> None:
        """Receive one engine-created prefill event, keyed by native ID."""
        if not isinstance(identity, tuple) or len(identity) != 2:
            raise OptimusGemmaModelBridgeError(
                f"engine prefill identity invalid: {identity!r}"
            )
        if identity in self._engine_prefill_events:
            raise OptimusGemmaModelBridgeError(
                f"{identity!r}: engine prefill event already pending"
            )
        self._engine_prefill_events[identity] = event

    def consume_engine_prefill(self, identity: tuple[int, int]) -> Any:
        event = self._engine_prefill_events.pop(identity, None)
        if event is None:
            raise OptimusGemmaModelBridgeError(
                f"{identity!r}: engine did not deliver a prefill event"
            )
        return event

    def _report_decoder(self, *, phase: str, decoder_rows: int,
                        encoder_rows: int = 0, m2t: int | None = None,
                        rows_by_seq: Mapping[int, int] | None = None) -> None:
        if self._forward_tap is None:
            return
        index = getattr(self._forward_tap, "_current_index", None)
        if index is None:
            raise OptimusGemmaModelBridgeError(
                "decoder bridge report occurred outside ModelForwardTap"
            )
        if index in self._reported_forwards:
            return
        try:
            from optimus_lmdeploy_fifo import DecoderStep
        except ImportError:
            DecoderStep = None
        if DecoderStep is None:
            # Deployment imports it from the same model-side package.
            from .optimus_lmdeploy_fifo import DecoderStep
        self._reported_forwards.add(index)
        self._forward_tap.report_decoder(
            DecoderStep(
                phase=phase,
                decoder_rows=int(decoder_rows),
                encoder_rows=int(encoder_rows),
                m2t=m2t,
                rows_by_seq=rows_by_seq,
            )
        )

    def prefill_from_context(
        self,
        context: Any,
        past_key_values: Any = None,
    ) -> NativePackedPrefillPlan:
        """Split true-prompt encoder work from native masked decoder suffixes."""
        self._audit_native_kv(past_key_values, context)
        identities = self.identities(getattr(context, "model_metas", None))
        token_ids = torch.as_tensor(context.input_ids, dtype=torch.long)
        positions = torch.as_tensor(context.position_ids, dtype=torch.long)
        if token_ids.ndim == 2 and token_ids.shape[0] == 1:
            token_ids = token_ids[0]
        if positions.ndim == 2 and positions.shape[0] == 1:
            positions = positions[0]
        if token_ids.numel() != positions.numel():
            raise OptimusGemmaModelBridgeError(
                "engine prefill token/position lengths differ"
            )
        q_seqlens = torch.as_tensor(
            getattr(context, "q_seqlens", [token_ids.numel()]),
            dtype=torch.long,
        ).flatten().tolist()
        if sum(q_seqlens) != int(token_ids.numel()):
            raise OptimusGemmaModelBridgeError(
                f"prefill q_seqlens {q_seqlens!r} disagree with "
                f"{token_ids.numel()} context rows"
            )
        if len(q_seqlens) != len(identities):
            raise OptimusGemmaModelBridgeError(
                "prefill identities and q_seqlens are not aligned"
            )
        q_starts = torch.cumsum(
            torch.tensor(q_seqlens), 0
        ) - torch.tensor(q_seqlens)
        q_starts = tuple(int(value) for value in q_starts.tolist())
        if any(n <= 0 for n in q_seqlens) or tuple(
            int(v) for v in getattr(context, "q_start_loc", q_starts)
        ) != q_starts:
            raise OptimusGemmaModelBridgeError("invalid packed prefill row boundaries")
        raw_mask = context.attention_mask
        if raw_mask is None:
            if len(set(q_seqlens)) != 1:
                raise OptimusGemmaModelBridgeError("missing padding mask on ragged prefill")
            attention_mask = torch.ones_like(token_ids)
        else:
            mask = torch.as_tensor(raw_mask, device=token_ids.device)
            if not bool(((mask == 0) | (mask == 1)).all()):
                raise OptimusGemmaModelBridgeError("engine prefill attention mask is not binary")
            if mask.shape == (len(q_seqlens), max(q_seqlens)):
                valid = (torch.arange(mask.shape[1], device=mask.device)[None, :] <
                         torch.tensor(q_seqlens, device=mask.device)[:, None])
                if not torch.equal(mask.bool(), valid):
                    raise OptimusGemmaModelBridgeError("prefill padding disagrees with q_seqlens")
                attention_mask = mask[valid].long()
            elif tuple(mask.shape) in ((token_ids.numel(),), (1, token_ids.numel())):
                attention_mask = mask.reshape(-1).long()
            else:
                raise OptimusGemmaModelBridgeError("engine prefill token/mask lengths differ")

        requests: list[NativePrefillPlan] = []
        decode_requests: list[NativePackedRequestPlan] = []
        suffix_position_rows: list[torch.Tensor] = []
        for identity, q_len, q_start in zip(
            identities, q_seqlens, q_starts, strict=True
        ):
            event = self.consume_engine_prefill(identity)
            rid = native_rid(identity)
            request_ids = token_ids[q_start:q_start + q_len]
            request_positions = positions[q_start:q_start + q_len]
            request_mask = attention_mask[q_start:q_start + q_len]
            dispatched = tuple(int(value) for value in request_ids.tolist())
            true_prompt = tuple(event.true_prompt_ids)
            if tuple(dispatched[:len(true_prompt)]) != true_prompt:
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: engine prefill row does not start with the "
                    "native true prompt"
                )
            if int(q_len) != int(event.dispatched_count):
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: engine dispatched {event.dispatched_count} rows, "
                    f"context contains {q_len}"
                )
            if not bool(request_mask[:len(true_prompt)].bool().all()):
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: native true prompt rows are masked"
                )
            suffix_count = len(dispatched) - len(true_prompt)
            if suffix_count <= 0:
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: native prefill has no decoder suffix"
                )
            if int(event.mask_suffix_count) != suffix_count:
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: engine mask suffix count "
                    f"{event.mask_suffix_count} != observed {suffix_count}"
                )
            suffix_dllm_mask = tuple(
                int(value)
                for value in getattr(event, "suffix_dllm_mask", ())
            )
            if suffix_dllm_mask:
                if len(suffix_dllm_mask) != suffix_count:
                    raise OptimusGemmaModelBridgeError(
                        f"{rid!r}: engine suffix DLLM mask length differs"
                    )
                if any(value != 0 for value in suffix_dllm_mask):
                    raise OptimusGemmaModelBridgeError(
                        f"{rid!r}: native prefill suffix is not fully masked"
                    )

            prompt_plan = NativePrefillPlan(
                identity=identity,
                rid=rid,
                token_ids=request_ids.unsqueeze(0),
                positions=request_positions.reshape(1, -1),
                attention_mask=request_mask.reshape(1, -1),
                true_prompt_ids=true_prompt,
                mask_suffix_count=suffix_count,
                seed=event.seed,
                source="engine.prefill_context",
            )
            requests.append(prompt_plan)

            # The encoder receives exactly the native prompt.  Placeholder or
            # masked suffix IDs never enter this call.
            self.prefill_native(
                identity=identity,
                token_ids=request_ids[:len(true_prompt)].unsqueeze(0),
                engine_positions=request_positions[:len(true_prompt)].reshape(1, -1),
                attention_mask=torch.ones(
                    (1, len(true_prompt)),
                    dtype=torch.long,
                    device=request_ids.device,
                ),
                seed=event.seed,
            )

            suffix_ids = request_ids[len(true_prompt):]
            native_suffix_positions = request_positions[len(true_prompt):]
            suffix_positions_tuple = tuple(
                int(value) for value in native_suffix_positions.tolist()
            )
            # LMDeploy initializes masked/padded DLLM rows with its configured
            # placeholder (Gemma config builder sets dllm_mask_token=0).
            # DiffusionGemma's upstream decoder canvas is uniform vocabulary
            # noise, so translate only these selected native positions through
            # the request-local seeded canvas.
            canvas_suffix_ids = self.canvas_inputs(
                identity,
                tuple(
                    position - len(true_prompt)
                    for position in native_suffix_positions.tolist()
                ),
            )
            self._last_input_expression_audit[identity] = {
                "phase": "prefill_suffix",
                "source": "request_local_canvas",
                "native_context_tokens": tuple(
                    int(value) for value in suffix_ids.tolist()
                ),
                "model_input_tokens": tuple(
                    int(value) for value in canvas_suffix_ids.tolist()
                ),
                "native_positions": suffix_positions_tuple,
                "context_tokens_forwarded": False,
            }
            if any(
                suffix_positions_tuple[index] >= suffix_positions_tuple[index + 1]
                for index in range(len(suffix_positions_tuple) - 1)
            ):
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: native suffix rows are not sorted; refusing to reorder"
                )
            suffix_position_rows.append(
                native_suffix_positions.reshape(1, -1)
            )
            self_conditioning = self.lifecycle.self_conditioning_inputs(
                rid,
                engine_positions=EngineSpan.make(
                    rid,
                    suffix_positions_tuple,
                    source="engine.decoder_positions",
                ),
            )
            decode_requests.append(
                NativePackedRequestPlan(
                    identity=identity,
                    rid=rid,
                    decoder_positions=suffix_positions_tuple,
                    relative_positions=tuple(
                        position - len(true_prompt)
                        for position in suffix_positions_tuple
                    ),
                    token_ids=canvas_suffix_ids,
                    encoder_cache=self.lifecycle.encoder_kv_handle(rid),
                    self_conditioning=self_conditioning,
                    block_origin=max(0, int(request_positions[-1]) + 1 - self.block_length),
                    source="engine.prefill_decoder_suffix",
                )
            )

        suffix_token_ids = torch.cat(
            [request.token_ids for request in decode_requests], dim=0
        ).unsqueeze(0)
        suffix_positions = torch.cat(suffix_position_rows, dim=1)
        suffix_q_starts = torch.cumsum(
            torch.tensor([request.q_len for request in decode_requests]), 0
        ) - torch.tensor([request.q_len for request in decode_requests])
        decode_plan = NativePackedDecodePlan(
            requests=tuple(decode_requests),
            token_ids=suffix_token_ids,
            positions=suffix_positions,
            q_starts=tuple(int(value) for value in suffix_q_starts.tolist()),
            encoder_lengths=tuple(
                len(request.true_prompt_ids) for request in requests
            ),
            encoder_cache=self._pack_encoder_caches(decode_requests),
            self_conditioning_logits=None,
            self_conditioning_mask=None,
            source="engine.prefill_decoder_suffix",
        )
        self._last_paged_kv_audit["hf_cache_source"] = (
            "packed_lifecycle_dynamic_cache"
        )
        return NativePackedPrefillPlan(
            requests=tuple(requests),
            original_token_ids=token_ids.unsqueeze(0),
            original_positions=positions.unsqueeze(0),
            original_q_starts=q_starts,
            original_q_lengths=tuple(int(value) for value in q_seqlens),
            decode_plan=decode_plan,
        )

    # ------------------------------------------------------------------
    # Registered model-slot hooks
    # ------------------------------------------------------------------
    def decode_plan(
        self,
        context: Any,
        past_key_values: Any = None,
    ) -> NativePackedDecodePlan:
        self._audit_native_kv(past_key_values, context)
        identities = self.identities(getattr(context, "model_metas", None))
        ids = torch.as_tensor(context.input_ids, dtype=torch.long)
        positions = torch.as_tensor(context.position_ids, dtype=torch.long)
        if ids.ndim == 2 and ids.shape[0] == 1:
            ids = ids[0]
        if positions.ndim == 2 and positions.shape[0] == 1:
            positions = positions[0]
        if ids.ndim != 1 or positions.ndim != 1 or ids.numel() != positions.numel():
            raise OptimusGemmaModelBridgeError(
                "native decoder token/position rows are not aligned"
            )
        q_seqlens = torch.as_tensor(
            getattr(context, "q_seqlens", [ids.numel()]),
            dtype=torch.long,
        ).flatten().tolist()
        if sum(q_seqlens) != int(ids.numel()) or any(length <= 0 for length in q_seqlens):
            raise OptimusGemmaModelBridgeError(
                f"native q_seqlens {q_seqlens!r} disagree with {ids.numel()} Q rows"
            )
        if len(q_seqlens) != len(identities):
            raise OptimusGemmaModelBridgeError(
                "native request IDs and q_seqlens are not aligned"
            )
        q_starts = torch.cumsum(torch.tensor(q_seqlens), 0) - torch.tensor(q_seqlens)
        q_starts = tuple(int(value) for value in q_starts.tolist())
        lengths = getattr(context, "history_lengths", None)
        history_lengths = [] if lengths is None else torch.as_tensor(lengths).flatten().tolist()
        requests: list[NativePackedRequestPlan] = []
        cursor = 0
        for identity, q_len, q_start in zip(
            identities, q_seqlens, q_starts, strict=True
        ):
            rid = native_rid(identity)
            request_ids = ids[q_start:q_start + q_len]
            request_positions = positions[q_start:q_start + q_len]
            native_positions = tuple(
                int(value) for value in request_positions.tolist()
            )
            if (
                any(
                    native_positions[index] >= native_positions[index + 1]
                    for index in range(len(native_positions) - 1)
                )
            ):
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: native selected positions must be sorted"
                )
            enc_len = self.active_block_origin(identity)
            origin = int(history_lengths[len(requests)]) if history_lengths else enc_len
            if origin != enc_len and not (
                enc_len == self.prompt_length(identity) and
                origin == (enc_len // self.block_length) * self.block_length
            ) and not (enc_len == self.prompt_length(identity) and origin + self.block_length == enc_len):
                raise OptimusGemmaModelBridgeError(f"{rid!r}: native history {origin} incompatible with encoder {enc_len}")
            if any(
                position < origin or position >= origin + self.block_length
                for position in native_positions
            ):
                raise OptimusGemmaModelBridgeError(
                    f"{rid!r}: native decoder positions are outside active block "
                    f"[{origin}, {origin + self.block_length}); "
                    f"selected={native_positions}, prompt={self.prompt_length(identity)}, "
                    f"native_history={history_lengths}, q_lengths={q_seqlens}"
                )
            relative = tuple(position - origin for position in native_positions)
            # Model expression: LMDeploy may provide configured placeholder IDs
            # for masked rows.  DiffusionGemma upstream uses a random vocabulary
            # canvas; adapter._make_views only slices rows.  Map exactly the
            # native selected positions through this request's current canvas.
            prompt_end = self.prompt_length(identity)
            prompt_count = sum(p < prompt_end for p in native_positions)
            canvas_tokens = torch.cat((
                request_ids[:prompt_count],
                self.canvas_inputs(identity, tuple(p - prompt_end for p in native_positions[prompt_count:])),
            ))
            context_tokens = tuple(
                int(value) for value in request_ids.tolist()
            )
            self._last_input_expression_audit[identity] = {
                "phase": "decode",
                "source": "request_local_canvas",
                "native_context_tokens": context_tokens,
                "model_input_tokens": tuple(
                    int(value) for value in canvas_tokens.tolist()
                ),
                "native_positions": native_positions,
                "native_context_uniform": len(set(context_tokens)) <= 1,
                "context_tokens_forwarded": False,
            }
            cache = self.lifecycle.encoder_kv_handle(rid)
            encoder_length = int(cache.get_seq_length())
            self_conditioning = self.lifecycle.self_conditioning_inputs(
                rid,
                engine_positions=EngineSpan.make(
                    rid,
                    native_positions,
                    source="engine.decoder_positions",
                ),
            )
            requests.append(
                NativePackedRequestPlan(
                    identity=identity,
                    rid=rid,
                    decoder_positions=native_positions,
                    relative_positions=relative,
                    token_ids=canvas_tokens,
                    encoder_cache=cache,
                    self_conditioning=self_conditioning,
                    block_origin=origin,
                    source="native.decoder_positions",
                )
            )
            cursor += q_len
        if cursor != int(ids.numel()):
            raise OptimusGemmaModelBridgeError(
                "packed request spans do not cover all native Q rows"
            )
        packed_cache = self._pack_encoder_caches(requests)
        sc_logits, sc_mask = self._pack_self_conditioning(requests)
        model_token_ids = torch.cat(
            [request.token_ids for request in requests], dim=0
        ).unsqueeze(0)
        self._last_paged_kv_audit["hf_cache_source"] = "packed_lifecycle_dynamic_cache"
        return NativePackedDecodePlan(
            requests=tuple(requests),
            token_ids=model_token_ids,
            positions=positions,
            q_starts=q_starts,
            encoder_lengths=tuple(
                int(request.encoder_cache.get_seq_length())
                for request in requests
            ),
            encoder_cache=packed_cache,
            self_conditioning_logits=sc_logits,
            self_conditioning_mask=sc_mask,
            source="native.decoder_positions",
            native_sampling_rows=getattr(
                getattr(context, "source_inputs", None), "processing_mask_row_indices", None
            ),
        )

    def _audit_native_kv(self, past_key_values: Any, context: Any) -> None:
        """Quarantine native paged cache/block tables from the HF path."""
        block_offsets = getattr(context, "block_offsets", None)
        sentinel_count = 0
        if isinstance(block_offsets, torch.Tensor) and block_offsets.numel():
            sentinel_count = int(
                torch.count_nonzero(block_offsets < 0).item()
            )
        self._last_paged_kv_audit = {
            "owner": self.optimus_kv_cache_owner,
            "native_cache_seen": past_key_values is not None,
            "native_cache_type": type(past_key_values).__name__,
            "native_cache_forwarded": False,
            "block_table_seen": block_offsets is not None,
            "paged_sentinel_count": sentinel_count,
            "block_table_forwarded": False,
            "hf_cache_source": None,
        }

    def hf_kv_ownership_proof(self) -> dict[str, Any]:
        """Static and last-call evidence for HF-owned Optimus Gemma KV."""
        return {
            "declared_owner": self.optimus_kv_cache_owner,
            "last_paged_kv_audit": dict(self._last_paged_kv_audit),
            "encoder_cache_type": type(self.lifecycle._states).__name__,
            "native_paged_cache_forwarded": (
                self._last_paged_kv_audit["native_cache_forwarded"]
            ),
            "paged_sentinels_forwarded": (
                self._last_paged_kv_audit["paged_sentinel_count"] > 0
                and self._last_paged_kv_audit["block_table_forwarded"]
            ),
        }

    def _pack_encoder_caches(
        self,
        requests: Sequence[NativePackedRequestPlan],
    ):
        """Concatenate per-rid encoder caches in native request order."""
        from transformers.cache_utils import DynamicCache

        if not requests:
            raise OptimusGemmaModelBridgeError("cannot pack an empty request batch")
        caches = [request.encoder_cache for request in requests]
        layer_counts = {len(cache.layers) for cache in caches}
        if len(layer_counts) != 1:
            raise OptimusGemmaModelBridgeError(
                f"encoder cache layer counts differ: {layer_counts!r}"
            )
        packed = DynamicCache()
        for layer_index in range(layer_counts.pop()):
            keys = [cache.layers[layer_index].keys for cache in caches]
            values = [cache.layers[layer_index].values for cache in caches]
            reference = keys[0]
            if any(
                (key.shape[1], key.shape[3])
                != (reference.shape[1], reference.shape[3])
                for key in keys
            ):
                raise OptimusGemmaModelBridgeError(
                    f"layer {layer_index}: per-rid encoder head geometry differs"
                )
            packed_key = torch.cat(keys, dim=2)
            packed_value = torch.cat(values, dim=2)
            packed.update(packed_key, packed_value, layer_index)
        expected = sum(
            int(request.encoder_cache.get_seq_length()) for request in requests
        )
        if int(packed.get_seq_length()) != expected:
            raise OptimusGemmaModelBridgeError(
                f"packed encoder cache length {packed.get_seq_length()} != {expected}"
            )
        return packed

    @staticmethod
    def _pack_self_conditioning(requests: Sequence[NativePackedRequestPlan]):
        visited_rows = []
        total_q = sum(request.q_len for request in requests)
        for request in requests:
            visited_rows.extend(request.self_conditioning.visited)
        if not any(visited_rows):
            return None, None
        reference = next(
            request.self_conditioning.logits
            for request in requests
            if request.self_conditioning.logits is not None
        )
        mask = torch.tensor(
            [visited_rows],
            dtype=torch.bool,
            device=reference.device,
        )
        logits = torch.zeros(
            (1, total_q, reference.shape[-1]),
            dtype=reference.dtype,
            device=reference.device,
        )
        cursor = 0
        for request in requests:
            if request.self_conditioning.logits is not None:
                logits[
                    :, cursor:cursor + request.q_len, :
                ] = request.self_conditioning.logits
            cursor += request.q_len
        return logits, mask

    def _make_views(self, input_ids, position_ids, q_seqlens, q_start_loc,
                    block_offsets, history_lengths):
        """Split one packed native batch without forcing contiguous positions."""
        plan = self._active_plan
        if plan is None:
            return super()._make_views(
                input_ids, position_ids, q_seqlens, q_start_loc,
                block_offsets, history_lengths,
            )
        try:
            from .packed_batch import PackedRequestView
        except ImportError:
            from optimus_packed import PackedRequestView

        ids = torch.as_tensor(input_ids).flatten().tolist()
        positions = torch.as_tensor(position_ids).flatten().tolist()
        if (
            tuple(ids) != tuple(plan.token_ids.flatten().tolist())
            or tuple(positions) != tuple(plan.positions.flatten().tolist())
        ):
            raise OptimusGemmaModelBridgeError(
                "packed batch changed under the active native decode plan"
            )
        views = []
        for index, (request, q_start) in enumerate(
            zip(plan.requests, plan.q_starts, strict=True)
        ):
            end = q_start + request.q_len
            views.append(
                PackedRequestView(
                    index=index,
                    total=len(ids),
                    q_start=q_start,
                    q_len=request.q_len,
                    input_ids=torch.as_tensor(
                        ids[q_start:end], dtype=torch.long
                    ),
                    position_ids=torch.as_tensor(
                        positions[q_start:end], dtype=torch.long
                    ),
                    history_len=plan.encoder_lengths[index],
                    block_table=(
                        block_offsets[index]
                        if block_offsets is not None
                        else None
                    ),
                )
            )
        return tuple(views)

    def _packed_cache(self, past_key_values, views, block_size):
        """Use the bridge's already packed per-rid encoder cache."""
        plan = self._active_plan
        if isinstance(plan, NativePackedDecodePlan):
            histories = [view.history_len for view in views]
            if tuple(histories) != plan.encoder_lengths:
                raise OptimusGemmaModelBridgeError(
                    f"packed view histories {histories!r} != native plan "
                    f"{plan.encoder_lengths!r}"
                )
            total = int(plan.encoder_cache.get_seq_length())
            if total != sum(plan.encoder_lengths):
                raise OptimusGemmaModelBridgeError(
                    "packed encoder cache length changed under native plan"
                )
            if past_key_values is not plan.encoder_cache:
                raise OptimusGemmaModelBridgeError(
                    "packed encoder cache changed under native plan"
                )
            valid = torch.ones(
                (1, total), dtype=torch.bool,
                device=plan.encoder_cache.layers[0].keys.device,
            )
            return plan.encoder_cache, valid
        return super()._packed_cache(past_key_values, views, block_size)

    def prepare_inputs_for_generation(
        self,
        past_key_values,
        inputs_embeds=None,
        context=None,
        **kwargs,
    ):
        if context is None:
            raise OptimusGemmaModelBridgeError("native StepContext is required")
        if not bool(getattr(context, "is_decoding", True)):
            prefill = self.prefill_from_context(context, past_key_values)
            decode = prefill.decode_plan
            return dict(
                input_ids=decode.token_ids,
                position_ids=decode.positions,
                past_key_values=decode.encoder_cache,
                attn_metadata=context.attn_metadata,
                self_conditioning_logits=None,
                self_conditioning_mask=None,
                decoder_attention_mask=None,
                q_seqlens=[request.q_len for request in decode.requests],
                q_start_loc=list(decode.q_starts),
                block_offsets=None,
                history_lengths=list(decode.encoder_lengths),
                block_size=None,
                _optimus_prefill_plan=prefill,
            )
        prepared = super().prepare_inputs_for_generation(
            past_key_values,
            inputs_embeds=inputs_embeds,
            context=context,
        )
        plan = self.decode_plan(context, past_key_values)
        prepared["_optimus_plan"] = plan
        prepared["input_ids"] = plan.token_ids
        prepared["position_ids"] = plan.positions
        prepared["past_key_values"] = plan.encoder_cache
        prepared["block_offsets"] = None
        prepared["history_lengths"] = list(plan.encoder_lengths)
        prepared["q_seqlens"] = [
            request.q_len for request in plan.requests
        ]
        prepared["q_start_loc"] = list(plan.q_starts)
        prepared["self_conditioning_logits"] = (
            plan.self_conditioning_logits
        )
        prepared["self_conditioning_mask"] = plan.self_conditioning_mask
        return prepared

    def _forward_native_packed_plan(
        self,
        plan: NativePackedDecodePlan,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: Any,
        **kwargs,
    ):
        """Run exactly one packed HF decoder call with per-rid resident KV."""
        # GraphRunner needs the native page table before calling this method.
        # The packed decoder uses request-local KV and the plan's row spans.
        kwargs.pop("attn_metadata", None)
        if plan.encoder_cache is not past_key_values:
            raise OptimusGemmaModelBridgeError(
                "forward past_key_values changed under native plan"
            )
        if (
            tuple(int(value) for value in input_ids.flatten().tolist())
            != tuple(plan.token_ids.flatten().tolist())
        ):
            raise OptimusGemmaModelBridgeError(
                "decoder tokens changed under native plan "
                f"(input={tuple(input_ids.flatten().tolist())}, "
                f"plan={tuple(plan.token_ids.flatten().tolist())})"
            )
        if (
            tuple(int(value) for value in position_ids.flatten().tolist())
            != tuple(plan.positions.flatten().tolist())
        ):
            raise OptimusGemmaModelBridgeError(
                "decoder positions changed under native plan"
            )
        if kwargs.get("self_conditioning_logits") is not None:
            if (
                kwargs["self_conditioning_logits"]
                is not plan.self_conditioning_logits
            ):
                raise OptimusGemmaModelBridgeError(
                    "self-conditioning changed under native plan"
                )
        self._bridge_depth += 1
        try:
            spans = []
            cursor_q = 0
            cursor_kv = 0
            for request, encoder_length in zip(
                plan.requests, plan.encoder_lengths, strict=True
            ):
                bank = self.ensure_bank(request.identity)
                bank.begin(
                    request.decoder_positions,
                    bank.canvas_origin if bank.live else request.block_origin,
                    device=plan.token_ids.device,
                    causal=True,
                )
                end = cursor_q + request.q_len
                spans.append(
                    PackedRequestSpan(
                        identity=request.identity,
                        bank=bank,
                        q_start=cursor_q,
                        q_end=end,
                        encoder_start=cursor_kv,
                        encoder_end=cursor_kv + encoder_length,
                    )
                )
                cursor_q = end
                cursor_kv += encoder_length
            packed_bank = PackedWaveKV(spans)
            packed_kv = int(plan.encoder_cache.get_seq_length())
            required_mask_elements = plan.total_q * (packed_kv + plan.total_q)
            budget = int(self.mask_element_budget)
            if required_mask_elements > budget:
                raise OptimusGemmaModelBridgeError(
                    "packed resident mask would require "
                    f"{required_mask_elements} elements, above the configured "
                    f"budget {budget}; refusing allocation instead of "
                    "silently serializing requests or risking OOM"
                )
            self._active_plan = plan
            try:
                with packed_wave_attention(self.model, packed_bank):
                    hidden = super().forward(
                        input_ids,
                        position_ids,
                        past_key_values,
                        **kwargs,
                    )
            finally:
                self._active_plan = None
            layer_count = len(self.model.model.decoder.layers)
            if any(
                len(span.bank.visited) != layer_count
                for span in packed_bank.spans
            ):
                raise OptimusGemmaModelBridgeError(
                    "sparse forward did not project every decoder layer"
                )
        finally:
            self._bridge_depth -= 1
        return hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values=None,
        **kwargs,
    ):
        plan: NativePackedDecodePlan | None = kwargs.pop("_optimus_plan", None)
        prefill_plan: NativePackedPrefillPlan | None = kwargs.pop(
            "_optimus_prefill_plan", None
        )
        if prefill_plan is not None:
            decode = prefill_plan.decode_plan
            suffix_hidden = self._forward_native_packed_plan(
                decode,
                input_ids,
                position_ids,
                past_key_values,
                **kwargs,
            )
            reference = self.model.model.decoder.embed_tokens.weight
            full_hidden = torch.zeros(
                (1, prefill_plan.original_token_ids.numel(), reference.shape[1]),
                dtype=suffix_hidden.dtype,
                device=suffix_hidden.device,
            )
            suffix_cursor = 0
            for request, original_start, original_length in zip(
                prefill_plan.requests,
                prefill_plan.original_q_starts,
                prefill_plan.original_q_lengths,
                strict=True,
            ):
                prompt_length = len(request.true_prompt_ids)
                original_start += prompt_length
                original_count = original_length - prompt_length
                original_end = original_start + original_count
                suffix_end = suffix_cursor + original_count
                full_hidden[
                    :, original_start:original_end, :
                ] = suffix_hidden[:, suffix_cursor:suffix_end, :]
                suffix_cursor = suffix_end
            if suffix_cursor != int(suffix_hidden.shape[1]):
                raise OptimusGemmaModelBridgeError(
                    "native prefill suffix mapping did not consume all rows"
                )
            self._report_decoder(
                phase="prefill",
                decoder_rows=int(decode.total_q),
                encoder_rows=int(prefill_plan.prompt_encoder_rows),
                m2t=None,
                rows_by_seq=self._rows_by_seq(decode.requests),
            )
            self._pending = ("prefill", prefill_plan, full_hidden, suffix_hidden)
            return full_hidden

        if plan is None:
            return super().forward(
                input_ids,
                position_ids,
                past_key_values,
                **kwargs,
            )
        hidden = self._forward_native_packed_plan(
            plan,
            input_ids,
            position_ids,
            past_key_values,
            **kwargs,
        )
        # Report after the physical HF decoder has returned successfully, while
        # ModelForwardTap is still inside the wrapped model_forward boundary.
        self._report_decoder(
            phase="decode",
            decoder_rows=int(plan.total_q),
            encoder_rows=0,
            m2t=None,
            rows_by_seq=self._rows_by_seq(plan.requests),
        )
        self._pending = ("decode", plan, hidden)
        return hidden

    def get_logits(self, hidden_states: torch.Tensor):
        pending = self._pending
        if pending is None:
            return super().get_logits(hidden_states)
        kind = pending[0]
        if kind == "prefill":
            _, prefill_plan, full_hidden, suffix_hidden = pending
            native_rows = None
            if hidden_states is not full_hidden:
                # Native DLLM slice_outputs gathers the last physical block
                # per request before calling get_logits on prefill.
                pieces = []
                for start, length in zip(prefill_plan.original_q_starts,
                                         prefill_plan.original_q_lengths, strict=True):
                    if length < self.block_length and len(prefill_plan.requests) > 1:
                        raise OptimusGemmaModelBridgeError("short native batched prefill")
                    end = start + length
                    pieces.append(torch.arange(max(start, end - self.block_length), end,
                                               device=full_hidden.device))
                native_rows = torch.cat(pieces)
                if not torch.equal(hidden_states, full_hidden.index_select(1, native_rows)):
                    raise OptimusGemmaModelBridgeError(
                        "native prefill hidden states differ from the original block-tail rows"
                    )
            suffix_logits = super().get_logits(suffix_hidden)
            if suffix_logits.ndim != 3 or suffix_logits.shape[0] != 1:
                raise OptimusGemmaModelBridgeError(
                    f"native suffix logits must be [1,Q,vocab], got "
                    f"{tuple(suffix_logits.shape)}"
                )
            reference = self.model.model.decoder.embed_tokens.weight
            full_logits = torch.zeros(
                (
                    1,
                    prefill_plan.original_token_ids.numel(),
                    suffix_logits.shape[-1],
                ),
                dtype=suffix_logits.dtype,
                device=suffix_logits.device,
            )
            suffix_cursor = 0
            for request, original_start, original_length in zip(
                prefill_plan.requests,
                prefill_plan.original_q_starts,
                prefill_plan.original_q_lengths,
                strict=True,
            ):
                prompt_length = len(request.true_prompt_ids)
                original_start += prompt_length
                original_count = original_length - prompt_length
                original_end = original_start + original_count
                suffix_end = suffix_cursor + original_count
                full_logits[
                    :, original_start:original_end, :
                ] = suffix_logits[:, suffix_cursor:suffix_end, :]
                self.lifecycle.observe_decoder(
                    request.rid,
                    engine_positions=EngineSpan.make(
                        request.rid,
                        next(
                            packed_request.decoder_positions
                            for packed_request in prefill_plan.decode_plan.requests
                            if packed_request.identity == request.identity
                        ),
                        source="engine.decoder_positions",
                    ),
                    logits=suffix_logits[0, suffix_cursor:suffix_end],
                )
                suffix_cursor = suffix_end
            if suffix_cursor != int(suffix_logits.shape[1]):
                raise OptimusGemmaModelBridgeError(
                    "native prefill suffix logits did not consume all rows"
                )
            self._pending = None
            return full_logits if native_rows is None else full_logits.index_select(1, native_rows)

        _, plan, pending_hidden = pending
        rows = plan.native_sampling_rows
        if rows is None and hidden_states is not pending_hidden:
            raise OptimusGemmaModelBridgeError(
                "get_logits called with a foreign native decoder hidden state"
            )
        if rows is not None:
            if rows.ndim != 1 or hidden_states.shape != (
                1, rows.numel(), pending_hidden.shape[-1]
            ) or not torch.equal(hidden_states, pending_hidden.index_select(1, rows)):
                raise OptimusGemmaModelBridgeError(
                    "native sampling hidden states differ from processing_mask_row_indices"
                )
        # Gemma's next decoder invocation conditions on the physical decoder
        # rows. Optimus samples only its original sub-selection of those rows.
        logits = super().get_logits(pending_hidden)
        if logits.ndim != 3 or logits.shape[0] != 1:
            raise OptimusGemmaModelBridgeError(
                f"native logits must be [1,Q,vocab], got {tuple(logits.shape)}"
            )
        self._pending = None
        cursor = 0
        for request in plan.requests:
            self.lifecycle.observe_decoder(
                request.rid,
                engine_positions=EngineSpan.make(
                    request.rid,
                    request.decoder_positions,
                    source="engine.decoder_positions",
                ),
                logits=logits[0, cursor:cursor + request.q_len],
            )
            cursor += request.q_len
        return logits if rows is None else logits.index_select(1, rows)


def model_registration_target(
    module: str = "lmdeploy.pytorch.models.optimus_gemma_model_bridge",
) -> str:
    """Return the outer subclass intended for MODULE_MAP; no map is mutated."""
    return f"{module}.OptimusGemmaModelBridge"
