"""Host-side DiffusionGemma 26B / B=256 contract for Mixed-Q SGLang.

This is deliberately only a first-stage host contract:

* parse the real ``DiffusionGemmaForBlockDiffusion`` text configuration;
* expose the per-layer encoder/decoder attention semantics that any executor
  must preserve;
* validate a bounded B=256 receipt whose field names mirror
  :mod:`bdlm_serving.runtime.mixedq_plan`;
* pack a sparse (or explicitly labelled dense-reference) plan with per-layer
  KV read maps, U holes, resident reuse, and dirty-write debt; and
* fail closed when asked to execute through the pinned SGLang checkout.

It does **not** register a model, allocate GPU memory, run a forward pass,
decode a canvas, implement the encoder/decoder loop, or claim that SGLang can
execute DiffusionGemma.  The runtime blockers are reported by
``preflight_config`` and are intentional.

A separate :mod:`bdlm_serving.runtime.mixedq_gemma_reference` module provides
the real GPU HF/frozen-decoder B=256 oracle and selected-row precision/timing
evidence.  That reference is explicitly **not** an SGLang forward and does not
change this module's fail-closed execution boundary.

The important model facts used here were read from the checkpoint config and
the vendored Transformers 5.12 modeling code on ``n164`` (read-only):

* ``DiffusionGemmaForBlockDiffusion`` is an encoder/decoder model.  The text
  encoder is causal for ``use_bidirectional_attention == "vision"``; the
  decoder is always non-causal over the canvas and reads the encoder KV cache.
* Global/full layers use ``head_dim=512`` and 2 KV heads; sliding layers use
  ``head_dim=256`` and 8 KV heads.  The model applies q/k/v RMSNorm and uses
  attention scale ``1.0``.
* The frozen sparse request projects only the selected Q rows.  Its WaveKV
  bank writes those selected rows' K/V at every decoder layer and reuses the
  stored K/V of previously initialized rows.  Uninitialized (U) holes are
  absent, not zero-filled; dirty rows are mandatory writes.  Same-block
  attention is bidirectional over the live set, while head/tail visibility is
  block-causal (a head cannot read a later tail; a tail can read the head).
  A dense reference that writes all 256 rows is accepted only with an explicit
  ``dense_reference`` label; it is not the frozen sparse execution contract.
* The decoder never appends to the persistent encoder KV cache.  A later
  accepted canvas is encoded by a separate encoder forward.

The receipt uses the same field names as
``mixedq_plan.RequestReceipt``/``MixedQReceipt`` and reuses its
``ResidentSlot``/``WriteSlot``/``TailState``/``QCheck`` vocabulary.  Its
``writes`` field covers the selected Q rows in the frozen sparse mode.  If a
caller supplies a full-canvas write set instead, the plan is labelled
``dense_reference`` and must not be described as the frozen sparse request.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence, Tuple
from weakref import WeakValueDictionary

from .mixedq_plan import (
    CrossRequestAlias,
    IllegalQLegality,
    MalformedReceipt,
    MixedQPlanError,
    PlanLimitExceeded,
    QCheck,
    QLegality,
    ResidentSlot,
    TailState,
    UnknownQLegality,
    WriteSlot,
)


GEMMA_MODEL_ID = "diffusiongemma26b"
GEMMA_DYNAMIC_CONTRACT = "gemma-dynamic-v1"
GEMMA_BLOCK = 256
GEMMA_TIERS = (32, 64, 128, 256, 512)
GEMMA_TIER_LABELS = ("B/8", "B/4", "B/2", "B", "2B")
GEMMA_SPARSE = "sparse"
GEMMA_DENSE_REFERENCE = "dense_reference"
GEMMA_BLOCK_CAUSAL = "block_causal"
GEMMA_MAX_QUERY_ROWS = 8192
GEMMA_MAX_WRITE_ROWS = 65536

_LAYER_TYPES = ("sliding_attention", "full_attention")
_KNOWN_ARCHITECTURES = ("DiffusionGemmaForBlockDiffusion",)
_KNOWN_MODEL_TYPE = "diffusion_gemma"
_KNOWN_TEXT_MODEL_TYPE = "diffusion_gemma_text"
_KNOWN_FULL_LAYER_INDICES = (5, 11, 17, 23, 29)
_KNOWN_NUM_LAYERS = 30
_KNOWN_CANVAS = 256
_KNOWN_HIDDEN = 2816
_KNOWN_VOCAB = 262144
_KNOWN_Q_HEADS = 16
_KNOWN_KV_HEADS = 8
_KNOWN_GLOBAL_KV_HEADS = 2
_KNOWN_HEAD_DIM = 256
_KNOWN_GLOBAL_HEAD_DIM = 512
_KNOWN_SLIDING_WINDOW = 1024
_KNOWN_MOE_INTERMEDIATE = 704
_KNOWN_NUM_EXPERTS = 128
_KNOWN_TOP_K_EXPERTS = 8
_KNOWN_SOFTCAP = 30.0
_KNOWN_EOS = (1, 106)
_KNOWN_PAD = 0


class GemmaSupportError(MixedQPlanError):
    """A Gemma host-contract/plan request is outside the modelled scope."""


class UnsupportedGemmaTier(GemmaSupportError):
    """The requested B=256 tier is not executable in this first stage."""


class UnsupportedGemmaSemantics(GemmaSupportError):
    """The receipt requires semantics the first-stage plan does not model."""


class UnsupportedGemmaArchitecture(ValueError):
    """The supplied checkpoint config is not the verified host contract."""


class GemmaExecutionBlocked(RuntimeError):
    """The pinned SGLang checkout cannot execute DiffusionGemma."""


class MissingDirtyWrites(MalformedReceipt):
    """A dirty canvas row was not selected for its mandatory KV refresh."""


def _is_int(value: object) -> bool:
    return type(value) is int


def _need_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if not _is_int(value):
        raise UnsupportedGemmaArchitecture(f"{name} must be an int")
    if minimum is not None and value < minimum:
        raise UnsupportedGemmaArchitecture(f"{name} must be >= {minimum}")
    return value


def _need_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UnsupportedGemmaArchitecture(f"{name} must be a number")
    return float(value)


def _need_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise UnsupportedGemmaArchitecture(f"{name} must be a bool")
    return value


def _need_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise UnsupportedGemmaArchitecture(f"{name} must be a non-empty str")
    return value


def _as_tuple(name: str, value: Sequence[Any]) -> Tuple[Any, ...]:
    if isinstance(value, (str, bytes)):
        raise MalformedReceipt(f"{name} must be a sequence, not a string")
    try:
        return tuple(value)
    except TypeError as exc:
        raise MalformedReceipt(f"{name} must be an iterable") from exc


def q_tiers(block_size: int = GEMMA_BLOCK) -> Tuple[int, ...]:
    """Return the registered DiffusionGemma B=256 tiers."""

    if block_size != GEMMA_BLOCK:
        raise MalformedReceipt(
            "This sidecar models DiffusionGemma B=256 only; other blocks are not invented"
        )
    return GEMMA_TIERS


def q_tier_label(requested_q: int, block_size: int = GEMMA_BLOCK) -> str:
    """Return the normalized tier label for a requested Q."""

    tiers = q_tiers(block_size)
    if not _is_int(requested_q) or requested_q not in tiers:
        raise MalformedReceipt(f"Unregistered DiffusionGemma physical Q tier: {requested_q!r}")
    return GEMMA_TIER_LABELS[tiers.index(requested_q)]


@dataclass(frozen=True)
class GemmaLayerSemantics:
    """One text layer's encoder/decoder attention contract.

    ``encoder_is_causal`` follows HF's ``use_bidirectional_attention`` flag.
    The decoder is non-causal within one 256-token canvas; the frozen head/tail
    contract is block-causal.  ``sliding_window`` is the configured
    exclusive/inclusive window used by HF; the decoder's encoder-KV slice is
    one token shorter than the causal encoder window in the non-compiled HF
    path (``sliding_window - 1`` encoder tokens plus the live canvas set).
    """

    index: int
    layer_type: str
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    sliding_window: int | None
    encoder_is_causal: bool
    decoder_is_causal: bool
    decoder_reads_encoder_kv: bool
    decoder_updates_encoder_kv: bool
    q_norm: bool
    k_norm: bool
    v_norm: bool
    attention_scale: float
    rope_type: str
    rope_theta: float
    partial_rotary_factor: float
    decoder_reads_all_live_canvas_kv: bool = True
    canvas_visibility: str = GEMMA_BLOCK_CAUSAL
    same_block_bidirectional: bool = True
    canvas_non_causal: bool = True

    def __post_init__(self) -> None:
        if self.index < 0:
            raise UnsupportedGemmaArchitecture("layer index must be non-negative")
        if self.layer_type not in _LAYER_TYPES:
            raise UnsupportedGemmaArchitecture(f"unknown layer type: {self.layer_type!r}")
        for name in ("head_dim", "num_q_heads", "num_kv_heads"):
            if getattr(self, name) < 1:
                raise UnsupportedGemmaArchitecture(f"{name} must be positive")
        if self.num_q_heads % self.num_kv_heads:
            raise UnsupportedGemmaArchitecture("q heads must be divisible by KV heads")
        if self.sliding_window is not None and self.sliding_window < 2:
            raise UnsupportedGemmaArchitecture("sliding_window must be >= 2")
        if not (self.q_norm and self.k_norm and self.v_norm):
            raise UnsupportedGemmaArchitecture(
                "DiffusionGemma text attention always applies q/k/v RMSNorm"
            )
        if not math.isclose(self.attention_scale, 1.0):
            raise UnsupportedGemmaArchitecture(
                "DiffusionGemma text attention uses scale 1.0, not head_dim**-0.5"
            )
        if self.decoder_is_causal:
            raise UnsupportedGemmaArchitecture(
                "DiffusionGemma decoder canvas attention is non-causal"
            )
        if not self.decoder_reads_encoder_kv or self.decoder_updates_encoder_kv:
            raise UnsupportedGemmaArchitecture(
                "DiffusionGemma decoder reads but does not update the encoder KV cache"
            )
        if not self.decoder_reads_all_live_canvas_kv:
            raise UnsupportedGemmaArchitecture(
                "the sparse contract still reads every live canvas K/V row; "
                "uninitialized holes are absent, not silently ignored"
            )
        if self.canvas_visibility != GEMMA_BLOCK_CAUSAL:
            raise UnsupportedGemmaArchitecture(
                "only the frozen block-causal head/tail visibility is modelled; "
                f"got {self.canvas_visibility!r}"
            )
        if not self.same_block_bidirectional or not self.canvas_non_causal:
            raise UnsupportedGemmaArchitecture(
                "same-block canvas attention must be bidirectional/non-causal"
            )

    @property
    def is_sliding(self) -> bool:
        return self.layer_type == "sliding_attention"

    @property
    def is_full(self) -> bool:
        return self.layer_type == "full_attention"

    def encoder_window_start(self, encoder_len: int) -> int:
        """First visible encoder position for the causal encoder layer."""

        if encoder_len < 0:
            raise ValueError("encoder_len must be non-negative")
        if self.is_full:
            return 0
        return max(0, encoder_len - int(self.sliding_window))

    def decoder_encoder_window_start(self, encoder_len: int) -> int:
        """First visible encoder position for the non-causal decoder layer.

        HF's non-compiled ``create_diffusion_decoder_attention_mask`` slices
        ``[valid_cache - sliding_window + 1, valid_cache)`` when the cache is
        full.  The whole 256-token canvas is appended separately.
        """

        if encoder_len < 0:
            raise ValueError("encoder_len must be non-negative")
        if self.is_full:
            return 0
        return max(0, encoder_len - (int(self.sliding_window) - 1))

    def encoder_visible_range(self, encoder_len: int) -> Tuple[int, int]:
        return self.encoder_window_start(encoder_len), encoder_len

    def decoder_encoder_visible_range(self, encoder_len: int) -> Tuple[int, int]:
        return self.decoder_encoder_window_start(encoder_len), encoder_len


@dataclass(frozen=True)
class GemmaArchitecture:
    """Verified text architecture parsed from a DiffusionGemma config."""

    architectures: Tuple[str, ...]
    model_type: str
    text_model_type: str
    canvas_length: int
    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    num_q_heads: int
    num_kv_heads: int
    num_global_kv_heads: int
    head_dim: int
    global_head_dim: int
    sliding_window: int
    layer_types: Tuple[str, ...]
    layers: Tuple[GemmaLayerSemantics, ...]
    use_bidirectional_attention: str | None
    final_logit_softcapping: float
    dtype: str
    tie_word_embeddings: bool
    eos_token_ids: Tuple[int, ...]
    pad_token_id: int | None
    num_experts: int | None
    top_k_experts: int | None
    moe_intermediate_size: int | None
    has_vision_tower: bool

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def full_layer_indices(self) -> Tuple[int, ...]:
        return tuple(i for i, layer in enumerate(self.layers) if layer.is_full)

    @property
    def sliding_layer_indices(self) -> Tuple[int, ...]:
        return tuple(i for i, layer in enumerate(self.layers) if layer.is_sliding)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "GemmaArchitecture":
        if not isinstance(config, Mapping):
            raise UnsupportedGemmaArchitecture("config must be a mapping")
        architectures = config.get("architectures")
        if isinstance(architectures, str):
            architectures = (architectures,)
        if not architectures:
            raise UnsupportedGemmaArchitecture("config.architectures is required")
        architectures = tuple(_need_str("architectures[]", a) for a in architectures)

        text = config.get("text_config")
        if not isinstance(text, Mapping):
            raise UnsupportedGemmaArchitecture("config.text_config must be a mapping")

        model_type = _need_str("model_type", config.get("model_type"))
        text_model_type = _need_str("text_config.model_type", text.get("model_type"))
        canvas = _need_int("canvas_length", config.get("canvas_length"), minimum=1)
        hidden = _need_int("text_config.hidden_size", text.get("hidden_size"), minimum=1)
        vocab = _need_int("text_config.vocab_size", text.get("vocab_size"), minimum=1)
        n_layers = _need_int(
            "text_config.num_hidden_layers", text.get("num_hidden_layers"), minimum=1
        )
        q_heads = _need_int("text_config.num_attention_heads",
                            text.get("num_attention_heads"), minimum=1)
        kv_heads = _need_int("text_config.num_key_value_heads",
                             text.get("num_key_value_heads"), minimum=1)
        global_kv_heads = _need_int(
            "text_config.num_global_key_value_heads",
            text.get("num_global_key_value_heads"),
            minimum=1,
        )
        head_dim = _need_int("text_config.head_dim", text.get("head_dim"), minimum=1)
        global_head_dim = _need_int(
            "text_config.global_head_dim", text.get("global_head_dim"), minimum=1
        )
        sliding_window = _need_int(
            "text_config.sliding_window", text.get("sliding_window"), minimum=2
        )
        layer_types = tuple(text.get("layer_types") or ())
        if len(layer_types) != n_layers:
            raise UnsupportedGemmaArchitecture(
                "text_config.layer_types length must equal num_hidden_layers"
            )
        if any(layer_type not in _LAYER_TYPES for layer_type in layer_types):
            raise UnsupportedGemmaArchitecture("unsupported layer type in layer_types")
        if layer_types[-1] != "full_attention":
            raise UnsupportedGemmaArchitecture("the last layer must be full_attention")

        rope_params = text.get("rope_parameters") or {}
        if not isinstance(rope_params, Mapping):
            raise UnsupportedGemmaArchitecture("text_config.rope_parameters must be a mapping")
        use_bidirectional = text.get("use_bidirectional_attention")
        if use_bidirectional is not None:
            use_bidirectional = _need_str(
                "text_config.use_bidirectional_attention", use_bidirectional
            )
        encoder_causal = use_bidirectional != "all"
        layers = []
        for index, layer_type in enumerate(layer_types):
            is_sliding = layer_type == "sliding_attention"
            params = rope_params.get(layer_type) or {}
            if not isinstance(params, Mapping):
                raise UnsupportedGemmaArchitecture(
                    f"rope_parameters[{layer_type!r}] must be a mapping"
                )
            rope_type = _need_str(
                f"rope_parameters[{layer_type!r}].rope_type",
                params.get("rope_type", "default"),
            )
            rope_theta = _need_number(
                f"rope_parameters[{layer_type!r}].rope_theta",
                params.get("rope_theta", 10000.0),
            )
            partial = _need_number(
                f"rope_parameters[{layer_type!r}].partial_rotary_factor",
                params.get("partial_rotary_factor", 1.0),
            )
            layers.append(
                GemmaLayerSemantics(
                    index=index,
                    layer_type=layer_type,
                    head_dim=head_dim if is_sliding else global_head_dim,
                    num_q_heads=q_heads,
                    num_kv_heads=kv_heads if is_sliding else global_kv_heads,
                    sliding_window=sliding_window if is_sliding else None,
                    encoder_is_causal=encoder_causal,
                    decoder_is_causal=False,
                    decoder_reads_encoder_kv=True,
                    decoder_updates_encoder_kv=False,
                    q_norm=True,
                    k_norm=True,
                    v_norm=True,
                    attention_scale=1.0,
                    rope_type=rope_type,
                    rope_theta=rope_theta,
                    partial_rotary_factor=partial,
                )
            )

        # The top-level generation EOS list is authoritative for the model;
        # text_config eos_token_id is the encoder/text default (just 1 here).
        eos = config.get("eos_token_id", text.get("eos_token_id"))
        if isinstance(eos, int):
            eos_ids = (eos,)
        elif isinstance(eos, (list, tuple)):
            eos_ids = tuple(_need_int("eos_token_id[]", item) for item in eos)
        else:
            raise UnsupportedGemmaArchitecture("eos_token_id must be an int or list")
        pad = text.get("pad_token_id", config.get("pad_token_id"))
        if pad is not None:
            pad = _need_int("pad_token_id", pad)

        dtype = _need_str("text_config.dtype", text.get("dtype", config.get("dtype")))
        tie = _need_bool(
            "tie_word_embeddings",
            text.get("tie_word_embeddings", config.get("tie_word_embeddings")),
        )
        softcap = _need_number(
            "text_config.final_logit_softcapping",
            text.get("final_logit_softcapping", 0.0),
        )
        num_experts = text.get("num_experts")
        top_k = text.get("top_k_experts")
        moe_intermediate = text.get("moe_intermediate_size")
        if num_experts is not None:
            num_experts = _need_int("text_config.num_experts", num_experts, minimum=1)
        if top_k is not None:
            top_k = _need_int("text_config.top_k_experts", top_k, minimum=1)
        if moe_intermediate is not None:
            moe_intermediate = _need_int(
                "text_config.moe_intermediate_size", moe_intermediate, minimum=1
            )

        return cls(
            architectures=architectures,
            model_type=model_type,
            text_model_type=text_model_type,
            canvas_length=canvas,
            hidden_size=hidden,
            vocab_size=vocab,
            num_hidden_layers=n_layers,
            num_q_heads=q_heads,
            num_kv_heads=kv_heads,
            num_global_kv_heads=global_kv_heads,
            head_dim=head_dim,
            global_head_dim=global_head_dim,
            sliding_window=sliding_window,
            layer_types=layer_types,
            layers=tuple(layers),
            use_bidirectional_attention=use_bidirectional,
            final_logit_softcapping=softcap,
            dtype=dtype,
            tie_word_embeddings=tie,
            eos_token_ids=eos_ids,
            pad_token_id=pad,
            num_experts=num_experts,
            top_k_experts=top_k,
            moe_intermediate_size=moe_intermediate,
            has_vision_tower=isinstance(config.get("vision_config"), Mapping),
        )


def known_layer_types() -> Tuple[str, ...]:
    """The real 30-layer 5:1 sliding/full pattern (full at 5, 11, ... 29)."""

    return tuple(
        "full_attention" if index in _KNOWN_FULL_LAYER_INDICES else "sliding_attention"
        for index in range(_KNOWN_NUM_LAYERS)
    )


def known_config() -> dict[str, Any]:
    """A compact config with the verified DiffusionGemma 26B text values."""

    return {
        "architectures": list(_KNOWN_ARCHITECTURES),
        "model_type": _KNOWN_MODEL_TYPE,
        "canvas_length": _KNOWN_CANVAS,
        "dtype": "bfloat16",
        "eos_token_id": list(_KNOWN_EOS),
        "pad_token_id": _KNOWN_PAD,
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": _KNOWN_TEXT_MODEL_TYPE,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "dtype": "bfloat16",
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": _KNOWN_HIDDEN,
            "intermediate_size": 2112,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-06,
            "vocab_size": _KNOWN_VOCAB,
            "num_hidden_layers": _KNOWN_NUM_LAYERS,
            "num_attention_heads": _KNOWN_Q_HEADS,
            "num_key_value_heads": _KNOWN_KV_HEADS,
            "num_global_key_value_heads": _KNOWN_GLOBAL_KV_HEADS,
            "head_dim": _KNOWN_HEAD_DIM,
            "global_head_dim": _KNOWN_GLOBAL_HEAD_DIM,
            "sliding_window": _KNOWN_SLIDING_WINDOW,
            "layer_types": list(known_layer_types()),
            "use_bidirectional_attention": "vision",
            "final_logit_softcapping": _KNOWN_SOFTCAP,
            "tie_word_embeddings": True,
            "eos_token_id": list(_KNOWN_EOS),
            "pad_token_id": _KNOWN_PAD,
            "num_experts": _KNOWN_NUM_EXPERTS,
            "top_k_experts": _KNOWN_TOP_K_EXPERTS,
            "moe_intermediate_size": _KNOWN_MOE_INTERMEDIATE,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
            },
        },
    }


def known_architecture() -> GemmaArchitecture:
    return GemmaArchitecture.from_config(known_config())


@dataclass(frozen=True)
class GemmaPreflightIssue:
    code: str
    scope: str
    message: str


@dataclass(frozen=True)
class GemmaPreflight:
    """Result of the architecture/runtime preflight.

    ``host_contract_ok`` only means the config matches the verified text
    contract.  ``execution_ok`` is always false in this stage because the
    pinned SGLang checkout has no DiffusionGemma entry and its attention path
    cannot represent the encoder/decoder, per-layer geometry, or non-causal
    canvas.
    """

    architecture: GemmaArchitecture | None
    issues: Tuple[GemmaPreflightIssue, ...]

    @property
    def host_issues(self) -> Tuple[GemmaPreflightIssue, ...]:
        return tuple(issue for issue in self.issues if issue.scope == "host")

    @property
    def runtime_issues(self) -> Tuple[GemmaPreflightIssue, ...]:
        return tuple(issue for issue in self.issues if issue.scope == "runtime")

    @property
    def warnings(self) -> Tuple[GemmaPreflightIssue, ...]:
        return tuple(issue for issue in self.issues if issue.scope == "warning")

    @property
    def host_contract_ok(self) -> bool:
        return self.architecture is not None and not self.host_issues

    @property
    def execution_ok(self) -> bool:
        return self.host_contract_ok and not self.runtime_issues

    def require_host_contract(self) -> GemmaArchitecture:
        if not self.host_contract_ok:
            detail = "; ".join(f"{issue.code}: {issue.message}" for issue in self.host_issues)
            raise UnsupportedGemmaArchitecture(detail or "unsupported Gemma host contract")
        assert self.architecture is not None
        return self.architecture

    def require_execution(self) -> None:
        if not self.execution_ok:
            detail = "; ".join(f"{issue.code}: {issue.message}" for issue in self.runtime_issues)
            raise GemmaExecutionBlocked(detail or "DiffusionGemma execution is not supported")


def _expected_issue(actual: object, expected: object, label: str) -> GemmaPreflightIssue | None:
    if actual != expected:
        return GemmaPreflightIssue(
            code=f"contract_{label}",
            scope="host",
            message=f"{label} is {actual!r}, expected {expected!r}",
        )
    return None


def preflight_config(config: Mapping[str, Any]) -> GemmaPreflight:
    """Parse and check the verified DiffusionGemma 26B text contract.

    The host contract is intentionally exact.  A different DiffusionGemma
    variant is not silently accepted just because it has similar fields.
    Runtime blockers are always reported; this function never claims that the
    pinned SGLang checkout can execute the model.
    """

    try:
        architecture = GemmaArchitecture.from_config(config)
    except Exception as exc:  # noqa: BLE001 - preflight converts all parse errors
        return GemmaPreflight(
            architecture=None,
            issues=(GemmaPreflightIssue(
                code="architecture_parse",
                scope="host",
                message=f"{type(exc).__name__}: {exc}",
            ),) + _runtime_issues(),
        )

    host_issues = []
    text = config["text_config"]
    for actual, expected, label in (
        (architecture.architectures, _KNOWN_ARCHITECTURES, "architectures"),
        (architecture.model_type, _KNOWN_MODEL_TYPE, "model_type"),
        (architecture.text_model_type, _KNOWN_TEXT_MODEL_TYPE, "text_model_type"),
        (architecture.canvas_length, _KNOWN_CANVAS, "canvas_length"),
        (architecture.hidden_size, _KNOWN_HIDDEN, "hidden_size"),
        (architecture.vocab_size, _KNOWN_VOCAB, "vocab_size"),
        (architecture.num_hidden_layers, _KNOWN_NUM_LAYERS, "num_hidden_layers"),
        (architecture.num_q_heads, _KNOWN_Q_HEADS, "num_attention_heads"),
        (architecture.num_kv_heads, _KNOWN_KV_HEADS, "num_key_value_heads"),
        (architecture.num_global_kv_heads, _KNOWN_GLOBAL_KV_HEADS,
         "num_global_key_value_heads"),
        (architecture.head_dim, _KNOWN_HEAD_DIM, "head_dim"),
        (architecture.global_head_dim, _KNOWN_GLOBAL_HEAD_DIM, "global_head_dim"),
        (architecture.sliding_window, _KNOWN_SLIDING_WINDOW, "sliding_window"),
        (architecture.layer_types, known_layer_types(), "layer_types"),
        (architecture.use_bidirectional_attention, "vision",
         "use_bidirectional_attention"),
        (architecture.final_logit_softcapping, _KNOWN_SOFTCAP,
         "final_logit_softcapping"),
        (architecture.dtype, "bfloat16", "dtype"),
        (architecture.tie_word_embeddings, True, "tie_word_embeddings"),
        (architecture.eos_token_ids, _KNOWN_EOS, "eos_token_id"),
        (architecture.pad_token_id, _KNOWN_PAD, "pad_token_id"),
        (architecture.num_experts, _KNOWN_NUM_EXPERTS, "num_experts"),
        (architecture.top_k_experts, _KNOWN_TOP_K_EXPERTS, "top_k_experts"),
        (architecture.moe_intermediate_size, _KNOWN_MOE_INTERMEDIATE,
         "moe_intermediate_size"),
    ):
        issue = _expected_issue(actual, expected, label)
        if issue is not None:
            host_issues.append(issue)

    expected_rope = {
        "sliding_attention": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
        },
        "full_attention": {
            "rope_type": "proportional",
            "rope_theta": 1000000.0,
            "partial_rotary_factor": 0.25,
        },
    }
    for layer_type, expected in expected_rope.items():
        params = text.get("rope_parameters", {}).get(layer_type, {})
        for key, value in expected.items():
            actual = params.get(key, 1.0 if key == "partial_rotary_factor" else None)
            issue = _expected_issue(actual, value, f"rope_{layer_type}_{key}")
            if issue is not None:
                host_issues.append(issue)

    for actual, expected, label in (
        (text.get("attention_bias"), False, "attention_bias"),
        (text.get("attention_dropout"), 0.0, "attention_dropout"),
        (text.get("hidden_activation"), "gelu_pytorch_tanh", "hidden_activation"),
        (text.get("intermediate_size"), 2112, "intermediate_size"),
        (text.get("max_position_embeddings"), 262144, "max_position_embeddings"),
        (text.get("rms_norm_eps"), 1e-06, "rms_norm_eps"),
    ):
        issue = _expected_issue(actual, expected, label)
        if issue is not None:
            host_issues.append(issue)

    warnings = []
    if architecture.has_vision_tower:
        warnings.append(GemmaPreflightIssue(
            code="vision_tower_present",
            scope="warning",
            message=(
                "The checkpoint contains a vision tower; this first stage models "
                "text-only encoder/decoder semantics and does not validate image inputs."
            ),
        ))
    warnings.append(GemmaPreflightIssue(
        code="two_canvas_runtime_unproven",
        scope="warning",
        message=(
            "Q=512 is modelled as the evidenced block-causal head/tail sparse "
            "contract (head cannot read tail; tail can read head).  The pinned "
            "SGLang runtime still has no executor for this transaction."
        ),
    ))

    return GemmaPreflight(
        architecture=architecture,
        issues=tuple(host_issues) + _runtime_issues() + tuple(warnings),
    )


def _runtime_issues() -> Tuple[GemmaPreflightIssue, ...]:
    """Concrete blockers in the pinned SGLang checkout (no model execution)."""

    return (
        GemmaPreflightIssue(
            code="sglang_registry_missing",
            scope="runtime",
            message=(
                "The pinned SGLang model registry has no "
                "DiffusionGemmaForBlockDiffusion EntryClass.  Its Gemma entries are "
                "GemmaForCausalLM, Gemma2ForCausalLM, Gemma3ForCausalLM, and "
                "Gemma3nForCausalLM; the TransformersForCausalLM fallback does not "
                "provide DiffusionGemma's encoder/decoder contract."
            ),
        ),
        GemmaPreflightIssue(
            code="sglang_encoder_decoder_unrecognized",
            scope="runtime",
            message=(
                "SGLang's is_encoder_decoder_model() recognizes only "
                "MllamaForConditionalGeneration at this pin, so DiffusionGemma would "
                "not be classified as encoder/decoder by the standard model runner."
            ),
        ),
        GemmaPreflightIssue(
            code="sglang_triton_cross_attention",
            scope="runtime",
            message=(
                "The Triton attention backend asserts that the runner is not "
                "encoder/decoder; it does not implement DiffusionGemma's "
                "encoder-KV cross-attention.  The existing mixedq hook is Triton-only."
            ),
        ),
        GemmaPreflightIssue(
            code="sglang_gemma3_single_geometry",
            scope="runtime",
            message=(
                "SGLang's Gemma3 module uses one head_dim and one KV-head count for "
                "all layers.  DiffusionGemma alternates 256/8 sliding layers with "
                "512/2 full layers, so the existing Gemma3 module is not reusable."
            ),
        ),
        GemmaPreflightIssue(
            code="sglang_gemma3_norms_scale_rope_moe",
            scope="runtime",
            message=(
                "SGLang's Gemma3 module lacks DiffusionGemma's v_norm, uses "
                "query_pre_attn_scalar**-0.5 instead of the model's 1.0 scale, does "
                "not implement per-layer proportional partial RoPE, and has a dense "
                "MLP rather than the 128-expert top-8 MoE."
            ),
        ),
        GemmaPreflightIssue(
            code="decoder_bidirectional_canvas",
            scope="runtime",
            message=(
                "The frozen sparse Gemma request needs a WaveKV-style per-layer "
                "resident K/V bank: selected Q rows are written at every layer, "
                "previously initialized rows are reused, U holes remain absent, "
                "dirty rows are mandatory refreshes, and same-block attention reads "
                "the live set bidirectionally.  SGLang's RadixAttention path is "
                "causal/append-style and the current Mixed-Q hook has no such bank."
            ),
        ),
        GemmaPreflightIssue(
            code="decoder_does_not_update_cache",
            scope="runtime",
            message=(
                "The DiffusionGemma decoder reads encoder KV plus current-canvas K/V "
                "and never appends to the persistent cache.  A later accepted canvas "
                "is encoded by a separate encoder forward.  The current Mixed-Q "
                "plan's single write-before-read persistent cache phase is not this "
                "contract."
            ),
        ),
    )


@dataclass(frozen=True)
class GemmaRequestReceipt:
    """Observed state for one DiffusionGemma B=256 decoder forward.

    The field names match ``mixedq_plan.RequestReceipt`` intentionally.
    ``query_positions`` are the selected Q rows.  In the frozen sparse mode,
    ``writes`` contains exactly those rows' K/V: WaveKV writes every selected
    row at every decoder layer, while previously initialized rows are reused
    from ``resident``.  A caller may instead provide a full-canvas write set
    while selecting fewer Q rows; that is accepted only as an explicitly
    labelled ``dense_reference`` and is not the frozen sparse contract.

    ``resident`` has two scopes:

    * ``position < block_start``: persistent encoder KV.  These rows must be
      read-only, clean, and at the request's current epoch.
    * ``block_start <= position < canvas_end``: the request-local canvas K/V
      bank from earlier forwards.  These rows are writable and may be dirty.
      A successful WaveKV forward writes each selected row in every decoder
      layer, so a resident canvas row is all-layer resident; partial-layer
      state is a failed transaction, not a reusable receipt.

    U holes are simply absent from both ``resident`` and ``writes``.  They are
    not zero-filled and are not visible to attention.

    ``allow_dirty_reads`` is retained for receipt-field compatibility with
    ``mixedq_plan``; it does not waive the frozen Gemma dirty-write debt.
    """

    request_id: str
    requested_q: int
    query_positions: Tuple[int, ...]
    block_start: int
    head_end: int
    prefix_end: int
    kv_epoch: int
    writes: Tuple[WriteSlot, ...]
    resident: Tuple[ResidentSlot, ...] = ()
    tail_state: TailState = TailState.CLOSED
    tail_end: int | None = None
    allow_dirty_reads: bool = False
    sampler_eligible: bool = True
    required_next_op: str = "decoder_forward"
    model_id: str = GEMMA_MODEL_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_positions", _as_tuple(
            "query_positions", self.query_positions))
        object.__setattr__(self, "writes", _as_tuple("writes", self.writes))
        object.__setattr__(self, "resident", _as_tuple("resident", self.resident))
        object.__setattr__(self, "tail_state", TailState.coerce(self.tail_state))
        _need_text("request_id", self.request_id)
        _need_text("required_next_op", self.required_next_op)
        _need_text("model_id", self.model_id)
        _need_receipt_int("requested_q", self.requested_q)
        _need_receipt_int("block_start", self.block_start, minimum=0)
        _need_receipt_int("head_end", self.head_end, minimum=0)
        _need_receipt_int("prefix_end", self.prefix_end, minimum=0)
        _need_receipt_int("kv_epoch", self.kv_epoch, minimum=0)
        _need_receipt_bool("allow_dirty_reads", self.allow_dirty_reads)
        _need_receipt_bool("sampler_eligible", self.sampler_eligible)
        if self.tail_end is not None:
            _need_receipt_int("tail_end", self.tail_end, minimum=0)
        if any(not isinstance(w, WriteSlot) for w in self.writes):
            raise MalformedReceipt("writes must contain WriteSlot values")
        if any(not isinstance(r, ResidentSlot) for r in self.resident):
            raise MalformedReceipt("resident must contain ResidentSlot values")

    @property
    def canvas_end(self) -> int:
        return self.tail_end if self.tail_state is TailState.OPEN else self.head_end

    @property
    def canvas_positions(self) -> Tuple[int, ...]:
        return tuple(range(self.block_start, self.canvas_end))

    @property
    def encoder_positions(self) -> Tuple[int, ...]:
        return tuple(range(self.prefix_end))

    @property
    def write_positions(self) -> Tuple[int, ...]:
        return tuple(sorted(write.position for write in self.writes))

    @property
    def canvas_resident_positions(self) -> Tuple[int, ...]:
        return tuple(sorted(
            row.position for row in self.resident
            if self.block_start <= row.position < self.canvas_end
        ))

    @property
    def dirty_canvas_positions(self) -> Tuple[int, ...]:
        return tuple(sorted(
            row.position for row in self.resident
            if self.block_start <= row.position < self.canvas_end and row.dirty
        ))

    @property
    def write_mode(self) -> str:
        writes = set(self.write_positions)
        if writes == set(self.query_positions):
            return GEMMA_SPARSE
        if writes == set(self.canvas_positions):
            return GEMMA_DENSE_REFERENCE
        return "unsupported"


def _need_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise MalformedReceipt(f"{name} must be a non-empty str")
    return value


def _need_receipt_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if not _is_int(value):
        raise MalformedReceipt(f"{name} must be an int")
    if minimum is not None and value < minimum:
        raise MalformedReceipt(f"{name} must be >= {minimum}")
    return value


def _need_receipt_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise MalformedReceipt(f"{name} must be a bool")
    return value


@dataclass(frozen=True)
class GemmaReceipt:
    """Bounded batch receipt; field names match ``mixedq_plan.MixedQReceipt``."""

    requests: Tuple[GemmaRequestReceipt, ...]
    block_size: int = GEMMA_BLOCK
    max_query_rows: int = GEMMA_MAX_QUERY_ROWS
    max_groups: int = 2048
    max_resident_per_request: int = 65536

    def __post_init__(self) -> None:
        object.__setattr__(self, "requests", _as_tuple("requests", self.requests))
        if any(not isinstance(r, GemmaRequestReceipt) for r in self.requests):
            raise MalformedReceipt("requests must contain GemmaRequestReceipt values")
        _need_receipt_int("block_size", self.block_size)
        if self.block_size != GEMMA_BLOCK:
            raise MalformedReceipt(
                "This sidecar models DiffusionGemma B=256 only; other blocks are not invented"
            )
        for name in ("max_query_rows", "max_groups", "max_resident_per_request"):
            _need_receipt_int(name, getattr(self, name), minimum=1)


def _validate_request_local(request: GemmaRequestReceipt) -> None:
    if request.model_id != GEMMA_MODEL_ID:
        raise MalformedReceipt(
            f"Gemma receipt model_id must be {GEMMA_MODEL_ID!r}"
        )
    if request.requested_q not in GEMMA_TIERS:
        raise MalformedReceipt(f"Unregistered physical Q tier: {request.requested_q!r}")
    if request.head_end != request.block_start + GEMMA_BLOCK:
        raise MalformedReceipt(
            "head_end must equal block_start + 256 for a single DiffusionGemma canvas"
        )
    if request.prefix_end != request.block_start:
        raise MalformedReceipt(
            "The persistent encoder KV prefix must end at the current canvas start"
        )
    if request.tail_state is TailState.OPEN:
        if request.tail_end != request.head_end + GEMMA_BLOCK:
            raise MalformedReceipt("Open tail requires tail_end == head_end + 256")
    elif request.tail_end is not None:
        raise MalformedReceipt("Closed/unknown tail must not carry tail_end")

    positions = request.query_positions
    if not positions:
        raise MalformedReceipt("A request receipt must select at least one query row")
    if len(set(positions)) != len(positions):
        raise MalformedReceipt("Duplicate query positions in receipt")
    if positions != tuple(sorted(positions)):
        raise MalformedReceipt(
            "DiffusionGemma selected Q rows must be sorted by absolute position"
        )
    if len(positions) > request.requested_q:
        raise MalformedReceipt("actual query rows exceed requested_q")
    for position in positions:
        if not _is_int(position) or position < 0:
            raise MalformedReceipt("Query positions must be non-negative ints")
        if position < request.block_start:
            raise MalformedReceipt(
                "Frozen-prefix query rows are outside the decoder-canvas scope"
            )
        if position < request.head_end:
            continue
        if request.tail_state is TailState.OPEN and position < request.tail_end:
            continue
        raise MalformedReceipt("Query position lies outside the observed canvas range")

    write_positions = tuple(w.position for w in request.writes)
    if len(set(write_positions)) != len(write_positions):
        raise MalformedReceipt("Duplicate write positions")
    if len(set(w.slot for w in request.writes)) != len(request.writes):
        raise MalformedReceipt("Duplicate write slots in one request")
    for write in request.writes:
        if not request.block_start <= write.position < request.canvas_end:
            raise MalformedReceipt(
                "Gemma K/V writes must stay inside the current canvas"
            )
    canvas = set(request.canvas_positions)
    selected = set(positions)
    writes = set(write_positions)
    if not selected <= canvas:
        raise MalformedReceipt("Every selected Q row needs a canvas K/V row")
    if not selected <= writes:
        raise MalformedReceipt(
            "Every selected Q row must have its current-layer K/V in writes"
        )
    mode = request.write_mode
    if mode not in (GEMMA_SPARSE, GEMMA_DENSE_REFERENCE):
        raise MalformedReceipt(
            "Gemma writes must equal the selected Q rows (sparse) or the full "
            "canvas (dense_reference); other write sets are unsupported"
        )

    if len(request.resident) > 65536:
        raise PlanLimitExceeded("Resident slot count exceeds the bounded receipt limit")
    resident_positions = [r.position for r in request.resident]
    resident_slots = [r.slot for r in request.resident]
    if len(set(resident_positions)) != len(resident_positions):
        raise MalformedReceipt("Duplicate resident positions")
    if len(set(resident_slots)) != len(resident_slots):
        raise MalformedReceipt("Duplicate resident slots in one request")
    dirty_canvas = set()
    for resident in request.resident:
        if resident.epoch > request.kv_epoch:
            raise MalformedReceipt("Resident epoch is newer than the request epoch")
        if resident.read_only and resident.dirty:
            raise MalformedReceipt("A read-only resident row cannot be dirty")
        if resident.position < request.block_start:
            if not resident.read_only:
                raise MalformedReceipt(
                    "Encoder-prefix resident rows must be marked read-only"
                )
            continue
        if resident.position >= request.canvas_end:
            raise MalformedReceipt(
                "Resident rows must be encoder prefix or current canvas rows"
            )
        if resident.read_only:
            raise MalformedReceipt(
                "Canvas-resident rows are writable K/V bank rows, not read-only prefix"
            )
        if resident.dirty:
            dirty_canvas.add(resident.position)

    missing_dirty = sorted(dirty_canvas - writes)
    if missing_dirty:
        raise MissingDirtyWrites(
            "Dirty canvas rows require a KV refresh in this forward; missing "
            f"{len(missing_dirty)} (first: {missing_dirty[:4]}). "
            "allow_dirty_reads does not waive this debt."
        )

    if request.tail_state is TailState.UNKNOWN and any(
            position >= request.head_end for position in positions):
        raise MalformedReceipt("An unknown tail cannot carry selected tail rows")


def _check_q(request: GemmaRequestReceipt) -> QCheck:
    positions = request.query_positions
    head_q = sum(position < request.head_end for position in positions)
    tail_q = len(positions) - head_q
    tier = q_tier_label(request.requested_q)
    if request.requested_q == 2 * GEMMA_BLOCK:
        if request.tail_state is TailState.OPEN:
            legality = QLegality.LEGAL
            reason = (
                "block-causal head/tail sparse contract is evidenced by the "
                "WaveKV and fixed-dual request"
            )
        elif request.tail_state is TailState.UNKNOWN:
            legality = QLegality.UNKNOWN
            reason = "tail opening gate not observed; 2B legality unknown"
        else:
            legality = QLegality.ILLEGAL
            reason = "2B requested while the tail is closed"
    elif tail_q:
        legality = QLegality.ILLEGAL
        reason = "tail query rows require the 2B tier"
    else:
        legality = QLegality.LEGAL
        reason = f"{tier} head-only tier is executable in the observed state"
    return QCheck(
        request_id=request.request_id,
        requested_q=request.requested_q,
        actual_q=len(positions),
        tier=tier,
        legality=legality,
        reason=reason,
        head_q=head_q,
        tail_q=tail_q,
    )


def classify_q(request: GemmaRequestReceipt) -> QCheck:
    """Validate one request locally and classify its requested tier."""

    _validate_request_local(request)
    return _check_q(request)


def _validate_slot_aliases(receipt: GemmaReceipt) -> None:
    # Shared encoder KV is allowed only when both uses are read-only at the
    # same absolute position.  Canvas K/V is private and ephemeral.
    resident_state: dict[int, tuple[str, bool, int]] = {}
    for request in receipt.requests:
        for resident in request.resident:
            previous = resident_state.get(resident.slot)
            if previous is None:
                resident_state[resident.slot] = (
                    request.request_id, resident.read_only, resident.position)
                continue
            owner, other_read_only, other_position = previous
            if owner == request.request_id:
                raise MalformedReceipt("Duplicate resident slot in one request")
            if not (other_read_only and resident.read_only):
                raise CrossRequestAlias(
                    f"Encoder slot {resident.slot} is shared by {owner!r} and "
                    f"{request.request_id!r} without read-only status"
                )
            if other_position != resident.position:
                raise CrossRequestAlias(
                    f"Shared read-only encoder slot {resident.slot} maps to "
                    "different positions"
                )

    write_owners: dict[int, str] = {}
    read_only_slots = {
        slot for slot, (_, read_only, _) in resident_state.items() if read_only
    }
    for request in receipt.requests:
        for write in request.writes:
            if write.slot in write_owners:
                raise CrossRequestAlias(
                    f"Canvas K/V slot {write.slot} is written by more than one request"
                )
            if write.slot in read_only_slots:
                raise CrossRequestAlias(
                    f"Canvas K/V write targets shared read-only encoder slot {write.slot}"
                )
            previous = resident_state.get(write.slot)
            if previous is not None:
                owner, read_only, position = previous
                if read_only or owner != request.request_id or position != write.position:
                    raise CrossRequestAlias(
                        f"Canvas K/V slot {write.slot} aliases a resident row owned "
                        f"by {owner!r} at position {position}"
                    )
            write_owners[write.slot] = request.request_id


def validate_receipt(receipt: GemmaReceipt) -> Tuple[QCheck, ...]:
    """Validate a bounded B=256 receipt and return per-request tier checks."""

    if not isinstance(receipt, GemmaReceipt):
        raise MalformedReceipt("Expected a GemmaReceipt")
    if not receipt.requests:
        raise MalformedReceipt("A batch receipt must contain at least one request")
    seen_ids: set[str] = set()
    total_rows = 0
    total_writes = 0
    group_count = 0
    checks = []
    for request in receipt.requests:
        _validate_request_local(request)
        if len(request.resident) > receipt.max_resident_per_request:
            raise PlanLimitExceeded("Resident slot count exceeds the batch limit")
        if request.request_id in seen_ids:
            raise MalformedReceipt(f"Duplicate request id: {request.request_id!r}")
        seen_ids.add(request.request_id)
        total_rows += len(request.query_positions)
        total_writes += len(request.writes)
        group_count += int(any(p < request.head_end for p in request.query_positions))
        group_count += int(any(p >= request.head_end for p in request.query_positions))
        checks.append(_check_q(request))
    if total_rows > receipt.max_query_rows:
        raise PlanLimitExceeded("Packed actual Q exceeds the bounded row limit")
    if total_writes > GEMMA_MAX_WRITE_ROWS:
        raise PlanLimitExceeded("Packed K/V writes exceed the bounded row limit")
    if group_count > receipt.max_groups:
        raise PlanLimitExceeded("Packed group count exceeds the bounded group limit")
    _validate_slot_aliases(receipt)
    return tuple(checks)


@dataclass(frozen=True)
class GemmaLayerRead:
    """The actual key/value rows one text layer may read for one group.

    ``canvas_positions`` is the visible live set: current writes plus rows still
    resident from earlier forwards, after block-causal head/tail filtering.
    ``write_positions`` contains every visible write (a tail group also sees
    head writes); ``own_write_positions`` is the subset this group actually
    writes; ``resident_positions`` is the reused prior-bank subset.  ``dirty``
    rows are a subset of own writes.  ``uninitialized_positions`` are U holes
    and are absent from K/V, not zero-filled.
    """

    layer_index: int
    layer_type: str
    head_dim: int
    num_kv_heads: int
    attention_scale: float
    encoder_positions: Tuple[int, ...]
    encoder_slots: Tuple[int, ...]
    canvas_positions: Tuple[int, ...]
    canvas_slots: Tuple[int, ...]
    write_positions: Tuple[int, ...]
    write_slots: Tuple[int, ...]
    own_write_positions: Tuple[int, ...]
    own_write_slots: Tuple[int, ...]
    resident_positions: Tuple[int, ...]
    resident_slots: Tuple[int, ...]
    dirty_positions: Tuple[int, ...]
    uninitialized_positions: Tuple[int, ...]
    query_positions: Tuple[int, ...]
    block_causal: bool
    same_block_bidirectional: bool
    canvas_non_causal: bool

    def __post_init__(self) -> None:
        if self.layer_type not in _LAYER_TYPES:
            raise MalformedReceipt(f"unknown layer type: {self.layer_type!r}")
        for name in ("encoder", "canvas", "write", "own_write", "resident"):
            positions = getattr(self, f"{name}_positions")
            slots = getattr(self, f"{name}_slots")
            if len(positions) != len(slots):
                raise MalformedReceipt(f"{name} positions/slots length mismatch")
            if any(a >= b for a, b in zip(positions, positions[1:])):
                raise MalformedReceipt(f"{name} positions must be sorted and unique")
        for name in ("dirty", "uninitialized"):
            positions = getattr(self, f"{name}_positions")
            if any(a >= b for a, b in zip(positions, positions[1:])):
                raise MalformedReceipt(f"{name} positions must be sorted and unique")
        if not set(self.write_positions) <= set(self.canvas_positions):
            raise MalformedReceipt("write rows must be visible canvas rows")
        if not set(self.own_write_positions) <= set(self.write_positions):
            raise MalformedReceipt("own writes must be a subset of visible writes")
        if not set(self.resident_positions) <= set(self.canvas_positions):
            raise MalformedReceipt("resident rows must be visible canvas rows")
        if set(self.write_positions) & set(self.resident_positions):
            raise MalformedReceipt("visible write and resident rows must be disjoint")
        if set(self.canvas_positions) != (
                set(self.write_positions) | set(self.resident_positions)):
            raise MalformedReceipt("visible canvas rows must equal writes plus residents")
        if not set(self.dirty_positions) <= set(self.own_write_positions):
            raise MalformedReceipt("dirty rows must be written in this forward")
        if set(self.uninitialized_positions) & set(self.canvas_positions):
            raise MalformedReceipt("U holes cannot also be visible canvas rows")
        if not set(self.query_positions) <= set(self.own_write_positions):
            raise MalformedReceipt("selected Q rows must be this group's own writes")
        if not self.block_causal or not self.same_block_bidirectional or not self.canvas_non_causal:
            raise MalformedReceipt(
                "Gemma layer reads require block-causal head/tail visibility and "
                "non-causal same-block attention"
            )

    @property
    def visible_positions(self) -> Tuple[int, ...]:
        return self.encoder_positions + self.canvas_positions

    @property
    def visible_slots(self) -> Tuple[int, ...]:
        return self.encoder_slots + self.canvas_slots

    @property
    def encoder_kv_len(self) -> int:
        return len(self.encoder_positions)

    @property
    def canvas_kv_len(self) -> int:
        return len(self.canvas_positions)

    @property
    def write_kv_len(self) -> int:
        return len(self.write_positions)

    @property
    def own_write_kv_len(self) -> int:
        return len(self.own_write_positions)

    @property
    def resident_kv_len(self) -> int:
        return len(self.resident_positions)

    @property
    def hole_count(self) -> int:
        return len(self.uninitialized_positions)


@dataclass(frozen=True)
class GemmaCanvasKVPhase:
    """K/V rows written by this forward.

    In frozen sparse mode these are exactly the selected Q rows.  In the
    explicitly labelled dense reference they are the full canvas.  A later
    sparse forward reuses the remaining bank rows through ``resident``.
    """

    slots: Tuple[int, ...]
    positions: Tuple[int, ...]
    rows: Tuple[int, ...]
    request_ids: Tuple[str, ...]
    epochs: Tuple[int, ...]
    name: str = "canvas_kv_writes"

    def __post_init__(self) -> None:
        for name in ("slots", "positions", "rows", "request_ids", "epochs"):
            object.__setattr__(self, name, _as_tuple(name, getattr(self, name)))
        lengths = {len(self.slots), len(self.positions), len(self.rows),
                   len(self.request_ids), len(self.epochs)}
        if len(lengths) != 1:
            raise MalformedReceipt("Canvas K/V phase fields must have equal length")
        if any(not _is_int(s) or s < 0 for s in self.slots):
            raise MalformedReceipt("Canvas K/V slots must be non-negative ints")
        if any(not _is_int(p) or p < 0 for p in self.positions):
            raise MalformedReceipt("Canvas K/V positions must be non-negative ints")
        if any(not _is_int(r) or r < 0 for r in self.rows):
            raise MalformedReceipt("Canvas K/V rows must be non-negative ints")
        if any(not _is_int(e) or e < 0 for e in self.epochs):
            raise MalformedReceipt("Canvas K/V epochs must be non-negative ints")
        if len(set(self.slots)) != len(self.slots):
            raise CrossRequestAlias("Two canvas K/V rows share a physical slot")

    @property
    def actual_rows(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class GemmaPackedGroup:
    """One head or tail attention group with block-causal sparse visibility.

    ``write_positions`` is every visible write (a tail sees head writes too);
    ``own_write_positions`` is the subset owned by this group's block.  The
    plan's global write phase uses ``own_write_positions`` so a head write is
    not duplicated by the tail.
    """

    index: int
    base_index: int
    request_index: int
    request_id: str
    kind: str
    query_positions: Tuple[int, ...]
    flat_start: int
    flat_end: int
    encoder_end: int
    canvas_positions: Tuple[int, ...]
    write_positions: Tuple[int, ...]
    own_write_positions: Tuple[int, ...]
    resident_positions: Tuple[int, ...]
    dirty_positions: Tuple[int, ...]
    uninitialized_positions: Tuple[int, ...]
    layer_reads: Tuple[GemmaLayerRead, ...]
    block_causal: bool = True

    def __post_init__(self) -> None:
        if self.kind not in ("head", "tail"):
            raise MalformedReceipt(f"Unknown group kind: {self.kind!r}")
        if not self.block_causal:
            raise UnsupportedGemmaSemantics("Only block-causal head/tail visibility is modelled")
        if self.flat_end - self.flat_start != len(self.query_positions):
            raise MalformedReceipt("Group flat range must equal its actual Q")
        if not self.query_positions:
            raise MalformedReceipt("A packed group cannot be empty")
        if self.query_positions != tuple(sorted(self.query_positions)):
            raise MalformedReceipt("Group query positions must be sorted")
        if not set(self.write_positions) <= set(self.canvas_positions):
            raise MalformedReceipt("Group write rows must be visible canvas rows")
        if not set(self.own_write_positions) <= set(self.write_positions):
            raise MalformedReceipt("Group own writes must be visible writes")
        if not set(self.resident_positions) <= set(self.canvas_positions):
            raise MalformedReceipt("Group resident rows must be visible canvas rows")
        if set(self.write_positions) & set(self.resident_positions):
            raise MalformedReceipt("Group write and resident rows must be disjoint")
        if set(self.canvas_positions) != (
                set(self.write_positions) | set(self.resident_positions)):
            raise MalformedReceipt("Group visible rows must equal writes plus residents")
        if not set(self.query_positions) <= set(self.own_write_positions):
            raise MalformedReceipt("Group query rows must be own writes")
        if not set(self.dirty_positions) <= set(self.own_write_positions):
            raise MalformedReceipt("Group dirty rows must be own writes")
        if set(self.uninitialized_positions) & set(self.canvas_positions):
            raise MalformedReceipt("Group U holes cannot also be visible")
        if any(read.layer_index != index for index, read in enumerate(self.layer_reads)):
            raise MalformedReceipt("Layer reads must be ordered and complete")
        for read in self.layer_reads:
            if tuple(read.query_positions) != tuple(self.query_positions):
                raise MalformedReceipt("Every layer must select the same Q rows")
            if tuple(read.canvas_positions) != tuple(self.canvas_positions):
                raise MalformedReceipt("Every layer must read the same visible canvas rows")
            if tuple(read.write_positions) != tuple(self.write_positions):
                raise MalformedReceipt("Every layer must write the same selected rows")
            if tuple(read.own_write_positions) != tuple(self.own_write_positions):
                raise MalformedReceipt("Every layer must own the same selected rows")
            if tuple(read.resident_positions) != tuple(self.resident_positions):
                raise MalformedReceipt("Every layer must reuse the same resident rows")
            if tuple(read.uninitialized_positions) != tuple(self.uninitialized_positions):
                raise MalformedReceipt("Every layer must expose the same U holes")

    @property
    def actual_q(self) -> int:
        return len(self.query_positions)

    @property
    def bidirectional(self) -> bool:
        return True

    @property
    def write_rows(self) -> int:
        return len(self.own_write_positions)

    @property
    def resident_rows(self) -> int:
        return len(self.resident_positions)


@dataclass(frozen=True)
class GemmaRequestPlan:
    """Per-request view inside a packed Gemma plan."""

    index: int
    request_id: str
    model_id: str
    block_start: int
    head_end: int
    tail_end: int | None
    requested_q: int
    actual_q: int
    head_q: int
    tail_q: int
    kv_epoch: int
    sampler_eligible: bool
    required_next_op: str
    q: QCheck
    encoder_kv_len: int
    mode: str
    write_rows: int
    resident_rows: int
    visible_canvas_rows: int
    dirty_rows: int
    uninitialized_rows: int


@dataclass(frozen=True)
class GemmaMixedQPlan:
    """Immutable host-side shape for one DiffusionGemma sparse/dense-reference forward.

    The top-level field names mirror ``mixedq_plan.MixedQPlan`` so a future
    shared planner can compare the two contracts without treating the models
    as semantically interchangeable.
    """

    receipt: GemmaReceipt
    requests: Tuple[GemmaRequestPlan, ...]
    checks: Tuple[QCheck, ...]
    groups: Tuple[GemmaPackedGroup, ...]
    flat_positions: Tuple[int, ...]
    flat_request_ids: Tuple[str, ...]
    flat_group_indices: Tuple[int, ...]
    writes: GemmaCanvasKVPhase
    group_permutation: Tuple[int, ...]
    inverse_group_permutation: Tuple[int, ...]
    request_order_to_flat: Tuple[int, ...]
    flat_to_request_order: Tuple[int, ...]
    qo_indptr: Tuple[int, ...]
    request_qo_indptr: Tuple[int, ...]
    architecture: GemmaArchitecture
    mode: str = GEMMA_SPARSE
    padding_rows: int = 0
    padded_query_rows: int = 0

    def __post_init__(self) -> None:
        if self.mode not in (GEMMA_SPARSE, GEMMA_DENSE_REFERENCE):
            raise UnsupportedGemmaSemantics(f"Unknown Gemma plan mode: {self.mode!r}")
        if self.padding_rows or self.padded_query_rows:
            raise MalformedReceipt("The bounded Gemma plan never introduces query padding")
        if any(check.legality is not QLegality.LEGAL for check in self.checks):
            raise UnsupportedGemmaTier("A Gemma plan may only contain legal Q checks")
        if any(request.q.legality is not QLegality.LEGAL for request in self.requests):
            raise UnsupportedGemmaTier("A Gemma plan may only contain legal requests")

    @property
    def flat_size(self) -> int:
        return len(self.flat_positions)

    @property
    def actual_q(self) -> int:
        return self.flat_size

    @property
    def requested_q(self) -> int:
        return sum(check.requested_q for check in self.checks)

    @property
    def group_count(self) -> int:
        return len(self.groups)

    @property
    def request_count(self) -> int:
        return len(self.requests)

    @property
    def group_qlens(self) -> Tuple[int, ...]:
        return tuple(group.actual_q for group in self.groups)

    @property
    def write_rows(self) -> int:
        return self.writes.actual_rows

    @property
    def canvas_kv_rows(self) -> int:
        """Backward-compatible alias for the actual written K/V rows."""

        return self.writes.actual_rows

    @property
    def visible_canvas_rows(self) -> int:
        return sum(
            len({
                position
                for group in self.groups if group.request_id == request.request_id
                for position in group.canvas_positions
            })
            for request in self.requests
        )

    @property
    def uninitialized_canvas_rows(self) -> int:
        return sum(
            len({
                position
                for group in self.groups if group.request_id == request.request_id
                for position in group.uninitialized_positions
            })
            for request in self.requests
        )

    @property
    def dirty_rows(self) -> int:
        return sum(len(group.dirty_positions) for group in self.groups)

    @property
    def request_order_positions(self) -> Tuple[int, ...]:
        return self.restore_request_order(self.flat_positions)

    def restore_request_order(self, packed_values: Sequence[Any]) -> Tuple[Any, ...]:
        values = tuple(packed_values)
        if len(values) != self.flat_size:
            raise ValueError("Value length does not match the packed size")
        restored: list[Any] = [None] * self.flat_size
        for request_index, packed_index in enumerate(self.request_order_to_flat):
            restored[request_index] = values[packed_index]
        return tuple(restored)


_CANONICAL_PLANS = WeakValueDictionary()


def is_canonical_plan(plan: GemmaMixedQPlan) -> bool:
    """Check provenance of this exact, still-live default-architecture plan."""
    return type(plan) is GemmaMixedQPlan and _CANONICAL_PLANS.get(id(plan)) is plan


def _receipt_is_immutable(receipt: GemmaReceipt) -> bool:
    # Numeric and boolean leaf types and tuple containers were checked by
    # validation. Subclasses can define extra mutable state or custom equality.
    return type(receipt) is GemmaReceipt and all(
        type(request) is GemmaRequestReceipt
        and all(type(value) is str for value in (
            request.request_id, request.model_id, request.required_next_op))
        and all(type(slot) is WriteSlot for slot in request.writes)
        and all(type(slot) is ResidentSlot for slot in request.resident)
        for request in receipt.requests
    )


def _validate_group_order(order: Sequence[int], size: int) -> Tuple[int, ...]:
    try:
        result = tuple(order)
    except TypeError as exc:
        raise MalformedReceipt("group_order must be an iterable of ints") from exc
    if len(result) != size or any(not _is_int(i) for i in result):
        raise MalformedReceipt("group_order must be an int permutation of all groups")
    if sorted(result) != list(range(size)):
        raise MalformedReceipt("group_order must be a permutation of all groups")
    return result


def _resolve_encoder(request: GemmaRequestReceipt) -> Tuple[
        Tuple[int, ...], Tuple[int, ...], Tuple[tuple[int, int, str], ...]]:
    positions = []
    slots = []
    excluded = []
    for resident in request.resident:
        if resident.position >= request.block_start:
            continue
        if resident.epoch != request.kv_epoch:
            excluded.append((resident.position, resident.slot, "stale_epoch"))
            continue
        positions.append(resident.position)
        slots.append(resident.slot)
    order = sorted(range(len(positions)), key=lambda i: positions[i])
    return (
        tuple(positions[i] for i in order),
        tuple(slots[i] for i in order),
        tuple(excluded),
    )


def _resolve_canvas(request: GemmaRequestReceipt) -> Tuple[
        dict[int, int], dict[int, int], set[int]]:
    """Return current-epoch canvas residents, writes, and dirty positions.

    Stale canvas residents are excluded from the visible K/V map.  A dirty
    row is already guaranteed by local validation to be in ``writes``; writes
    shadow the old resident slot for the same absolute position.
    """

    resident: dict[int, int] = {}
    dirty: set[int] = set()
    for row in request.resident:
        if not request.block_start <= row.position < request.canvas_end:
            continue
        if row.epoch != request.kv_epoch:
            continue
        resident[row.position] = row.slot
        if row.dirty:
            dirty.add(row.position)
    writes = {write.position: write.slot for write in request.writes}
    return resident, writes, dirty


def _group_block(request: GemmaRequestReceipt, kind: str) -> Tuple[int, int]:
    """The block whose selected Q rows this group owns."""

    if kind == "head":
        return request.block_start, request.head_end
    if kind == "tail":
        if request.tail_state is not TailState.OPEN or request.tail_end is None:
            raise MalformedReceipt("A tail group requires an open tail")
        return request.head_end, request.tail_end
    raise MalformedReceipt(f"Unknown Gemma group kind: {kind!r}")


def _group_visible_range(request: GemmaRequestReceipt, kind: str) -> Tuple[int, int]:
    """Frozen block-causal visibility: head sees head; tail sees head+tail."""

    if kind == "head":
        return request.block_start, request.head_end
    if kind == "tail":
        return request.block_start, request.canvas_end
    raise MalformedReceipt(f"Unknown Gemma group kind: {kind!r}")


def _build_group(
    request: GemmaRequestReceipt,
    architecture: GemmaArchitecture,
    kind: str,
    encoder_positions: Tuple[int, ...],
    encoder_slots: Tuple[int, ...],
    resident_map: dict[int, int],
    write_map: dict[int, int],
    dirty: set[int],
) -> tuple:
    own_start, own_end = _group_block(request, kind)
    visible_start, visible_end = _group_visible_range(request, kind)
    query_positions = tuple(
        p for p in request.query_positions if own_start <= p < own_end
    )
    if not query_positions:
        raise MalformedReceipt("A Gemma group must contain at least one selected Q row")

    own_write_positions = tuple(
        p for p in range(own_start, own_end) if p in write_map
    )
    if set(query_positions) - set(own_write_positions):
        raise MalformedReceipt("Selected Q rows must be written in their own block")
    write_positions = tuple(
        p for p in range(visible_start, visible_end) if p in write_map
    )

    live_by_position: dict[int, int] = {}
    for position in range(visible_start, visible_end):
        if position in write_map:
            live_by_position[position] = write_map[position]
        elif position in resident_map:
            live_by_position[position] = resident_map[position]
    canvas_positions = tuple(sorted(live_by_position))
    canvas_slots = tuple(live_by_position[p] for p in canvas_positions)
    resident_positions = tuple(
        p for p in canvas_positions if p not in write_map
    )
    resident_slots = tuple(live_by_position[p] for p in resident_positions)
    dirty_positions = tuple(
        p for p in own_write_positions if p in dirty
    )
    uninitialized_positions = tuple(
        p for p in range(visible_start, visible_end) if p not in live_by_position
    )

    layer_reads = []
    windows = {}
    for layer in architecture.layers:
        start, _ = layer.decoder_encoder_visible_range(request.prefix_end)
        # _resolve_encoder sorted this map. Layers sharing a visibility
        # boundary can borrow the same immutable tuples, even for sparse maps.
        if start not in windows:
            offset = bisect_left(encoder_positions, start)
            windows[start] = encoder_positions[offset:], encoder_slots[offset:]
        enc_positions, enc_slots = windows[start]
        layer_reads.append(GemmaLayerRead(
            layer_index=layer.index,
            layer_type=layer.layer_type,
            head_dim=layer.head_dim,
            num_kv_heads=layer.num_kv_heads,
            attention_scale=layer.attention_scale,
            encoder_positions=enc_positions,
            encoder_slots=enc_slots,
            canvas_positions=canvas_positions,
            canvas_slots=canvas_slots,
            write_positions=write_positions,
            write_slots=tuple(write_map[p] for p in write_positions),
            own_write_positions=own_write_positions,
            own_write_slots=tuple(write_map[p] for p in own_write_positions),
            resident_positions=resident_positions,
            resident_slots=resident_slots,
            dirty_positions=dirty_positions,
            uninitialized_positions=uninitialized_positions,
            query_positions=query_positions,
            block_causal=True,
            same_block_bidirectional=True,
            canvas_non_causal=True,
        ))
    return (
        kind,
        query_positions,
        canvas_positions,
        write_positions,
        own_write_positions,
        resident_positions,
        dirty_positions,
        uninitialized_positions,
        tuple(layer_reads),
    )


def build_plan(
    receipt: GemmaReceipt,
    architecture: GemmaArchitecture | None = None,
    *,
    group_order: Sequence[int] | None = None,
) -> GemmaMixedQPlan:
    """Pack one sparse (or explicitly dense-reference) DiffusionGemma forward.

    Frozen sparse mode: ``writes`` equals the selected Q rows.  WaveKV writes
    those rows at every layer and reuses current-epoch canvas residents for all
    other visible rows; U holes are absent.  A full-canvas write set with a
    smaller Q is accepted only as ``dense_reference``.

    Head/tail visibility is block-causal: a head group sees only its own block,
    while a tail group sees head plus tail.  Same-block rows are bidirectional.
    """

    uses_default_architecture = architecture is None
    architecture = architecture or known_architecture()
    checks = validate_receipt(receipt)
    for check in checks:
        if check.legality is QLegality.UNKNOWN:
            raise UnknownQLegality(f"{check.request_id}: {check.reason}")
        if check.legality is QLegality.ILLEGAL:
            raise IllegalQLegality(f"{check.request_id}: {check.reason}")

    modes = {request.write_mode for request in receipt.requests}
    if len(modes) != 1:
        raise UnsupportedGemmaSemantics(
            "One Gemma physical forward cannot mix sparse and dense-reference "
            "write sets across requests"
        )
    mode = next(iter(modes))
    if mode not in (GEMMA_SPARSE, GEMMA_DENSE_REFERENCE):
        raise UnsupportedGemmaSemantics(f"Unknown Gemma write mode: {mode!r}")

    base_groups = []
    request_encoder = {}
    request_canvas = {}
    for request_index, request in enumerate(receipt.requests):
        encoder_positions, encoder_slots, excluded = _resolve_encoder(request)
        resident_map, write_map, dirty = _resolve_canvas(request)
        request_encoder[request.request_id] = (
            encoder_positions, encoder_slots, excluded
        )
        request_canvas[request.request_id] = (resident_map, write_map, dirty)
        head_queries = tuple(
            p for p in request.query_positions if p < request.head_end
        )
        tail_queries = tuple(
            p for p in request.query_positions if p >= request.head_end
        )
        for kind, queries in (("head", head_queries), ("tail", tail_queries)):
            if not queries:
                continue
            group = _build_group(
                request, architecture, kind, encoder_positions, encoder_slots,
                resident_map, write_map, dirty,
            )
            base_groups.append((request_index, request.request_id, group))

    if not base_groups:
        raise MalformedReceipt("A Gemma plan must contain at least one group")

    order = (_validate_group_order(group_order, len(base_groups))
             if group_order is not None else tuple(range(len(base_groups))))
    inverse = [0] * len(base_groups)
    for packed_index, base_index in enumerate(order):
        inverse[base_index] = packed_index

    packed_groups = []
    packed_row_by_key: dict[tuple[int, int], int] = {}
    cursor = 0
    for packed_index, base_index in enumerate(order):
        request_index, request_id, group = base_groups[base_index]
        (
            kind,
            query_positions,
            canvas_positions,
            write_positions,
            own_write_positions,
            resident_positions,
            dirty_positions,
            uninitialized_positions,
            layer_reads,
        ) = group
        packed_groups.append(GemmaPackedGroup(
            index=packed_index,
            base_index=base_index,
            request_index=request_index,
            request_id=request_id,
            kind=kind,
            query_positions=query_positions,
            flat_start=cursor,
            flat_end=cursor + len(query_positions),
            encoder_end=receipt.requests[request_index].prefix_end,
            canvas_positions=canvas_positions,
            write_positions=write_positions,
            own_write_positions=own_write_positions,
            resident_positions=resident_positions,
            dirty_positions=dirty_positions,
            uninitialized_positions=uninitialized_positions,
            layer_reads=layer_reads,
        ))
        for offset, position in enumerate(query_positions):
            packed_row_by_key[(request_index, position)] = cursor + offset
        cursor += len(query_positions)
    total_rows = cursor

    original_rows = [
        packed_row_by_key[(request_index, position)]
        for request_index, request in enumerate(receipt.requests)
        for position in request.query_positions
    ]
    if len(original_rows) != total_rows or len(set(original_rows)) != total_rows:
        raise MalformedReceipt("Request-order projection is not a row permutation")
    request_order_to_flat = tuple(original_rows)
    flat_to_request_order = [0] * total_rows
    for request_index, packed_index in enumerate(request_order_to_flat):
        flat_to_request_order[packed_index] = request_index

    flat_positions = tuple(
        position for group in packed_groups for position in group.query_positions)
    flat_request_ids = tuple(
        group.request_id for group in packed_groups
        for _ in group.query_positions)
    flat_group_indices = tuple(
        group.index for group in packed_groups for _ in group.query_positions)

    all_writes = {
        (request.request_id, write.position)
        for request in receipt.requests for write in request.writes
    }
    owned_writes: set[tuple[str, int]] = set()
    write_slots = []
    write_positions = []
    write_rows = []
    write_request_ids = []
    write_epochs = []
    epoch_by_request = {
        request.request_id: request.kv_epoch for request in receipt.requests
    }
    row = 0
    for group in packed_groups:
        write_map = request_canvas[group.request_id][1]
        for position in group.own_write_positions:
            key = (group.request_id, position)
            if key in owned_writes:
                raise MalformedReceipt(
                    f"Write {group.request_id!r}:{position} belongs to two groups"
                )
            owned_writes.add(key)
            write_slots.append(write_map[position])
            write_positions.append(position)
            write_rows.append(row)
            write_request_ids.append(group.request_id)
            write_epochs.append(epoch_by_request[group.request_id])
            row += 1
    if owned_writes != all_writes:
        raise MalformedReceipt(
            "Every write must belong to exactly one group's own block"
        )
    writes = GemmaCanvasKVPhase(
        slots=tuple(write_slots),
        positions=tuple(write_positions),
        rows=tuple(write_rows),
        request_ids=tuple(write_request_ids),
        epochs=tuple(write_epochs),
    )

    qo_indptr = [0]
    for group in packed_groups:
        qo_indptr.append(qo_indptr[-1] + len(group.query_positions))
    request_qo_indptr = [0]
    for request in receipt.requests:
        request_qo_indptr.append(
            request_qo_indptr[-1] + len(request.query_positions))

    request_plans = []
    for request_index, (request, check) in enumerate(zip(receipt.requests, checks)):
        encoder_positions, _, _ = request_encoder[request.request_id]
        resident_map, write_map, dirty = request_canvas[request.request_id]
        groups = [
            group for group in packed_groups
            if group.request_id == request.request_id
        ]
        visible = set()
        holes = set()
        for group in groups:
            visible.update(group.canvas_positions)
            holes.update(group.uninitialized_positions)
        request_plans.append(GemmaRequestPlan(
            index=request_index,
            request_id=request.request_id,
            model_id=request.model_id,
            block_start=request.block_start,
            head_end=request.head_end,
            tail_end=request.tail_end,
            requested_q=request.requested_q,
            actual_q=check.actual_q,
            head_q=check.head_q,
            tail_q=check.tail_q,
            kv_epoch=request.kv_epoch,
            sampler_eligible=request.sampler_eligible,
            required_next_op=request.required_next_op,
            q=check,
            encoder_kv_len=len(encoder_positions),
            mode=request.write_mode,
            write_rows=len(request.writes),
            resident_rows=len([p for p in resident_map if p not in write_map]),
            visible_canvas_rows=len(visible),
            dirty_rows=len(dirty),
            uninitialized_rows=len(holes),
        ))

    plan = GemmaMixedQPlan(
        receipt=receipt,
        requests=tuple(request_plans),
        checks=checks,
        groups=tuple(packed_groups),
        flat_positions=flat_positions,
        flat_request_ids=flat_request_ids,
        flat_group_indices=flat_group_indices,
        writes=writes,
        group_permutation=order,
        inverse_group_permutation=tuple(inverse),
        request_order_to_flat=request_order_to_flat,
        flat_to_request_order=tuple(flat_to_request_order),
        qo_indptr=tuple(qo_indptr),
        request_qo_indptr=tuple(request_qo_indptr),
        architecture=architecture,
        mode=mode,
    )
    if uses_default_architecture and _receipt_is_immutable(receipt):
        _CANONICAL_PLANS[id(plan)] = plan
    return plan


def mixedq_field_compatibility() -> dict[str, tuple[str, ...]]:
    """Return field-name compatibility with ``mixedq_plan`` for inspection."""

    from . import mixedq_plan

    return {
        "request": tuple(f.name for f in fields(GemmaRequestReceipt)),
        "mixedq_request": tuple(f.name for f in fields(mixedq_plan.RequestReceipt)),
        "receipt": tuple(f.name for f in fields(GemmaReceipt)),
        "mixedq_receipt": tuple(f.name for f in fields(mixedq_plan.MixedQReceipt)),
        "plan": tuple(f.name for f in fields(GemmaMixedQPlan)),
        "mixedq_plan": tuple(f.name for f in fields(mixedq_plan.MixedQPlan)),
    }


__all__ = [
    "GEMMA_BLOCK",
    "GEMMA_BLOCK_CAUSAL",
    "GEMMA_DENSE_REFERENCE",
    "GEMMA_DYNAMIC_CONTRACT",
    "GEMMA_MAX_QUERY_ROWS",
    "GEMMA_MAX_WRITE_ROWS",
    "GEMMA_MODEL_ID",
    "GEMMA_SPARSE",
    "GEMMA_TIERS",
    "GemmaArchitecture",
    "GemmaCanvasKVPhase",
    "GemmaExecutionBlocked",
    "GemmaLayerRead",
    "GemmaLayerSemantics",
    "GemmaMixedQPlan",
    "GemmaPackedGroup",
    "GemmaPreflight",
    "GemmaPreflightIssue",
    "GemmaReceipt",
    "GemmaRequestPlan",
    "GemmaRequestReceipt",
    "GemmaSupportError",
    "MissingDirtyWrites",
    "UnsupportedGemmaArchitecture",
    "UnsupportedGemmaSemantics",
    "UnsupportedGemmaTier",
    "build_plan",
    "classify_q",
    "known_architecture",
    "known_config",
    "known_layer_types",
    "mixedq_field_compatibility",
    "preflight_config",
    "q_tier_label",
    "q_tiers",
    "validate_receipt",
]
