"""Real-GPU DiffusionGemma B=256 reference for Mixed-Q numerical checks.

This module deliberately separates three things that are easy to conflate:

1. **Dense native HF forward.**  ``DiffusionGemmaForBlockDiffusion`` runs the
   real frozen encoder and decoder on all 256 canvas rows.  This is the
   reference SGLang should match, but it is *not* an SGLang forward.
2. **Frozen selected-row forward.**  The existing
   ``experiments.t2t.serving_slots.gemma_strict_project.CanvasProjector`` and
   ``WaveKV`` path runs the same frozen decoder while projecting only selected
   Q rows and reusing resident canvas K/V.  With all 256 rows resident, its
   selected-row outputs must agree with the dense reference.  With U holes it
   is a different, semantically valid sparse state and must not be compared to
   a dense all-row output as if it were an error.
3. **Optional SGLang attention backend attempt.**  The real HF model and
   weights are kept; only decoder attention may be routed through the pinned
   SGLang Triton unified-extend kernel.  This is a single-op reuse probe, not
   an SGLang ``ModelRunner`` or ``ForwardBatch`` claim.

The module imports torch/transformers lazily so host-side plan and threshold
tests can run on a CPU-only laptop.

The single executable entry is ``tools.mixedq_gemma_reference``.  GPU holder
verification, stop, and restore belong to the shared
``tools/mixedq_h800_screen.sh``; this module does not implement a second guard.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from .mixedq_gemma import (
    GEMMA_BLOCK,
    GemmaPreflight,
    preflight_config,
)


REFERENCE_SCHEMA = "mixedq-gemma-b256-reference-v1"
GEMMA_REFERENCE_TIERS = (256, 128, 64, 32)
DEFAULT_PROMPT = "Explain in one sentence why the sky is blue."
DEFAULT_SEED = 20261202

NOT_CLAIMED = (
    "not an SGLang ModelRunner/ForwardBatch forward",
    "not a mixed-vs-uniform speed result",
    "not a generation-quality or TPF result",
    "not a cold U-hole equality claim",
    "not a multi-request packed-forward result",
)


class GemmaReferenceError(RuntimeError):
    """The requested reference run is outside the implemented contract."""


def _is_int(value: object) -> bool:
    return type(value) is int


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def _canonical_rows(rows: Iterable[int], canvas: int) -> tuple[int, ...]:
    out = tuple(rows)
    if not out:
        raise GemmaReferenceError("selected rows must not be empty")
    if any(not _is_int(i) for i in out):
        raise GemmaReferenceError("selected rows must be Python ints")
    if any(i < 0 or i >= canvas for i in out):
        raise GemmaReferenceError("selected row outside the canvas")
    if list(out) != sorted(set(out)):
        raise GemmaReferenceError("selected rows must be sorted and unique")
    return out


def spread_rows(q: int, canvas: int = GEMMA_BLOCK) -> tuple[int, ...]:
    """Return ``q`` sorted, unique rows spread across the canvas.

    The spread deliberately is not a contiguous prefix.  A prefix-only test can
    accidentally exercise a single contiguous K/V range; spread rows force the
    selected-row path to carry non-contiguous positions through its index maps.
    """

    if not _is_int(q) or not _is_int(canvas) or not 0 < q <= canvas:
        raise GemmaReferenceError("q must be a positive int <= canvas")
    if q == canvas:
        return tuple(range(canvas))
    if q == 1:
        return (0,)
    rows = {round(i * (canvas - 1) / (q - 1)) for i in range(q)}
    if len(rows) != q:
        raise GemmaReferenceError("spread_rows produced a duplicate row")
    return tuple(sorted(rows))


@dataclass(frozen=True)
class GemmaReferencePlan:
    """Host-side description of the real-GPU reference run."""

    canvas: int
    q_tiers: tuple[int, ...]
    full_rows: tuple[int, ...]
    mixed_rows: tuple[tuple[int, ...], ...]
    cold_rows: tuple[int, ...]
    bootstrap_rows: tuple[int, ...]
    dense_mask_mode: str
    sparse_state: str

    def rows_for(self, q: int) -> tuple[int, ...]:
        index = self.q_tiers.index(q)
        return self.mixed_rows[index]

    def as_dict(self) -> dict[str, Any]:
        return {
            "canvas": self.canvas,
            "q_tiers": list(self.q_tiers),
            "full_rows": list(self.full_rows),
            "mixed_rows": [list(rows) for rows in self.mixed_rows],
            "cold_rows": list(self.cold_rows),
            "bootstrap_rows": list(self.bootstrap_rows),
            "dense_mask_mode": self.dense_mask_mode,
            "sparse_state": self.sparse_state,
        }


def build_reference_plan(
    *,
    q_tiers: Sequence[int] = (128, 64, 32),
    canvas: int = GEMMA_BLOCK,
) -> GemmaReferencePlan:
    """Build a single-request B=256 reference plan.

    The mixed tiers are *all-resident* partial rewrites: a full 256-row
    bootstrap establishes every resident row, then only the selected rows are
    rewritten.  The cold subset is kept separately and explicitly labelled as
    a different semantic state.
    """

    if not _is_int(canvas) or canvas != GEMMA_BLOCK:
        raise GemmaReferenceError("this reference is only implemented for B=256")
    tiers = tuple(q_tiers)
    if not tiers or any(not _is_int(q) or q not in GEMMA_REFERENCE_TIERS or q == canvas
                        for q in tiers):
        raise GemmaReferenceError("q tiers must be nonempty B/8..B/2 values")
    if len(set(tiers)) != len(tiers):
        raise GemmaReferenceError("q tiers must be unique")
    tiers = tuple(sorted(tiers, reverse=True))
    return GemmaReferencePlan(
        canvas=canvas,
        q_tiers=tiers,
        full_rows=tuple(range(canvas)),
        mixed_rows=tuple(spread_rows(q, canvas) for q in tiers),
        cold_rows=spread_rows(tiers[0], canvas),
        bootstrap_rows=tuple(range(canvas)),
        dense_mask_mode="explicit_all_true_4d_for_sparse_parity",
        sparse_state="all_256_resident_then_selected_rewrite",
    )


def resolve_device(device: str | int) -> str:
    """Resolve only the authorized single GPU.

    The shell guard enforces the UUID as well.  This function is a second,
    explicit refusal to make a typo select GPU 4 or all devices.
    """

    text = str(device).strip()
    if text in {"0", "cuda", "cuda:0"}:
        return "cuda:0"
    raise GemmaReferenceError(
        "this reference is authorized only on GPU 0; refusing device "
        f"{device!r}"
    )


def preflight(checkpoint: str | Path) -> dict[str, Any]:
    """Validate the checkpoint contract and environment without a GPU run."""

    path = Path(checkpoint)
    config_path = path / "config.json"
    if not config_path.is_file():
        raise GemmaReferenceError(f"missing checkpoint config: {config_path}")
    config = json.loads(config_path.read_text())
    contract: GemmaPreflight = preflight_config(config)
    contract.require_host_contract()
    issues = {
        "host_contract_ok": contract.host_contract_ok,
        "execution_ok": contract.execution_ok,
        "runtime_issues": [
            {"code": issue.code, "scope": issue.scope, "message": issue.message}
            for issue in contract.runtime_issues
        ],
        "warnings": [
            {"code": issue.code, "scope": issue.scope, "message": issue.message}
            for issue in contract.warnings
        ],
    }
    try:
        import transformers
        from transformers import DiffusionGemmaForBlockDiffusion  # noqa: F401
        transformer_version = transformers.__version__
        model_class = "available"
    except Exception as exc:  # noqa: BLE001 - report exact import error
        transformer_version = None
        model_class = f"{type(exc).__name__}: {exc}"
    try:
        import torch
        torch_version = torch.__version__
        cuda_available = torch.cuda.is_available()
    except Exception as exc:  # noqa: BLE001
        torch_version = None
        cuda_available = f"{type(exc).__name__}: {exc}"
    return {
        "schema": REFERENCE_SCHEMA,
        "checkpoint": str(path),
        "config_sha256": _sha256_file(config_path),
        "canvas": config["canvas_length"],
        "host_contract": asdict(contract.architecture) if contract.architecture else None,
        "issues": issues,
        "transformers_version": transformer_version,
        "diffusion_gemma_class": model_class,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "claims": ["host contract and import preflight only"],
        "not_claimed": list(NOT_CLAIMED),
    }


def _import_torch():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise GemmaReferenceError(
            "torch is required for the real-GPU reference; run inside the "
            "n164 reference environment"
        ) from exc
    return torch


def _import_transformers():
    try:
        import transformers
        from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    except Exception as exc:  # noqa: BLE001
        raise GemmaReferenceError(
            "transformers with diffusion_gemma is required; add the pinned "
            "5.12 deps to PYTHONPATH"
        ) from exc
    return transformers, AutoProcessor, DiffusionGemmaForBlockDiffusion


def load_frozen_model(
    checkpoint: str | Path,
    *,
    device: str = "cuda:0",
    attention: str = "sdpa",
    experts: str = "grouped_mm",
):
    """Load the real frozen DiffusionGemma model on the authorized GPU."""

    torch = _import_torch()
    _, AutoProcessor, model_cls = _import_transformers()
    device = resolve_device(device)
    if attention not in {"sdpa", "eager"}:
        raise GemmaReferenceError("attention must be 'sdpa' or 'eager'")
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    preflight_config(config).require_host_contract()
    started = __import__("time").perf_counter()
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    model = model_cls.from_pretrained(
        str(checkpoint),
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=attention,
        experts_implementation=experts,
        device_map={"": "cpu"},
    ).eval()
    model.to(device)
    elapsed = __import__("time").perf_counter() - started
    props = torch.cuda.get_device_properties(0)
    return {
        "model": model,
        "processor": processor,
        "tokenizer": processor.tokenizer,
        "meta": {
            "device": device,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_uuid": str(getattr(props, "uuid", "unknown")),
            "gpu_total_mib": props.total_memory // (1024**2),
            "attention": attention,
            "experts": experts,
            "dtype": "bfloat16",
            "load_seconds": elapsed,
        },
    }


def tokenize_prompt(processor, prompt: str, *, device: str = "cuda:0"):
    """Tokenize through the real checkpoint chat template."""

    torch = _import_torch()
    data = processor.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    if set(data) - {"input_ids", "attention_mask", "mm_token_type_ids"}:
        raise GemmaReferenceError(f"unexpected tokenizer keys: {sorted(data)}")
    if data["input_ids"].shape[0] != 1:
        raise GemmaReferenceError("reference requires batch one")
    if "mm_token_type_ids" in data and bool(data["mm_token_type_ids"].count_nonzero()):
        raise GemmaReferenceError("image token types are not modelled")
    return {key: value.to(device) for key, value in data.items()}


def encode_prompt(model, tokenized: Mapping[str, Any]):
    """Run the real frozen encoder and return its read-only KV cache."""

    torch = _import_torch()
    input_ids = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"].bool()
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise GemmaReferenceError("expected [1, prompt] input ids")
    if attention_mask.shape != input_ids.shape or not bool(attention_mask.all()):
        raise GemmaReferenceError("reference expects one unpadded text prompt")
    origin = input_ids.shape[1]
    cfg, kwargs = model._prepare_generation_config(None, max_new_tokens=GEMMA_BLOCK)
    if kwargs:
        raise GemmaReferenceError(f"unexpected generation kwargs: {sorted(kwargs)}")
    cache = model._prepare_cache_for_generation(cfg, 1, origin)
    pos = torch.arange(origin, dtype=torch.int32, device=input_ids.device).unsqueeze(0)
    ids, mask = model._prepare_encoder_inputs(
        input_ids, attention_mask, pos, cache, True, GEMMA_BLOCK, 1
    )
    if ids.shape != pos.shape:
        raise GemmaReferenceError("encoder input shape changed under preparation")
    outputs = model.model.encoder(
        input_ids=ids,
        attention_mask=mask,
        past_key_values=cache,
        position_ids=pos,
    )
    cache = outputs.past_key_values
    if cache.get_seq_length() != origin:
        raise GemmaReferenceError("encoder cache did not reach the prompt boundary")
    return cache, origin


def make_canvas(vocab_size: int, *, seed: int, device: str = "cuda:0"):
    """Create a real admissible random canvas exactly as the sampler does."""

    torch = _import_torch()
    if not _is_int(seed) or seed < 0:
        raise GemmaReferenceError("seed must be a nonnegative int")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    canvas = torch.randint(
        low=0,
        high=vocab_size,
        size=(1, GEMMA_BLOCK),
        device=device,
        generator=generator,
        dtype=torch.long,
    )
    if canvas.shape != (1, GEMMA_BLOCK):
        raise GemmaReferenceError("canvas shape changed")
    return canvas


@contextmanager
def _capture_decoder_hidden(model):
    captured: dict[str, Any] = {}

    def hook(_module, _args, output):
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None and isinstance(output, tuple):
            hidden = output[0]
        captured["hidden"] = hidden

    handle = model.model.decoder.register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


def _dense_mask(cache, canvas: Any, *, explicit: bool):
    """Return the mask argument for a dense forward.

    The native generation path passes a 2-D all-True mask, which the frozen
    mask helper shortcuts to ``None``.  The explicit mode passes a 4-D dict of
    the same all-True values, forcing the same explicit-mask SDPA path that the
    selected-row WaveKV path uses.  That is the only fair dense/sparse numeric
    parity comparison; it is not a kernel-speed claim.
    """

    torch = _import_torch()
    width = cache.get_seq_length() + canvas.shape[1]
    if not explicit:
        return torch.ones((1, width), dtype=torch.bool, device=canvas.device)
    mask = torch.ones((1, 1, canvas.shape[1], width), dtype=torch.bool,
                      device=canvas.device)
    return {"full_attention": mask, "sliding_attention": mask}


def dense_forward(
    model,
    cache,
    canvas,
    *,
    explicit_mask: bool,
    conditioning=None,
    sc_mask=None,
):
    """Run the real frozen decoder over all 256 canvas rows."""

    torch = _import_torch()
    if canvas.shape != (1, GEMMA_BLOCK) or canvas.dtype != torch.long:
        raise GemmaReferenceError("expected one [1, 256] int64 canvas")
    origin = cache.get_seq_length()
    positions = torch.arange(
        origin, origin + GEMMA_BLOCK, dtype=torch.int32, device=canvas.device
    ).unsqueeze(0)
    mask = _dense_mask(cache, canvas, explicit=explicit_mask)
    with _capture_decoder_hidden(model) as captured, torch.inference_mode():
        outputs = model(
            decoder_input_ids=canvas,
            past_key_values=cache,
            decoder_position_ids=positions,
            decoder_attention_mask=mask,
            self_conditioning_logits=conditioning,
            self_conditioning_mask=sc_mask,
        )
    hidden = captured.get("hidden")
    if hidden is None or hidden.shape[:2] != (1, GEMMA_BLOCK):
        raise GemmaReferenceError("decoder hidden capture failed")
    return {"logits": outputs.logits, "hidden": hidden, "positions": positions}


def _load_canvas_projector():
    try:
        from experiments.t2t.serving_slots.gemma_strict_project import CanvasProjector
    except Exception as exc:  # noqa: BLE001
        raise GemmaReferenceError(
            "the frozen selected-row projector is required; add the repository "
            "root to PYTHONPATH"
        ) from exc
    return CanvasProjector


def _native_mask_shortcut(bank):
    """Drop an all-True WaveKV mask without changing visibility.

    ``WaveKV`` always materializes a boolean live-set mask.  For a single
    B=256 block that mask is all True.  Passing it to SDPA forces the math
    kernel (and disables GQA), while the frozen generation path passes no mask
    and uses the GQA/Flash kernel.  The two are mathematically the same
    visibility, but they are different numeric paths.  Dropping only the
    all-True mask preserves semantics and makes the sparse oracle comparable to
    the native dense forward.  Masks with any False entry are kept.
    """

    original = bank._build_attention_mask

    def wrapped(native_mask, q_len, prefix_len):
        mask = original(native_mask, q_len, prefix_len)
        if mask is not None and bool(mask.all()):
            return None
        return mask

    bank._build_attention_mask = wrapped
    return bank


def sparse_forward(
    model,
    cache,
    canvas,
    rows: Sequence[int],
    *,
    offer: int | None = None,
    bootstrap: bool = False,
    conditioning=None,
    sc_valid=None,
):
    """Run the frozen selected-row decoder, optionally after a full bootstrap."""

    rows = _canonical_rows(rows, GEMMA_BLOCK)
    offer = offer or next(
        tier for tier in sorted(GEMMA_REFERENCE_TIERS) if tier >= len(rows)
    )
    if offer not in GEMMA_REFERENCE_TIERS or offer < len(rows):
        raise GemmaReferenceError("offer must be a legal tier >= selected rows")
    torch = _import_torch()
    CanvasProjector = _load_canvas_projector()
    if canvas.shape != (1, GEMMA_BLOCK) or canvas.dtype != torch.long:
        raise GemmaReferenceError("expected one [1, 256] int64 canvas")
    projector = CanvasProjector(
        model, cache, origin=cache.get_seq_length(), ordinal=0
    )
    _native_mask_shortcut(projector.bank)
    with projector as lane, _capture_decoder_hidden(model) as captured, torch.inference_mode():
        if bootstrap and len(rows) < GEMMA_BLOCK:
            # Keep the same bank: the full bootstrap establishes every resident
            # row, then the selected rewrite reuses the unselected rows.  A new
            # projector here would silently turn this into a cold U-hole run.
            lane.project(canvas, tuple(range(GEMMA_BLOCK)), 256)
        logits = lane.project(
            canvas,
            rows,
            offer,
            conditioning=conditioning,
            sc_valid=sc_valid,
        )
    hidden = captured.get("hidden")
    if hidden is None or hidden.shape[:2] != (1, len(rows)):
        raise GemmaReferenceError("selected-row hidden capture failed")
    return {"logits": logits, "hidden": hidden, "rows": rows}


def tensor_metrics(reference, candidate) -> dict[str, Any]:
    """Compute the numerical metrics used by the reference gate."""

    torch = _import_torch()
    if reference.shape != candidate.shape:
        raise GemmaReferenceError(
            f"shape mismatch: {tuple(reference.shape)} vs {tuple(candidate.shape)}"
        )
    ref = reference.float()
    cand = candidate.float()
    diff = (ref - cand).abs()
    denom = ref.abs().clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(
        ref.flatten(), cand.flatten(), dim=0
    ).item()
    result = {
        "shape": list(reference.shape),
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "max_rel": (diff / denom).max().item(),
        "cosine": cosine,
        "exact_fraction": (reference == candidate).float().mean().item(),
        "finite": bool(torch.isfinite(ref).all() and torch.isfinite(cand).all()),
        "reference_abs_max": ref.abs().max().item(),
        "candidate_abs_max": cand.abs().max().item(),
    }
    if diff.ndim >= 2:
        row_max = diff.amax(dim=-1).flatten()
        row_mean = diff.mean(dim=-1).flatten()
        result["row_max_abs_p50"] = torch.quantile(row_max, 0.50).item()
        result["row_max_abs_p95"] = torch.quantile(row_max, 0.95).item()
        result["row_mean_abs_p50"] = torch.quantile(row_mean, 0.50).item()
        result["row_mean_abs_p95"] = torch.quantile(row_mean, 0.95).item()
    return result


def compare_rows(
    dense,
    selected,
    rows: Sequence[int],
    *,
    dense_hidden=None,
    selected_hidden=None,
) -> dict[str, Any]:
    """Compare selected rows of a dense [1,256,...] tensor to [1,q,...]."""

    torch = _import_torch()
    rows = _canonical_rows(rows, GEMMA_BLOCK)
    if dense.ndim != 3 or dense.shape[0] != 1:
        raise GemmaReferenceError("dense tensor must be [1, rows, ...]")
    if selected.ndim != 3 or selected.shape[:2] != (1, len(rows)):
        raise GemmaReferenceError("selected tensor must be [1, q, ...]")
    index = torch.tensor(rows, dtype=torch.long, device=dense.device)
    if dense.shape[1] == GEMMA_BLOCK:
        dense_rows = dense.index_select(1, index)
    elif dense.shape[1] == len(rows):
        dense_rows = dense
    else:
        raise GemmaReferenceError(
            f"dense tensor has {dense.shape[1]} rows, expected 256 or {len(rows)}"
        )
    logits = tensor_metrics(dense_rows, selected)
    top1_dense = dense_rows.argmax(dim=-1)
    top1_selected = selected.argmax(dim=-1)
    top5_dense = dense_rows.topk(5, dim=-1).indices
    top5_selected = selected.topk(5, dim=-1).indices
    top5_overlap = (
        (top5_dense.unsqueeze(-1) == top5_selected.unsqueeze(-2))
        .any(dim=-1)
        .float()
        .sum(dim=-1)
        .mean()
        .item()
    )
    result = {
        "rows": list(rows),
        "q": len(rows),
        "logits": logits,
        "top1_match_fraction": (top1_dense == top1_selected).float().mean().item(),
        "top5_overlap_fraction": top5_overlap,
        "top1_first_rows": [
            {
                "row": row,
                "dense": int(top1_dense[0, i].item()),
                "selected": int(top1_selected[0, i].item()),
            }
            for i, row in enumerate(rows[: min(8, len(rows))])
        ],
    }
    if dense_hidden is not None or selected_hidden is not None:
        if dense_hidden is None or selected_hidden is None:
            raise GemmaReferenceError("both hidden tensors must be supplied")
        if dense_hidden.shape[1] == GEMMA_BLOCK:
            dense_hidden_rows = dense_hidden.index_select(1, index)
        elif dense_hidden.shape[1] == len(rows):
            dense_hidden_rows = dense_hidden
        else:
            raise GemmaReferenceError(
                f"dense hidden has {dense_hidden.shape[1]} rows, "
                f"expected 256 or {len(rows)}"
            )
        result["hidden"] = tensor_metrics(dense_hidden_rows, selected_hidden)
    return result


def threshold_gate(
    metrics: Mapping[str, Any],
    *,
    max_abs: float,
    max_mean_abs: float,
    min_cosine: float,
) -> dict[str, Any]:
    """Apply explicit numeric thresholds to one comparison."""

    passed = (
        bool(metrics.get("finite"))
        and float(metrics.get("max_abs", math.inf)) <= max_abs
        and float(metrics.get("mean_abs", math.inf)) <= max_mean_abs
        and float(metrics.get("cosine", -math.inf)) >= min_cosine
    )
    return {
        "passed": passed,
        "limits": {
            "max_abs": max_abs,
            "max_mean_abs": max_mean_abs,
            "min_cosine": min_cosine,
        },
    }


def _time_call(fn, *, warmup: int, repeats: int) -> dict[str, Any]:
    torch = _import_torch()
    if warmup < 0 or repeats < 1:
        raise GemmaReferenceError("warmup must be >= 0 and repeats >= 1")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    ordered = sorted(samples)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "repeats": repeats,
        "warmup": warmup,
        "median_ms": median(samples),
        "p95_ms": ordered[p95_index],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def _timed_dense(
    model,
    cache,
    canvas,
    *,
    explicit_mask: bool,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    return _time_call(
        lambda: dense_forward(model, cache, canvas, explicit_mask=explicit_mask),
        warmup=warmup,
        repeats=repeats,
    )


def _timed_sparse(
    model,
    cache,
    canvas,
    rows: Sequence[int],
    *,
    offer: int,
    bootstrap: bool,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    torch = _import_torch()
    CanvasProjector = _load_canvas_projector()
    rows = _canonical_rows(rows, GEMMA_BLOCK)
    projector = CanvasProjector(model, cache, origin=cache.get_seq_length(), ordinal=0)
    _native_mask_shortcut(projector.bank)
    with projector as lane, torch.inference_mode():
        if bootstrap and len(rows) < GEMMA_BLOCK:
            lane.project(canvas, tuple(range(GEMMA_BLOCK)), 256)
        return _time_call(
            lambda: lane.project(canvas, rows, offer),
            warmup=warmup,
            repeats=repeats,
        )


def _canvas_digest(canvas) -> str:
    return _sha256_json(canvas.detach().cpu().tolist())


def _compact_state(canvas, *, seed: int) -> dict[str, Any]:
    values = canvas.detach().cpu().tolist()[0]
    return {
        "seed": seed,
        "canvas": GEMMA_BLOCK,
        "canvas_sha256": _canvas_digest(canvas),
        "first_16": values[:16],
        "last_8": values[-8:],
        "min": min(values),
        "max": max(values),
    }


def _attention_sglang_probe(checkpoint: str | Path) -> dict[str, Any]:
    """Check whether the pinned SGLang attention op and model entry exist."""

    result: dict[str, Any] = {
        "schema": "mixedq-gemma-sglang-reuse-probe-v1",
        "checkpoint": str(checkpoint),
        "sglang_import": None,
        "triton_extend_import": None,
        "model_entry": None,
        "execution_ok": False,
        "claims": [],
        "not_claimed": list(NOT_CLAIMED),
    }
    try:
        import sglang  # noqa: F401
        result["sglang_import"] = "ok"
    except Exception as exc:  # noqa: BLE001
        result["sglang_import"] = f"{type(exc).__name__}: {exc}"
        return result
    try:
        from sglang.srt.layers.attention.triton_ops.extend_attention import (
            extend_attention_fwd_unified,
        )
        result["triton_extend_import"] = "ok"
        result["triton_extend_symbol"] = extend_attention_fwd_unified.__module__
    except Exception as exc:  # noqa: BLE001
        result["triton_extend_import"] = f"{type(exc).__name__}: {exc}"
    try:
        from sglang.srt import models as sglang_models
        names = sorted(
            name for name in dir(sglang_models)
            if "Diffusion" in name or "Gemma" in name
        )
        result["model_entry"] = {
            "candidate_names": names,
            "diffusion_gemma_entry": any("DiffusionGemma" in name for name in names),
        }
    except Exception as exc:  # noqa: BLE001
        result["model_entry"] = f"{type(exc).__name__}: {exc}"
    result["execution_ok"] = (
        result["sglang_import"] == "ok"
        and result["triton_extend_import"] == "ok"
        and isinstance(result["model_entry"], dict)
        and result["model_entry"].get("diffusion_gemma_entry") is True
    )
    result["single_layer_kernel_probe"] = _sglang_attention_smoke()
    return result


def _sglang_attention_smoke() -> dict[str, Any]:
    """Real one-layer SGLang Triton vs SDPA check on Gemma B256 geometry.

    This is a backend-reuse probe only.  It does not load weights and is not a
    DiffusionGemma forward.  It answers whether the pinned SGLang
    ``extend_attention_fwd_unified`` kernel can execute the real per-layer
    geometry (16 Q heads, 2/8 KV heads, head dim 512/256, non-causal B256).
    """

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"torch import: {exc}"}
    if not torch.cuda.is_available():
        return {"ok": False, "reason": "CUDA is not available"}
    try:
        from sglang.srt.layers.attention.triton_ops.extend_attention import (
            extend_attention_fwd_unified,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"SGLang kernel import: {exc}"}

    results: dict[str, Any] = {"ok": True, "layers": {}}
    prefix, canvas = 64, 256
    total = prefix + canvas
    for name, hq, hkv, dim, window in (
        ("full_attention", 16, 2, 512, -1),
        ("sliding_attention", 16, 8, 256, 1024),
    ):
        try:
            generator = torch.Generator(device="cuda:0")
            generator.manual_seed(20261202)
            q = torch.randn((canvas, hq, dim), device="cuda:0",
                            dtype=torch.bfloat16, generator=generator)
            k = torch.randn((total, hkv, dim), device="cuda:0",
                            dtype=torch.bfloat16, generator=generator)
            v = torch.randn((total, hkv, dim), device="cuda:0",
                            dtype=torch.bfloat16, generator=generator)
            out = torch.empty_like(q)
            qo = torch.tensor([0, canvas], dtype=torch.int32, device="cuda:0")
            kv = torch.tensor([0, total], dtype=torch.int32, device="cuda:0")
            indices = torch.arange(total, dtype=torch.int32, device="cuda:0")
            prefix_lens = torch.tensor([prefix], dtype=torch.int32, device="cuda:0")
            extend_attention_fwd_unified(
                q,
                out,
                k,
                v,
                qo,
                kv,
                indices,
                prefix_lens,
                canvas,
                sm_scale=1.0,
                is_causal=False,
                sliding_window_size=window,
            )
            q_s = q.transpose(0, 1).unsqueeze(0)
            k_s = k.transpose(0, 1).unsqueeze(0)
            v_s = v.transpose(0, 1).unsqueeze(0)
            reference = torch.nn.functional.scaled_dot_product_attention(
                q_s, k_s, v_s, is_causal=False, scale=1.0, enable_gqa=True
            )
            reference = reference[0].transpose(0, 1).contiguous()
            metrics = tensor_metrics(reference, out)
            results["layers"][name] = {
                "ok": True,
                "geometry": {
                    "q_heads": hq,
                    "kv_heads": hkv,
                    "head_dim": dim,
                    "prefix": prefix,
                    "canvas": canvas,
                    "sliding_window_size": window,
                },
                "sdpa_vs_sglang": metrics,
                "gate": threshold_gate(
                    metrics,
                    max_abs=0.05,
                    max_mean_abs=0.002,
                    min_cosine=0.9999,
                ),
            }
        except Exception as exc:  # noqa: BLE001
            results["layers"][name] = {
                "ok": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
            results["ok"] = False
    results["claims"] = [
        "single-layer SGLang Triton unified-extend kernel on real Gemma geometry"
    ]
    results["not_claimed"] = [
        "not a DiffusionGemma model forward",
        "not an SGLang ModelRunner/ForwardBatch forward",
    ]
    return results


def run_reference(
    checkpoint: str | Path,
    *,
    prompt: str = DEFAULT_PROMPT,
    seed: int = DEFAULT_SEED,
    q_tiers: Sequence[int] = (128, 64, 32),
    device: str = "cuda:0",
    attention: str = "sdpa",
    experts: str = "grouped_mm",
    warmup: int = 3,
    repeats: int = 10,
    timing: bool = True,
    sglang_probe: bool = False,
) -> dict[str, Any]:
    """Run the real-GPU B256 oracle and return a JSON-serializable receipt."""

    torch = _import_torch()
    device = resolve_device(device)
    if not torch.cuda.is_available():
        raise GemmaReferenceError("CUDA is not available")
    if torch.cuda.device_count() != 1:
        raise GemmaReferenceError(
            "the reference process must see exactly one GPU (set "
            "CUDA_VISIBLE_DEVICES to GPU 0)"
        )
    plan = build_reference_plan(q_tiers=q_tiers)
    pre = preflight(checkpoint)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    loaded = load_frozen_model(
        checkpoint, device=device, attention=attention, experts=experts
    )
    model = loaded["model"]
    meta = loaded["meta"]
    tokenized = tokenize_prompt(loaded["processor"], prompt, device=device)
    prompt_ids = tokenized["input_ids"].detach().cpu().tolist()[0]
    cache, origin = encode_prompt(model, tokenized)
    canvas = make_canvas(
        model.config.text_config.vocab_size, seed=seed, device=device
    )

    # Native generation mask path: 2-D all-True -> frozen mask helper -> None.
    dense_native = dense_forward(model, cache, canvas, explicit_mask=False)
    dense_native_repeat = dense_forward(model, cache, canvas, explicit_mask=False)
    # Explicit 4-D all-True mask: same SDPA path as the selected-row WaveKV.
    dense_masked = dense_forward(model, cache, canvas, explicit_mask=True)
    # Real frozen selected-row path, cold full 256 bootstrap.
    sparse_full = sparse_forward(
        model, cache, canvas, tuple(range(GEMMA_BLOCK)), offer=256
    )

    comparisons: dict[str, Any] = {
        "sparse_full_vs_dense_native": compare_rows(
            dense_native["logits"],
            sparse_full["logits"],
            plan.full_rows,
            dense_hidden=dense_native["hidden"],
            selected_hidden=sparse_full["hidden"],
        ),
        "sparse_full_vs_dense_masked": compare_rows(
            dense_masked["logits"],
            sparse_full["logits"],
            plan.full_rows,
            dense_hidden=dense_masked["hidden"],
            selected_hidden=sparse_full["hidden"],
        ),
        "dense_masked_vs_dense_native": compare_rows(
            dense_native["logits"],
            dense_masked["logits"],
            plan.full_rows,
            dense_hidden=dense_native["hidden"],
            selected_hidden=dense_masked["hidden"],
        ),
        "dense_native_repeat": compare_rows(
            dense_native["logits"],
            dense_native_repeat["logits"],
            plan.full_rows,
            dense_hidden=dense_native["hidden"],
            selected_hidden=dense_native_repeat["hidden"],
        ),
    }
    comparisons["sparse_full_vs_dense_native"]["gate"] = threshold_gate(
        comparisons["sparse_full_vs_dense_native"]["logits"],
        max_abs=0.05,
        max_mean_abs=0.002,
        min_cosine=0.99999,
    )
    comparisons["sparse_full_vs_dense_masked"]["gate"] = {
        "passed": None,
        "not_a_parity_gate": True,
        "kernel_path_contrast": True,
        "note": "explicit all-True mask vs native no-mask SDPA path",
    }
    comparisons["sparse_full_vs_dense_masked"]["kernel_path_note"] = (
        "explicit all-True mask forces the SDPA math path; the sparse path "
        "now drops the all-True mask to match the native GQA path"
    )
    comparisons["dense_masked_vs_dense_native"]["gate"] = {
        "passed": None,
        "not_a_parity_gate": True,
        "kernel_path_contrast": True,
    }
    comparisons["dense_native_repeat"]["gate"] = {
        "passed": bool(
            comparisons["dense_native_repeat"]["logits"]["exact_fraction"] == 1.0
            and comparisons["dense_native_repeat"]["logits"]["max_abs"] == 0.0
        ),
        "exact": True,
    }

    # Cold subset: U holes are absent, so this must *not* be compared to a
    # dense all-row output as a parity failure.  It is recorded as a boundary.
    sparse_cold = sparse_forward(
        model, cache, canvas, plan.cold_rows, offer=128, bootstrap=False
    )
    comparisons["cold_subset_vs_dense_native"] = compare_rows(
        dense_native["logits"],
        sparse_cold["logits"],
        plan.cold_rows,
        dense_hidden=dense_native["hidden"],
        selected_hidden=sparse_cold["hidden"],
    )
    comparisons["cold_subset_vs_dense_native"]["semantic_boundary"] = (
        "U holes are absent; sparse cold output is not expected to equal dense"
    )
    comparisons["cold_subset_vs_dense_native"]["gate"] = {
        "passed": None,
        "not_a_parity_gate": True,
    }

    # All-resident partial rewrites.  Only the selected rows change; resident
    # rows keep the bootstrap K/V.  This is the real sparse write/reuse path.
    for q in plan.q_tiers:
        rows = plan.rows_for(q)
        index = torch.tensor(rows, dtype=torch.long, device=canvas.device)
        updated = canvas.clone()
        proposed = dense_native["logits"][0].index_select(0, index).argmax(dim=-1)
        changed = proposed != canvas[0].index_select(0, index)
        if not bool(changed.any()):
            proposed = (canvas[0].index_select(0, index) + 1) % model.config.text_config.vocab_size
        updated[0].index_copy_(0, index, proposed)
        dense_step = dense_forward(model, cache, updated, explicit_mask=False)
        sparse_step = sparse_forward(
            model,
            cache,
            updated,
            rows,
            offer=q,
            bootstrap=True,
        )
        sparse_updated_full = sparse_forward(
            model, cache, updated, tuple(range(GEMMA_BLOCK)), offer=256
        )
        key = f"all_resident_q{q}_vs_dense_native"
        comparisons[key] = compare_rows(
            dense_step["logits"],
            sparse_step["logits"],
            rows,
            dense_hidden=dense_step["hidden"],
            selected_hidden=sparse_step["hidden"],
        )
        comparisons[key]["changed_rows"] = int(changed.sum().item())
        comparisons[key]["gate"] = {
            "passed": bool(
                comparisons[key]["logits"]["finite"]
                and comparisons[key]["top1_match_fraction"] == 1.0
            ),
            "top1_only": True,
            "shape_dependent_bf16": True,
            "note": (
                "selected q<B uses a different physical Q shape than the "
                "dense B oracle; logits are not a bitwise gate"
            ),
        }
        # Isolate the q-size effect from dense-vs-sparse kernel dispatch:
        # both sides here are the same WaveKV path on the same updated canvas.
        key = f"all_resident_q{q}_vs_sparse_full_updated"
        comparisons[key] = compare_rows(
            sparse_updated_full["logits"],
            sparse_step["logits"],
            rows,
            dense_hidden=sparse_updated_full["hidden"],
            selected_hidden=sparse_step["hidden"],
        )
        comparisons[key]["gate"] = {
            "passed": bool(
                comparisons[key]["logits"]["finite"]
                and comparisons[key]["top1_match_fraction"] == 1.0
            ),
            "top1_only": True,
            "shape_dependent_bf16": True,
            "note": "same WaveKV path; isolates physical Q shape",
        }
        comparisons[f"sparse_full_updated_q{q}_vs_dense_native"] = compare_rows(
            dense_step["logits"],
            sparse_updated_full["logits"],
            plan.full_rows,
            dense_hidden=dense_step["hidden"],
            selected_hidden=sparse_updated_full["hidden"],
        )
        comparisons[f"sparse_full_updated_q{q}_vs_dense_native"]["gate"] = threshold_gate(
            comparisons[f"sparse_full_updated_q{q}_vs_dense_native"]["logits"],
            max_abs=0.05,
            max_mean_abs=0.002,
            min_cosine=0.99999,
        )
        if q == 64:
            repeat = sparse_forward(
                model, cache, updated, rows, offer=q, bootstrap=True
            )
            comparisons["all_resident_q64_repeat"] = compare_rows(
                sparse_step["logits"],
                repeat["logits"],
                rows,
                dense_hidden=sparse_step["hidden"],
                selected_hidden=repeat["hidden"],
            )
            comparisons["all_resident_q64_repeat"]["gate"] = {
                "passed": bool(
                    comparisons["all_resident_q64_repeat"]["logits"][
                        "exact_fraction"
                    ] == 1.0
                    and comparisons["all_resident_q64_repeat"]["logits"][
                        "max_abs"
                    ] == 0.0
                ),
                "exact": True,
            }

    full_precision = comparisons["sparse_full_vs_dense_native"]
    precision = {
        "full_256": {
            "top1_match_fraction": full_precision["top1_match_fraction"],
            "top5_overlap_fraction": full_precision["top5_overlap_fraction"],
            "max_abs": full_precision["logits"]["max_abs"],
            "mean_abs": full_precision["logits"]["mean_abs"],
            "exact_fraction": full_precision["logits"]["exact_fraction"],
        },
        "selected_q": {
            str(q): {
                "top1_match_fraction": comparisons[
                    f"all_resident_q{q}_vs_dense_native"
                ]["top1_match_fraction"],
                "top5_overlap_fraction": comparisons[
                    f"all_resident_q{q}_vs_dense_native"
                ]["top5_overlap_fraction"],
                "max_abs": comparisons[
                    f"all_resident_q{q}_vs_dense_native"
                ]["logits"]["max_abs"],
                "mean_abs": comparisons[
                    f"all_resident_q{q}_vs_dense_native"
                ]["logits"]["mean_abs"],
                "exact_fraction": comparisons[
                    f"all_resident_q{q}_vs_dense_native"
                ]["logits"]["exact_fraction"],
            }
            for q in plan.q_tiers
        },
        "cold_u_hole_boundary": {
            "top1_match_fraction": comparisons[
                "cold_subset_vs_dense_native"
            ]["top1_match_fraction"],
            "top5_overlap_fraction": comparisons[
                "cold_subset_vs_dense_native"
            ]["top5_overlap_fraction"],
            "expected": "not a parity gate",
        },
        "repeat": {
            "dense_native_exact_fraction": comparisons[
                "dense_native_repeat"
            ]["logits"]["exact_fraction"],
            "q64_exact_fraction": comparisons.get(
                "all_resident_q64_repeat", {}
            ).get("logits", {}).get("exact_fraction"),
        },
        "note": (
            "top1/top5 are the precision gates.  Selected q<B has a different "
            "physical Q shape than dense B; its BF16 logits are recorded but "
            "not used as a bitwise gate."
        ),
    }

    timing_result: dict[str, Any] | None = None
    if timing:
        timing_result = {
            "dense_native_256": _timed_dense(
                model, cache, canvas, explicit_mask=False,
                warmup=warmup, repeats=repeats,
            ),
            "dense_masked_256": _timed_dense(
                model, cache, canvas, explicit_mask=True,
                warmup=warmup, repeats=repeats,
            ),
            "sparse_full_256": _timed_sparse(
                model, cache, canvas, tuple(range(GEMMA_BLOCK)),
                offer=256, bootstrap=False, warmup=warmup, repeats=repeats,
            ),
        }
        for q in plan.q_tiers:
            timing_result[f"sparse_q{q}_all_resident"] = _timed_sparse(
                model, cache, canvas, plan.rows_for(q),
                offer=q, bootstrap=True, warmup=warmup, repeats=repeats,
            )
        timing_result["note"] = (
            "dense_native_256 and sparse_full_256 use the native no-mask "
            "path; dense_masked_256 is a kernel-path contrast. sparse q<256 "
            "is less work and is not a speedup claim. No uniform-vs-mixed "
            "comparison is claimed."
        )

    torch.cuda.synchronize()
    free_after = torch.cuda.mem_get_info()[0]
    result = {
        "schema": REFERENCE_SCHEMA,
        "checkpoint": str(checkpoint),
        "config_sha256": pre["config_sha256"],
        "prompt": {
            "text": prompt,
            "sha256": sha256(prompt.encode()).hexdigest(),
            "length": len(prompt_ids),
            "ids": prompt_ids,
        },
        "state": _compact_state(canvas, seed=seed),
        "plan": plan.as_dict(),
        "meta": {
            **meta,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transformers_version": __import__("transformers").__version__,
            "free_mib_before_model": free_before // (1024**2),
            "free_mib_after_run": free_after // (1024**2),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() // (1024**2),
            "peak_reserved_mib": torch.cuda.max_memory_reserved() // (1024**2),
        },
        "comparisons": comparisons,
        "precision": precision,
        "timing": timing_result,
        "sglang_probe": _attention_sglang_probe(checkpoint) if sglang_probe else None,
        "claims": [
            "real frozen HF encoder+decoder B=256 forward on GPU 0",
            "real frozen selected-row CanvasProjector/WaveKV forward",
            "all-resident selected rows compared against the dense oracle",
            "cold U-hole state compared only as an explicit semantic boundary",
        ],
        "not_claimed": list(NOT_CLAIMED),
    }
    result["receipt_sha256"] = _sha256_json(
        {key: value for key, value in result.items() if key != "receipt_sha256"}
    )
    return result


def compact_receipt(result: Mapping[str, Any]) -> dict[str, Any]:
    """Reduce a full run receipt to the compact evidence kept in docs."""

    comparisons = {}
    for name, value in result.get("comparisons", {}).items():
        entry = {
            "q": value.get("q"),
            "rows_sha256": _sha256_json(value.get("rows")),
            "top1_match_fraction": value.get("top1_match_fraction"),
            "logits": value.get("logits"),
            "hidden": value.get("hidden"),
            "gate": value.get("gate"),
            "semantic_boundary": value.get("semantic_boundary"),
            "changed_rows": value.get("changed_rows"),
        }
        comparisons[name] = entry
    return {
        "schema": result.get("schema"),
        "receipt_sha256": result.get("receipt_sha256"),
        "checkpoint": result.get("checkpoint"),
        "config_sha256": result.get("config_sha256"),
        "prompt": {
            key: result.get("prompt", {}).get(key)
            for key in ("sha256", "length")
        },
        "state": result.get("state"),
        "plan": result.get("plan"),
        "meta": result.get("meta"),
        "comparisons": comparisons,
        "precision": result.get("precision"),
        "timing": result.get("timing"),
        "sglang_probe": result.get("sglang_probe"),
        "claims": result.get("claims"),
        "not_claimed": result.get("not_claimed"),
    }


__all__ = [
    "DEFAULT_PROMPT",
    "DEFAULT_SEED",
    "GEMMA_REFERENCE_TIERS",
    "GemmaReferenceError",
    "GemmaReferencePlan",
    "NOT_CLAIMED",
    "REFERENCE_SCHEMA",
    "build_reference_plan",
    "compact_receipt",
    "compare_rows",
    "dense_forward",
    "encode_prompt",
    "load_frozen_model",
    "make_canvas",
    "preflight",
    "resolve_device",
    "run_reference",
    "sparse_forward",
    "spread_rows",
    "threshold_gate",
    "tensor_metrics",
    "tokenize_prompt",
]
