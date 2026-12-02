"""Uniform batch-size/capacity sweep for native DiffusionGemma B=256.

This is a real HF/Transformers BF16 workload, not an SGLang forward.  Each batch
contains independent real prompts of the same prefix length.  The encoder runs
once per batch to build a batched prefix KV cache; the decoder then processes a
full [B, 256] canvas and materializes full [B, 256, vocab] logits.  Q rows/s is
computed from the decoder forward only.

The sweep deliberately keeps the physical work uniform: every request has the
same prefix length and the same Q=B=256 canvas, and there is no padding in the
decoder.  Prefix KV independence is checked by reversing the request order and
by comparing one batched item to a batch-one reference.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence


CAPACITY_SCHEMA = "mixedq-gemma-b256-capacity-v1"
DEFAULT_PREFIXES = (64, 512)
DEFAULT_BATCHES = (1, 2, 4, 8, 16, 32, 64)
CANVAS = 256
DEFAULT_SEED = 20261202

NOT_CLAIMED = (
    "not an SGLang ModelRunner/ForwardBatch forward",
    "not a mixed-Q result",
    "not a task-quality or TPF result",
    "not a long-context result beyond the measured prefixes",
)


class CapacityError(RuntimeError):
    """The requested capacity sweep is outside the implemented contract."""


def parse_csv_ints(text: str, *, name: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise CapacityError(f"{name} must be a comma-separated integer list") from exc
    if not values:
        raise CapacityError(f"{name} must not be empty")
    return values


def validate_prefixes(prefixes: Sequence[int]) -> tuple[int, ...]:
    values = tuple(prefixes)
    if not values or any(type(value) is not int or not 1 <= value <= 4096 for value in values):
        raise CapacityError("prefixes must be ints in [1, 4096]")
    if len(set(values)) != len(values):
        raise CapacityError("prefixes must be unique")
    return tuple(sorted(values))


def validate_batches(batches: Sequence[int]) -> tuple[int, ...]:
    values = tuple(batches)
    if not values or any(type(value) is not int or not 1 <= value <= 128 for value in values):
        raise CapacityError("batch sizes must be ints in [1, 128]")
    if len(set(values)) != len(values):
        raise CapacityError("batch sizes must be unique")
    return tuple(sorted(values))


def request_text(index: int, *, target_tokens: int) -> str:
    """Build a distinct, long-enough prompt text; tokenization truncates it."""

    if type(index) is not int or index < 0:
        raise CapacityError("request index must be a nonnegative int")
    if type(target_tokens) is not int or target_tokens < 1:
        raise CapacityError("target_tokens must be a positive int")
    seed_text = (
        f"Request {index}. Explain why the sky is blue and give a concise "
        f"summary with a concrete example. "
    )
    repeats = max(4, (target_tokens // 8) + 4)
    return f"Independent request id {index}.\n" + seed_text * repeats


def tokenize_exact_prefix(
    processor,
    index: int,
    target_tokens: int,
) -> dict[str, Any]:
    """Tokenize a real prompt and truncate it to exactly target_tokens."""

    text = request_text(index, target_tokens=target_tokens)
    ids = processor.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_ids = ids["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise CapacityError("tokenizer returned an unexpected batch shape")
    if input_ids.shape[1] < target_tokens:
        raise CapacityError(
            f"request {index} tokenized to {input_ids.shape[1]} < {target_tokens}"
        )
    selected = input_ids[:, :target_tokens].contiguous()
    return {
        "input_ids": selected,
        "attention_mask": selected.new_ones(selected.shape),
        "sha256": sha256(selected.cpu().tolist()[0].__repr__().encode()).hexdigest(),
        "source_sha256": sha256(text.encode()).hexdigest(),
    }


def q_rows_per_s(n: int, latency_ms: float, *, canvas: int = CANVAS) -> float:
    if type(n) is not int or n < 1 or latency_ms <= 0:
        raise CapacityError("invalid Q-rows/s inputs")
    return n * canvas * 1000.0 / latency_ms


def _tail_ratio(point: Mapping[str, Any]) -> float:
    median_ms = float(point.get("decoder_median_ms", math.inf))
    p95_ms = float(point.get("decoder_p95_ms", math.inf))
    if median_ms <= 0:
        return math.inf
    return p95_ms / median_ms


def classify_saturation(
    points: Sequence[Mapping[str, Any]],
    *,
    max_configured_batch: int,
    gain_threshold: float = 0.05,
    tail_limit: float = 0.20,
) -> dict[str, Any]:
    """Classify plateau / OOM / not-reached from real sweep points.

    A plateau needs at least three consecutive feasible batch sizes whose
    median throughput is within ``gain_threshold`` of the overall peak and
    whose p95/median tail ratio is at most ``tail_limit``.  One noisy point is
    never enough.  OOM and an unfinished rising curve are reported separately.
    """

    if gain_threshold <= 0 or tail_limit <= 0:
        raise CapacityError("gain_threshold and tail_limit must be positive")
    ordered = sorted(points, key=lambda point: int(point["n"]))
    feasible = [
        point for point in ordered
        if point.get("status") == "ok"
        and point.get("q_rows_per_s_median") is not None
        and point.get("decoder_median_ms", 0) > 0
    ]
    oom_points = [point for point in ordered if point.get("status") == "oom"]
    oom_at = int(oom_points[0]["n"]) if oom_points else None
    if len(feasible) < 3:
        return {
            "classification": "insufficient_points",
            "feasible_points": len(feasible),
            "oom_at": oom_at,
            "peak_n": max(feasible, key=lambda p: p["q_rows_per_s_median"])["n"] if feasible else None,
            "peak_q_rows_per_s": (
                max(p["q_rows_per_s_median"] for p in feasible) if feasible else None
            ),
            "plateau_start_n": None,
            "saturation_anchor_n": feasible[-1]["n"] if feasible else None,
            "tail_noisy_n": [
                point["n"] for point in feasible
                if _tail_ratio(point) > (1.0 + tail_limit)
            ],
            "reason": "fewer than three feasible points; saturation is not observable",
        }

    peak = max(float(point["q_rows_per_s_median"]) for point in feasible)
    peak_n = min(
        int(point["n"]) for point in feasible
        if float(point["q_rows_per_s_median"]) == peak
    )
    stable = [
        point for point in feasible
        if float(point["q_rows_per_s_median"]) >= (1.0 - gain_threshold) * peak
        and _tail_ratio(point) <= (1.0 + tail_limit)
    ]

    # A failed planned measurement must break a run.
    best_run: list[Mapping[str, Any]] = []
    current: list[Mapping[str, Any]] = []
    for point in ordered:
        if point in stable:
            current.append(point)
            if len(current) > len(best_run):
                best_run = list(current)
        else:
            current = []

    last = feasible[-1]
    last_gain = (
        float(last["q_rows_per_s_median"]) / float(feasible[-2]["q_rows_per_s_median"]) - 1.0
        if len(feasible) >= 2 else math.inf
    )
    tail_noisy = [
        point["n"] for point in feasible
        if _tail_ratio(point) > (1.0 + tail_limit)
    ]

    if len(best_run) >= 3:
        start = best_run[0]
        at_max = int(last["n"]) == int(max_configured_batch)
        if int(start["n"]) == int(last["n"]):
            classification = "insufficient_evidence"
            reason = "stable run begins at the last feasible point"
        elif oom_at is not None and int(oom_at) > int(last["n"]):
            classification = "plateau_then_oom"
            reason = "three-point stable throughput run before a failed larger batch"
        elif at_max and best_run[-1] is last:
            classification = "plateau_at_max_config"
            reason = "three-point stable throughput run through the largest configured batch"
        else:
            classification = "plateau"
            reason = "three-point stable throughput run before the largest feasible batch"
        plateau_start_n = int(start["n"])
        anchor = plateau_start_n
    elif oom_at is not None:
        classification = "oom_before_plateau"
        reason = "OOM occurred before three consecutive points reached the peak band"
        plateau_start_n = None
        anchor = peak_n
    elif int(last["n"]) == int(max_configured_batch) and last_gain > gain_threshold:
        classification = "not_reached"
        reason = "last configured batch still improves by more than the gain threshold"
        plateau_start_n = None
        anchor = peak_n
    elif int(last["n"]) < int(max_configured_batch):
        classification = "not_reached"
        reason = "sweep ended before the configured maximum and no stable run was found"
        plateau_start_n = None
        anchor = peak_n
    else:
        classification = "peak_then_decline"
        reason = "throughput peaked before the largest batch but did not form a stable run"
        plateau_start_n = None
        anchor = peak_n

    return {
        "classification": classification,
        "feasible_points": len(feasible),
        "oom_at": oom_at,
        "peak_n": peak_n,
        "peak_q_rows_per_s": peak,
        "plateau_start_n": plateau_start_n,
        "saturation_anchor_n": anchor,
        "last_gain": last_gain,
        "gain_threshold": gain_threshold,
        "tail_limit": tail_limit,
        "tail_noisy_n": tail_noisy,
        "stable_run_n": [int(point["n"]) for point in best_run],
        "reason": reason,
    }


def _import_torch():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise CapacityError(
            "torch is required; run inside the n164 GPU reference environment"
        ) from exc
    return torch


def _time_call(fn, *, warmup: int, repeats: int) -> dict[str, Any]:
    torch = _import_torch()
    if warmup < 0 or repeats < 1:
        raise CapacityError("warmup must be >= 0 and repeats >= 1")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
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
        "warmup": warmup,
        "repeats": repeats,
        "samples_ms": samples,
        "median_ms": median(samples),
        "p95_ms": ordered[p95_index],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def _empty_cuda() -> None:
    torch = _import_torch()
    gc.collect()
    torch.cuda.empty_cache()


def _encode_batch(model, input_ids, attention_mask):
    torch = _import_torch()
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    attention_mask = attention_mask.bool()
    n, prefix = input_ids.shape
    cfg, kwargs = model._prepare_generation_config(None, max_new_tokens=CANVAS)
    if kwargs:
        raise CapacityError(f"unexpected generation kwargs: {sorted(kwargs)}")
    cache = model._prepare_cache_for_generation(cfg, n, prefix)
    pos = torch.arange(prefix, dtype=torch.int32, device=input_ids.device).unsqueeze(0)
    pos = pos.expand(n, -1).contiguous()
    ids, mask = model._prepare_encoder_inputs(
        input_ids, attention_mask, pos, cache, True, CANVAS, n
    )
    with torch.inference_mode():
        outputs = model.model.encoder(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=cache,
            position_ids=pos,
        )
    return outputs.past_key_values


def _make_canvas_batch(vocab_size: int, n: int, *, seed: int, device: str):
    torch = _import_torch()
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randint(
        low=0,
        high=vocab_size,
        size=(n, CANVAS),
        device=device,
        dtype=torch.long,
        generator=generator,
    )


def _decoder_forward(model, cache, canvas: Any, *, prefix: int):
    torch = _import_torch()
    n = canvas.shape[0]
    positions = (
        torch.arange(prefix, prefix + CANVAS, dtype=torch.int32, device=canvas.device)
        .unsqueeze(0)
        .expand(n, -1)
        .contiguous()
    )
    mask = torch.ones((n, prefix + CANVAS), dtype=torch.bool, device=canvas.device)
    with torch.inference_mode():
        return model(
            past_key_values=cache,
            decoder_input_ids=canvas,
            decoder_position_ids=positions,
            decoder_attention_mask=mask,
        ).logits


def _build_prompt_batch(processor, n: int, prefix: int) -> list[dict[str, Any]]:
    return [tokenize_exact_prefix(processor, index, prefix) for index in range(n)]


def _stack_prompts(prompts: Sequence[Mapping[str, Any]]):
    torch = _import_torch()
    return (
        torch.cat([prompt["input_ids"] for prompt in prompts], dim=0),
        torch.cat([prompt["attention_mask"] for prompt in prompts], dim=0),
    )


def _compare_logits(torch, a, b) -> dict[str, Any]:
    if a.shape != b.shape:
        raise CapacityError(f"logit shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    diff = (a.float() - b.float()).abs()
    top1_a = a.argmax(dim=-1)
    top1_b = b.argmax(dim=-1)
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "exact_fraction": (a == b).float().mean().item(),
        "top1_match_fraction": (top1_a == top1_b).float().mean().item(),
    }


def _independence_check(
    model,
    processor,
    *,
    prefix: int,
    n: int,
    seed: int,
    device: str,
) -> dict[str, Any]:
    """Reverse request order; a cross-request KV leak changes the logits."""

    torch = _import_torch()
    prompts = _build_prompt_batch(processor, n, prefix)
    ids, mask = _stack_prompts(prompts)
    cache = _encode_batch(model, ids, mask)
    canvas = _make_canvas_batch(
        model.config.text_config.vocab_size, n, seed=seed, device=device
    )
    logits_a = _decoder_forward(model, cache, canvas, prefix=prefix).clone()
    del cache
    _empty_cuda()

    order = list(reversed(range(n)))
    rev_prompts = [prompts[i] for i in order]
    rev_ids, rev_mask = _stack_prompts(rev_prompts)
    rev_cache = _encode_batch(model, rev_ids, rev_mask)
    rev_canvas = canvas[order]
    logits_b = _decoder_forward(model, rev_cache, rev_canvas, prefix=prefix).clone()

    per_request = []
    for original in range(n):
        reversed_position = n - 1 - original
        per_request.append(
            _compare_logits(
                torch,
                logits_a[original],
                logits_b[reversed_position],
            )
        )
    del rev_cache, logits_b
    _empty_cuda()

    single_ids, single_mask = _stack_prompts(prompts[:1])
    single_cache = _encode_batch(model, single_ids, single_mask)
    single_logits = _decoder_forward(
        model, single_cache, canvas[:1], prefix=prefix
    ).clone()
    single_vs_batch = _compare_logits(torch, logits_a[0], single_logits[0])
    del single_cache, single_logits, logits_a
    _empty_cuda()
    return {
        "n": n,
        "prefix": prefix,
        "permutation": {
            "per_request": per_request,
            "min_top1_match_fraction": min(
                item["top1_match_fraction"] for item in per_request
            ),
            "max_abs": max(item["max_abs"] for item in per_request),
            "mean_abs": sum(item["mean_abs"] for item in per_request) / n,
        },
        "single_vs_batch_request0": single_vs_batch,
        "claim": (
            "request-order reversal and batch-one comparison; a prefix-KV "
            "cross-request leak would change the per-request logits"
        ),
    }


def _run_point(
    model,
    processor,
    *,
    prefix: int,
    n: int,
    seed: int,
    device: str,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    torch = _import_torch()
    _empty_cuda()
    torch.cuda.reset_peak_memory_stats()
    free_before = torch.cuda.mem_get_info()[0]
    prompts = _build_prompt_batch(processor, n, prefix)
    ids, mask = _stack_prompts(prompts)
    try:
        if len({p["sha256"] for p in prompts}) != n:
            raise CapacityError("tokenized requests are not distinct")
        encoder_timing = _time_call(
            lambda: _encode_batch(model, ids, mask),
            warmup=1,
            repeats=3,
        )
        cache = _encode_batch(model, ids, mask)
        canvas = _make_canvas_batch(
            model.config.text_config.vocab_size, n, seed=seed, device=device
        )
        decoder_timing = _time_call(
            lambda: _decoder_forward(model, cache, canvas, prefix=prefix),
            warmup=warmup,
            repeats=repeats,
        )
        # One full-logits materialization is retained for shape and checksum
        # evidence; the timed calls already materialized it every repeat.
        logits = _decoder_forward(model, cache, canvas, prefix=prefix)
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        free_after = torch.cuda.mem_get_info()[0]
        lo, hi = logits.aminmax()
        if list(logits.shape) != [n, CANVAS, model.config.text_config.vocab_size] or not all(
                math.isfinite(v.item()) for v in (lo, hi)):
            raise CapacityError("nonfinite or incomplete vocabulary logits")
        point = {
            "prefix": prefix,
            "n": n,
            "status": "ok",
            "total_q": n * CANVAS,
            "canvas": CANVAS,
            "encoder": encoder_timing,
            "decoder_median_ms": decoder_timing["median_ms"],
            "decoder_p95_ms": decoder_timing["p95_ms"],
            "decoder_min_ms": decoder_timing["min_ms"],
            "decoder_max_ms": decoder_timing["max_ms"],
            "decoder_repeats": decoder_timing["repeats"],
            "decoder_warmup": decoder_timing["warmup"],
            "decoder_samples_ms": decoder_timing["samples_ms"],
            "q_rows_per_s_median": q_rows_per_s(n, decoder_timing["median_ms"]),
            "q_rows_per_s_p95": q_rows_per_s(n, decoder_timing["p95_ms"]),
            "logits_shape": list(logits.shape),
            "logits_dtype": str(logits.dtype).removeprefix("torch."),
            "logits_min": lo.item(),
            "logits_max": hi.item(),
            "peak_allocated_mib": peak_allocated // (1024**2),
            "peak_reserved_mib": peak_reserved // (1024**2),
            "free_mib_before": free_before // (1024**2),
            "free_mib_after": free_after // (1024**2),
            "request_sha256": [prompt["sha256"] for prompt in prompts],
        }
        del logits, cache, canvas
        _empty_cuda()
        return point
    except torch.cuda.OutOfMemoryError as exc:
        _empty_cuda()
        return {
            "prefix": prefix,
            "n": n,
            "status": "oom",
            "phase": "encoder_or_decoder",
            "error": f"{type(exc).__name__}: {exc}",
            "free_mib_after": torch.cuda.mem_get_info()[0] // (1024**2),
        }
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        _empty_cuda()
        return {
            "prefix": prefix,
            "n": n,
            "status": "oom",
            "phase": "encoder_or_decoder",
            "error": f"{type(exc).__name__}: {exc}",
            "free_mib_after": torch.cuda.mem_get_info()[0] // (1024**2),
        }


def run_sweep(
    checkpoint: str | Path,
    *,
    prefixes: Sequence[int] = DEFAULT_PREFIXES,
    batches: Sequence[int] = DEFAULT_BATCHES,
    seed: int = DEFAULT_SEED,
    device: str = "cuda:0",
    attention: str = "sdpa",
    experts: str = "grouped_mm",
    warmup: int = 2,
    repeats: int = 5,
    independence_n: int = 4,
) -> dict[str, Any]:
    from bdlm_serving.runtime.mixedq_gemma_reference import (
        load_frozen_model,
        preflight,
        resolve_device,
    )

    torch = _import_torch()
    device = resolve_device(device)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise CapacityError("the sweep must see exactly one authorized GPU")
    prefixes = validate_prefixes(prefixes)
    batches = validate_batches(batches)
    if independence_n < 2 or independence_n not in batches:
        independence_n = min([n for n in batches if n >= 2] or [0])
    max_batch = max(batches)
    pre = preflight(checkpoint)
    loaded = load_frozen_model(
        checkpoint, device=device, attention=attention, experts=experts
    )
    model = loaded["model"]
    processor = loaded["processor"]
    started = time.time()

    results: dict[str, Any] = {
        "schema": CAPACITY_SCHEMA,
        "checkpoint": str(checkpoint),
        "config_sha256": pre["config_sha256"],
        "meta": {
            **loaded["meta"],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transformers_version": __import__("transformers").__version__,
            "max_batch": max_batch,
            "prefixes": list(prefixes),
            "batches": list(batches),
            "warmup": warmup,
            "repeats": repeats,
            "independence_n": independence_n,
            "seed": seed,
            "claim": (
                "native Transformers BF16 uniform B=256 batch sweep; decoder "
                "Q rows/s with full logits; independent real requests"
            ),
            "not_claimed": list(NOT_CLAIMED),
        },
        "prefixes": {},
        "independence": [],
        "started_epoch": int(started),
    }

    try:
        for prefix in prefixes:
            points = []
            for n in batches:
                point = _run_point(
                    model,
                    processor,
                    prefix=prefix,
                    n=n,
                    seed=seed + prefix * 1000 + n,
                    device=device,
                    warmup=warmup,
                    repeats=repeats,
                )
                points.append(point)
                print(f"prefix={prefix} n={n} {point['status']} "
                      f"median_ms={point.get('decoder_median_ms')}", flush=True)
                if point["status"] == "oom":
                    break
            summary = classify_saturation(
                points, max_configured_batch=max_batch
            )
            results["prefixes"][str(prefix)] = {
                "prefix": prefix,
                "points": points,
                "summary": summary,
            }

        for prefix in prefixes:
            n_check = independence_n
            if n_check < 2 or n_check > max_batch:
                continue
            results["independence"].append(
                _independence_check(
                    model,
                    processor,
                    prefix=prefix,
                    n=n_check,
                    seed=seed + prefix * 1000 + 999,
                    device=device,
                )
            )
    finally:
        del model, loaded
        _empty_cuda()

    results["finished_epoch"] = int(time.time())
    results["elapsed_seconds"] = time.time() - started
    results["compact"] = compact_result(results)
    return results


def compact_result(result: Mapping[str, Any]) -> dict[str, Any]:
    prefixes = {}
    for key, value in result.get("prefixes", {}).items():
        points = []
        for point in value.get("points", []):
            points.append({
                key: point.get(key)
                for key in (
                    "prefix", "n", "status", "total_q",
                    "decoder_median_ms", "decoder_p95_ms",
                    "q_rows_per_s_median", "q_rows_per_s_p95",
                    "peak_allocated_mib", "peak_reserved_mib",
                    "free_mib_after", "logits_shape", "logits_dtype",
                    "encoder", "error",
                )
            })
        prefixes[key] = {
            "prefix": value.get("prefix"),
            "points": points,
            "summary": value.get("summary"),
        }
    return {
        "schema": result.get("schema"),
        "checkpoint": result.get("checkpoint"),
        "config_sha256": result.get("config_sha256"),
        "meta": result.get("meta"),
        "prefixes": prefixes,
        "independence": result.get("independence"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "not_claimed": result.get("meta", {}).get("not_claimed"),
    }


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in {"capacity", "gemma", "b256", "sweep"}:
        raw[0] = "run"
    print(f"ARGV {raw}", flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    run = sub.add_parser("run", help="run the real GPU capacity sweep")
    run.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"))
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--compact-out", type=Path)
    run.add_argument(
        "--prefixes", default=os.environ.get("MIXEDQ_GEMMA_PREFIXES", "64,512")
    )
    run.add_argument(
        "--batches", default=os.environ.get("MIXEDQ_GEMMA_BATCHES", "1,2,4,8,16,32,64")
    )
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    run.add_argument("--experts", default="grouped_mm")
    run.add_argument(
        "--warmup", type=int, default=int(os.environ.get("MIXEDQ_GEMMA_WARMUP", "2"))
    )
    run.add_argument(
        "--repeats", type=int, default=int(os.environ.get("MIXEDQ_GEMMA_REPEATS", "5"))
    )
    run.add_argument(
        "--independence-n",
        type=int,
        default=int(os.environ.get("MIXEDQ_GEMMA_INDEPENDENCE_N", "4")),
    )

    args = parser.parse_args(raw)
    if args.action == "run" and args.checkpoint is None:
        parser.error("run requires --checkpoint or $CHECKPOINT")

    if args.action == "run":
        result = run_sweep(
            args.checkpoint,
            prefixes=parse_csv_ints(args.prefixes, name="prefixes"),
            batches=parse_csv_ints(args.batches, name="batches"),
            seed=args.seed,
            device=args.device,
            attention=args.attention,
            experts=args.experts,
            warmup=args.warmup,
            repeats=args.repeats,
            independence_n=args.independence_n,
        )
        _write(args.out, result)
        compact_out = args.compact_out
        if compact_out is None:
            compact_out = args.out.with_name(args.out.stem + ".compact.json")
        _write(compact_out, result["compact"])
        summary = {
            "schema": result["schema"],
            "checkpoint": result["checkpoint"],
            "config_sha256": result["config_sha256"],
            "meta": {
                key: result["meta"].get(key)
                for key in ("gpu_name", "gpu_uuid", "prefixes", "batches",
                            "warmup", "repeats", "independence_n")
            },
            "prefixes": {
                key: value["summary"]
                for key, value in result["prefixes"].items()
            },
            "independence": result["independence"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"WROTE {args.out}")
        print(f"WROTE {compact_out}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
