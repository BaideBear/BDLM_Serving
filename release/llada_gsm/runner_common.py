"""Shared manifests and speed-accounting wrappers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .workload import QueuePlan


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")


def plan_manifest(plan: QueuePlan, *, arm: str) -> dict[str, Any]:
    return {
        "schema": "llada-gsm-queue-plan-v1",
        "arm": arm,
        "batch": plan.batch,
        "unique_count": plan.unique_count,
        "measurement_count": plan.count,
        "warmup_count": plan.warmup_count,
        "cap": plan.cap,
        "first_pass_count": len(plan.first_pass()),
        "min_prompt_tokens": plan.min_prompt_tokens,
        "max_prompt_tokens": plan.max_prompt_tokens,
        "workload_sha256": plan.workload_sha256,
        "queue_sha256": plan.queue_sha256,
    }


def native_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    wall = raw["wall_seconds"]
    count = raw["request_count"]
    if wall <= 0:
        raise ValueError("native wall clock must be positive")
    completion_tokens = raw["delivered_non_special"]
    return {
        "wall_seconds": wall,
        "requests_per_second": count / wall,
        "delivered_text_tokens": completion_tokens,
        "delivered_text_tokens_per_second": (
            completion_tokens / wall if completion_tokens is not None else None),
        "decoder_forwards": None,
        "decoder_q": None,
        "decoder_m2t": None,
        "tpf": None,
        "counting_note": "native SGLang speed only; TPF/Q are unavailable and are not fabricated",
    }


def native_counter_audit() -> dict[str, Any]:
    """Explicit unavailable counter contract for native SGLang engine output."""
    names = ("decoder_forwards", "decoder_q", "decoder_m2t", "decoder_t2t")
    return {
        "schema": "llada-gsm-native-counter-audit-v1",
        "observed": False,
        "source": "native SGLang Engine.generate completion metadata",
        "available_fields": ["output_ids", "completion_tokens", "finish_reason"],
        "decoder_forwards": None,
        "decoder_q": None,
        "decoder_m2t": None,
        "decoder_t2t": None,
        "estimation_policy": "forbidden",
        "note": "F/Q/M2T/T2T are unavailable, not zero and not estimated",
        "names": list(names),
    }


def mixedq_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    required = ("wall_ms", "request_count", "committed", "M2T", "actual_Q", "decoder_F")
    missing = [key for key in required if raw.get(key) is None]
    if missing:
        raise ValueError(f"Mixed-Q summary lacks required counters: {missing}")
    wall = float(raw["wall_ms"]) / 1000.0
    if wall <= 0:
        raise ValueError("Mixed-Q wall clock must be positive")
    forwards = int(raw["decoder_F"])
    return {
        "wall_seconds": wall,
        "requests_per_second": int(raw["request_count"]) / wall,
        "delivered_non_special_tokens": int(raw["committed"]),
        "delivered_tokens_per_second": int(raw["committed"]) / wall,
        "decoder_forwards": forwards,
        "decoder_q": int(raw["actual_Q"]),
        "decoder_m2t": int(raw["M2T"]),
        "tpf": int(raw["M2T"]) / forwards,
        "q_per_forward": int(raw["actual_Q"]) / forwards,
    }


