"""Shared accounting and per-question output assembly for both serving arms."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .workload import QueuePlan


class LedgerError(ValueError):
    """The native/Mixed-Q ledger is internally inconsistent."""


def phase_metrics(result: Mapping[str, Any], *, t2t: int | None = None) -> dict[str, Any]:
    forwards = result["decoder_forwards"]
    rows = result["decoder_query_rows"]
    m2t = result["decoder_m2t"]
    participations = result["decoder_request_participations"]
    delivered = result["committed_non_special_tokens"]
    wall = result["wall_seconds"]
    if min(forwards, rows, participations) <= 0 or wall <= 0:
        raise LedgerError("nonpositive decoder ledger or wall time")
    if m2t is None or not 0 <= m2t <= rows:
        raise LedgerError("M2T is unavailable or exceeds physical Q")
    if (sum(row["decoder_m2t"] for row in result["results"]) != m2t
            or sum(row["decoder_q"] for row in result["results"]) != rows
            or sum(row["decoder_forwards"] for row in result["results"]) != participations
            or sum(result["decoder_occupancy_histogram"].values()) != forwards
            or sum(int(n) * v for n, v in result["decoder_occupancy_histogram"].items())
            != participations
            or sum(row["committed_tokens"] for row in result["results"]) != delivered):
        raise LedgerError("request and physical ledgers disagree")
    if t2t is not None and (t2t < 0 or t2t > rows):
        raise LedgerError("T2T is outside [0, physical Q]")
    return {
        "completed_requests": result["completed_requests"],
        "wall_seconds": wall,
        "requests_per_second": result["requests_per_second"],
        "decoder_forwards": forwards,
        "decoder_q": rows,
        "decoder_m2t": m2t,
        "decoder_t2t": t2t,
        "t2t_status": "observed" if t2t is not None else
                      "unavailable; native DLLM scheduler exposes MASK->token only",
        "decoder_request_participations": participations,
        "delivered_non_special": delivered,
        "delivered_tokens_per_second": delivered / wall,
        "tpf": m2t / forwards,
        "m2t_per_participation": m2t / participations,
        "q_per_forward": rows / forwards,
        "actual_q_per_participation": rows / participations,
        "t2t_per_forward": (t2t / forwards) if t2t is not None else None,
        "occupancy": result["decoder_occupancy_histogram"],
        "truncations": result["truncations"],
    }


def combine_phases(warmup: Mapping[str, Any] | None, measurement: Mapping[str, Any],
                   *, warmup_t2t: int | None = None,
                   measurement_t2t: int | None = None) -> dict[str, Any]:
    totals = ("completed_requests", "wall_seconds", "decoder_forwards",
              "decoder_q", "decoder_m2t", "decoder_request_participations",
              "delivered_non_special", "truncations")
    measured = phase_metrics(measurement, t2t=measurement_t2t)
    if warmup is None:
        warm = {key: None for key in measured}
        warm.update(dict.fromkeys(totals, 0))
        warm.update(decoder_t2t=0, t2t_status="no warmup", occupancy={})
    else:
        warm = phase_metrics(warmup, t2t=warmup_t2t)
    combined = {
        "warmup": warm,
        "measurement": measured,
        "total": {key: warm[key] + measured[key] for key in totals},
    }
    if warm["decoder_t2t"] is not None and measured["decoder_t2t"] is not None:
        combined["total"]["decoder_t2t"] = warm["decoder_t2t"] + measured["decoder_t2t"]
    else:
        combined["total"]["decoder_t2t"] = None
    return combined


def output_rows(
    plan: QueuePlan,
    result: Mapping[str, Any],
    *,
    t2t_by_rid: Mapping[str, int] | None = None,
    output_source: str | None = None,
) -> list[dict[str, Any]]:
    by_rid = {item.rid: item for item in plan.measurement}
    timing = result["requests"]
    if not isinstance(timing, Mapping) or set(timing) != set(by_rid):
        raise LedgerError("FIFO timing records differ from the formal queue")
    rows = []
    seen = set()
    for item_result in result["results"]:
        rid = item_result["rid"]
        item = by_rid.get(rid)
        if item is None:
            raise LedgerError(f"measurement result {rid!r} is not in the formal queue")
        if rid in seen:
            raise LedgerError(f"duplicate measurement result {rid!r}")
        seen.add(rid)
        t2t = None if t2t_by_rid is None else t2t_by_rid.get(rid)
        record = timing.get(rid, {})
        rows.append({
            "rid": rid,
            "phase": item.phase,
            "ordinal": item.ordinal,
            "queue_index": item.queue_index,
            "first_pass": item.first_pass,
            "task_id": item.task_id,
            "seed": item.seed,
            "output_ids": list(item_result["output_ids"]),
            "output_source": output_source,
            "stop": item_result["stop"],
            "truncated": item_result["stop"] == "cap",
            "committed_tokens": item_result["committed_tokens"],
            "decoder_forwards": item_result["decoder_forwards"],
            "decoder_q": item_result["decoder_q"],
            "decoder_m2t": item_result["decoder_m2t"],
            "decoder_t2t": t2t,
            "q_minus_m2t": item_result["decoder_q"] - item_result["decoder_m2t"],
            "prefill_q": item_result["prefill_q"],
            "admitted_ns": record.get("admitted_ns"),
            "finished_ns": record.get("finished_ns"),
        })
    if seen != set(by_rid):
        missing = sorted(set(by_rid) - seen)
        raise LedgerError(f"measurement omitted requests: {missing[:5]}")
    rows.sort(key=lambda row: row["ordinal"])
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
