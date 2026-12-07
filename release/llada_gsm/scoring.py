"""Offline decode and official GSM8K scoring boundary.

No answer extraction lives here.  Engine text or the Mixed-Q token IDs exported
from the same inference are turned into completions, then
``release.gsm8k_workload.score_offline`` invokes the pinned upstream
``dataset.py:is_correct``.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from .workload import Workload


class ScoringError(ValueError):
    pass


def first_pass_rows(workload: Workload, rows: Iterable[Mapping[str, Any]]):
    by_ordinal: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        if row.get("first_pass") is not True:
            continue
        ordinal = row.get("ordinal")
        if type(ordinal) is not int or ordinal < 0 or ordinal >= workload.unique_count:
            raise ScoringError(f"first-pass output has invalid ordinal {ordinal!r}")
        if ordinal in by_ordinal:
            raise ScoringError(f"repeated first-pass ordinal {ordinal}")
        if row.get("queue_index") != ordinal:
            raise ScoringError(f"ordinal {ordinal} disagrees with queue_index")
        if row.get("task_id") != workload.samples[ordinal].task_id:
            raise ScoringError(f"ordinal {ordinal} disagrees with task_id")
        by_ordinal[ordinal] = row
    if set(by_ordinal) != set(range(workload.unique_count)):
        missing = sorted(set(range(workload.unique_count)) - set(by_ordinal))
        raise ScoringError(f"first pass is incomplete; missing ordinals {missing[:10]}")
    return [by_ordinal[index] for index in range(workload.unique_count)]


def _completion(row: Mapping[str, Any], tokenizer, task_id: str) -> str:
    text = row.get("text")
    if isinstance(text, str):
        return text
    ids = row.get("output_ids")
    if (not isinstance(ids, list)
            or any(type(value) is not int or value < 0 for value in ids)):
        raise ScoringError(f"{task_id}: no engine text or exported output_ids from this inference")
    if not ids:
        return ""
    try:
        try:
            return tokenizer.decode(list(ids), skip_special_tokens=True)
        except TypeError:
            return tokenizer.decode(list(ids))
    except Exception as exc:
        raise ScoringError(f"{task_id}: tokenizer.decode failed: {type(exc).__name__}: {exc}") from exc


def score_official(workload: Workload, rows: Iterable[Mapping[str, Any]],
                   scorer_path: str, tokenizer=None) -> dict[str, Any]:
    if workload.manifest is None:
        raise ScoringError(
            "official scoring requires gsm8k-workload/v1 manifest metadata, not a bare samples file")
    first = first_pass_rows(workload, rows)
    if any(row.get("output_source") == "regenerated" for row in first):
        raise ScoringError("regenerated outputs are prohibited")
    completions = []
    for sample, row in zip(workload.samples, first, strict=True):
        if tokenizer is None and not isinstance(row.get("text"), str):
            raise ScoringError(f"{sample.task_id}: offline decode requires --checkpoint")
        completions.append({
            "task_id": sample.task_id,
            "completion": _completion(row, tokenizer, sample.task_id),
        })
    from release.gsm8k_workload import score_offline
    official = score_offline(workload.manifest, completions, scorer_path)
    by_id = {row["task_id"]: row for row in official["results"]}
    per_task = []
    for sample, row in zip(workload.samples, first, strict=True):
        truncated = row.get("stop") in ("cap", "length", "max_new_tokens")
        per_task.append({
            "task_id": sample.task_id, "ordinal": row.get("ordinal"),
            "rid": row.get("rid"), "correct": bool(by_id[sample.task_id]["correct"]),
            "stop": row.get("stop"), "truncated": bool(truncated),
            "output_source": row.get("output_source"),
            "output_ids_present": isinstance(row.get("output_ids"), list),
        })
    return {
        "schema": "llada-gsm-official-score-v1",
        "metric": official["metric"], "scorer": official["scorer"],
        "samples_sha256": official["samples_sha256"], "unique_count": workload.unique_count,
        "scored": official["count"], "correct": official["correct"],
        "accuracy": official["accuracy"],
        "truncation_count": sum(row["truncated"] for row in per_task),
        "truncation_rate": sum(row["truncated"] for row in per_task) / workload.unique_count,
        "quality_publishable": True, "per_task": per_task,
    }


def refresh_quality_status(summary: dict[str, Any], quality: Mapping[str, Any]) -> dict[str, Any]:
    summary["quality_status"] = "complete" if quality["quality_publishable"] else "unaccepted"
    summary["quality"] = {
        "metric": quality["metric"], "scored": quality["scored"],
        "correct": quality["correct"], "accuracy": quality["accuracy"],
        "truncation_count": quality["truncation_count"],
        "truncation_rate": quality["truncation_rate"],
        "quality_publishable": quality["quality_publishable"],
        "scorer": quality["scorer"],
    }
    return summary
