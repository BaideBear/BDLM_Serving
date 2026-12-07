"""Offline GSM8K scoring through the official shared entrypoint only.

There is deliberately no local answer extractor or fallback metric.  The only
formal scorer is ``release.gsm8k_workload.score_offline``,
which invokes the pinned upstream ``grade-school-math/dataset.py:is_correct``
after inference has stopped.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .workload import Workload


class ScoringError(ValueError):
    """The outputs do not satisfy the official per-question scoring contract."""


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ScoringError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ScoringError(f"{path}:{line_number}: output must be an object")
            rows.append(row)
    return rows


def _require_int(row: Mapping[str, Any], key: str) -> int:
    value = row.get(key)
    if type(value) is not int:
        raise ScoringError(f"output {row.get('rid')!r} lacks integer {key}")
    return value


def first_pass_rows(
    workload: Workload, outputs: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Mapping[str, Any]], list[str], list[str]]:
    """Select exactly one first-pass output per task from the formal queue."""
    unique = workload.unique_count
    task_ids = workload.task_ids
    first_pass: dict[str, Mapping[str, Any]] = {}
    for row in outputs:
        if row.get("phase") != "measurement":
            continue
        ordinal = _require_int(row, "ordinal")
        if ordinal < 0:
            raise ScoringError("negative measurement ordinal")
        if row.get("queue_index") != ordinal % unique:
            raise ScoringError(
                f"output ordinal {ordinal} has queue_index {row.get('queue_index')!r}, "
                f"expected {ordinal % unique}"
            )
        task_id = row.get("task_id")
        if task_id != task_ids[ordinal % unique]:
            raise ScoringError(f"task_id does not match queue at ordinal {ordinal}")
        if row.get("first_pass") is not (ordinal < unique):
            raise ScoringError(f"incorrect first_pass at ordinal {ordinal}")
        if ordinal >= unique:
            continue
        if task_id in first_pass:
            raise ScoringError(f"duplicate first-pass output for task {task_id!r}")
        first_pass[task_id] = row
    expected = set(workload.task_ids)
    missing = sorted(expected - set(first_pass))
    extra = sorted(set(first_pass) - expected)
    return first_pass, missing, extra


def score_official(
    workload: Workload,
    outputs: Iterable[Mapping[str, Any]],
    scorer_path: str | Path,
    tokenizer,
) -> dict[str, Any]:
    """Score with ``release.gsm8k_workload.score_offline`` only."""
    if workload.manifest is None:
        raise ScoringError(
            "official scoring requires a gsm8k-workload/v1 manifest, not a bare samples file"
        )
    unique = workload.unique_count
    first_pass, missing, extra = first_pass_rows(workload, outputs)
    if missing or extra:
        return {
            "schema": "sdar-gsm-score-v1",
            "status": "incomplete",
            "unique_count": unique,
            "scored": len(first_pass),
            "missing_task_ids": missing,
            "extra_task_ids": extra,
            "quality_publishable": False,
            "metric": "openai/grade-school-math:dataset.py:is_correct",
        }
    completions: dict[str, str] = {}
    for sample in workload.samples:
        ids = first_pass[sample.task_id].get("output_ids")
        if (not isinstance(ids, list)
                or any(type(value) is not int or value < 0 for value in ids)):
            return {
                "schema": "sdar-gsm-score-v1",
                "status": "unaccepted",
                "unique_count": unique,
                "scored": len(first_pass),
                "reason": f"output for {sample.task_id!r} has missing or invalid token IDs",
                "quality_publishable": False,
                "metric": "openai/grade-school-math:dataset.py:is_correct",
            }
        row = first_pass[sample.task_id]
        if not ids and (row.get("stop") != "eos" or row.get("output_source") not in
                        ("native-explicit-response", "mixedq-controller")):
            return {
                "schema": "sdar-gsm-score-v1", "status": "unaccepted",
                "unique_count": unique, "scored": 0,
                "reason": f"empty output for {sample.task_id!r} has no verified EOS/source",
                "quality_publishable": False,
                "metric": "openai/grade-school-math:dataset.py:is_correct",
            }
        try:
            completions[sample.task_id] = "" if not ids else tokenizer.decode(
                list(ids), skip_special_tokens=True,
            )
        except Exception as exc:
            return {
                "schema": "sdar-gsm-score-v1",
                "status": "unaccepted",
                "unique_count": unique,
                "scored": len(first_pass),
                "reason": f"decode failed for {sample.task_id!r}: {type(exc).__name__}: {exc}",
                "quality_publishable": False,
                "metric": "openai/grade-school-math:dataset.py:is_correct",
            }
    gsm8k = __import__("release.gsm8k_workload", fromlist=["score_offline"])
    official = gsm8k.score_offline(
        dict(workload.manifest),
        [
            {"task_id": sample.task_id,
             "completion": completions[sample.task_id]}
            for sample in workload.samples
        ],
        scorer_path,
    )
    by_id = {row["task_id"]: row for row in official["results"]}
    per_task = []
    truncated = 0
    for sample in workload.samples:
        row = first_pass[sample.task_id]
        is_truncated = row.get("stop") == "cap"
        truncated += int(is_truncated)
        per_task.append({
            "task_id": sample.task_id,
            "ordinal": row.get("ordinal"),
            "correct": bool(by_id[sample.task_id]["correct"]),
            "stop": row.get("stop"),
            "truncated": is_truncated,
            "decoder_forwards": row.get("decoder_forwards"),
            "decoder_q": row.get("decoder_q"),
            "decoder_m2t": row.get("decoder_m2t"),
            "decoder_t2t": row.get("decoder_t2t"),
        })
    return {
        "schema": "sdar-gsm-score-v1",
        "status": "complete",
        "metric": official["metric"],
        "scorer": official["scorer"],
        "source_samples_sha256": official["samples_sha256"],
        "unique_count": unique,
        "scored": official["count"],
        "correct": official["correct"],
        "accuracy": official["accuracy"],
        "truncation_count": truncated,
        "truncation_rate": truncated / unique,
        "quality_publishable": True,
        "per_task": per_task,
    }


def write_score(score: Mapping[str, Any], path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(score, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
