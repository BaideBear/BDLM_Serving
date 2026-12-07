"""Model-independent comparison caliper for formal GSM8K artifacts.

The caliper deliberately contains no model speed or quality number.  It records
the facts another model's adapter can independently recompute from the same
workload: prompt hashes, seed bridge, queue length, first-pass coverage, cap and
the native chat-template hash.  Cross-model claims must require these hashes to
match; they must not reuse TPF/Q across models with different tokenizers.
"""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Any, Mapping

from .workload import QueuePlan, Workload, _canonical_sha256


def _template_sha256(tokenizer) -> str | None:
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str):
        return None
    return sha256(template.encode("utf-8")).hexdigest()


def build_caliber(
    workload: Workload,
    plan: QueuePlan,
    *,
    tokenizer,
    tokenizer_name: str | None = None,
) -> dict[str, Any]:
    return {
        "schema": "sdar-gsm-caliber-v1",
        "dataset": workload.metadata.get("task", "gsm8k/main") if workload.metadata.get("schema") == "other-scoring-workload/v1" else "gsm8k/main",
        "split": workload.metadata.get("split", "test"),
        "k_shot": workload.metadata.get("num_fewshot", 5),
        "cap": plan.cap,
        "unique_count": workload.unique_count,
        "queue_count": plan.count,
        "queue_index_rule": "ordinal % unique_count",
        "first_pass_ordinals": [0, workload.unique_count - 1],
        "first_pass_scored": True,
        "padding_scored": False,
        "workload_sha256": workload.payload_sha256,
        "samples_sha256": workload.payload_sha256,
        "source_samples_sha256": workload.metadata.get("samples_sha256"),
        "source_task_ids_sha256": workload.metadata.get("task_ids_sha256"),
        "workload_schema": workload.metadata.get("schema"),
        "fewshot": workload.metadata.get("fewshot"),
        "generation": workload.metadata.get("generation"),
        "rendering": workload.metadata.get("rendering"),
        "prompt_sha256_list": workload.prompt_sha256_list(),
        "seed_list": workload.seed_list(),
        "seed_bridge": "workload.samples[i].seed is passed unchanged to every "
                       "request occurrence of that task",
        "queue_sha256": plan.queue_sha256,
        "max_templated_prompt_tokens": plan.max_templated_prompt_tokens,
        "min_templated_prompt_tokens": plan.min_templated_prompt_tokens,
        "max_raw_prompt_tokens": plan.max_raw_prompt_tokens,
        "max_prefix_tokens": plan.max_prefix_tokens,
        "template_sha256": _template_sha256(tokenizer),
        "tokenizer": tokenizer_name,
        "quality_only_first_complete_pass": True,
        "counts_as_speed": "all requests in the formal queue",
        "unobservable_counters": "reported missing, never replaced by zero",
        "tpf_scope": "model-local M2T per decoder forward; do not compare TPF "
                     "across models with different tokenizers or samplers",
    }


def verify_caliber(expected: Mapping[str, Any], workload: Workload) -> dict[str, Any]:
    checks = {}
    checks["schema"] = expected.get("schema") == "sdar-gsm-caliber-v1"
    checks["unique_count"] = expected.get("unique_count") == workload.unique_count
    checks["workload_sha256"] = expected.get("workload_sha256") == workload.payload_sha256
    checks["prompt_sha256_list"] = expected.get("prompt_sha256_list") == workload.prompt_sha256_list()
    checks["seed_list"] = expected.get("seed_list") == workload.seed_list()
    if "source_samples_sha256" in expected:
        checks["source_samples_sha256"] = (
            expected.get("source_samples_sha256") == workload.metadata.get("samples_sha256")
        )
    return {
        "schema": "sdar-gsm-caliber-check-v1",
        "ok": all(checks.values()),
        "checks": checks,
        "expected_workload_sha256": expected.get("workload_sha256"),
        "actual_workload_sha256": workload.payload_sha256,
    }


def write_caliber(caliber: Mapping[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(caliber, handle, indent=2, sort_keys=True)
        handle.write("\n")
