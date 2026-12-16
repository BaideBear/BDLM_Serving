"""Real native SGLang LLaDA JointThreshold speed runner.

GPU is never started by import.  When launched under
``release.phase_gate measure``, this runner performs one warmup phase and one
timed finite FIFO.  It adds no per-request/per-step CPU readback, scorer call,
tokenizer decode, or file write inside the timed window.  After the stop clock
is recorded it serializes the engine's already-decoded output text.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from .capacity import load_kv_sizing, required_max_total_tokens
from .runner_common import (
    native_counter_audit, native_metrics, plan_manifest, write_json, write_jsonl)
from .workload import build_queue, load_llada_tokenizer, load_workload

ARCHITECTURE = "LLaDA2MoeModelLM"
ALGORITHM = "JointThreshold"
BLOCK_SIZE = 32
THRESHOLD = 0.5
SAMPLING = {"temperature": 0, "top_p": 1, "top_k": 1, "max_new_tokens": 512,
            "ignore_eos": False}


def generate_phase(engine, plan, rows, *, phase: str, seed: int, special_ids) -> dict[str, Any]:
    if not rows:
        raise ValueError(f"{phase} phase is empty")
    inputs = [list(row.input_ids) for row in rows]
    rids = [row.rid for row in rows]
    import os
    if phase == "measurement" and os.environ.get("LLADA_GSM_COUNTER_REPLAY") == "1":
        (Path(os.environ["LLADA_GSM_NATIVE_RUN_DIR"]) / "measurement.enabled").touch(exist_ok=False)
    started_ns = perf_counter_ns()
    raw_outputs = engine.generate(input_ids=inputs, rid=rids, sampling_params=dict(SAMPLING))
    stopped_ns = perf_counter_ns()
    if len(raw_outputs) != len(rows):
        raise RuntimeError(f"native {phase} returned {len(raw_outputs)} rows, expected {len(rows)}")
    by_rid = {row.rid: row for row in rows}
    seen: set[str] = set()
    outputs = []
    completion_tokens = 0
    delivered = 0
    finish_reasons: dict[str, int] = {}
    for item in raw_outputs:
        rid = item["meta_info"]["id"]
        if rid not in by_rid or rid in seen:
            raise RuntimeError(f"native {phase} returned unknown or repeated rid {rid!r}")
        seen.add(rid)
        info = item["meta_info"]
        reason = str(info.get("finish_reason", {}).get("type", "unknown"))
        finish_reasons[reason] = finish_reasons.get(reason, 0) + 1
        tokens = info.get("completion_tokens")
        if tokens is not None:
            tokens = int(tokens)
            if not 0 <= tokens <= by_rid[rid].max_new_tokens:
                raise RuntimeError(f"native {rid} completion_tokens={tokens} outside cap")
            completion_tokens += tokens
        text = item.get("text")
        ids = item.get("output_ids")
        if not isinstance(ids, list) or not all(type(t) is int for t in ids):
            raise RuntimeError(f"missing engine output token IDs for {rid}")
        delivered += sum(t not in special_ids for t in ids)
        outputs.append({
            "rid": rid, "phase": phase, "output_ids": ids,
            "ordinal": by_rid[rid].ordinal, "queue_index": by_rid[rid].queue_index,
            "first_pass": bool(by_rid[rid].first_pass), "task_id": by_rid[rid].task_id,
            "seed": by_rid[rid].seed,
            "text_present": isinstance(text, str),
            "text": text if isinstance(text, str) else None,
            "completion_tokens": tokens,
            "finish_reason": reason,
            "source": "sglang_engine_existing_output",
        })
    if seen != set(by_rid):
        missing = sorted(set(by_rid) - seen)[:5]
        raise RuntimeError(f"native {phase} omitted rids {missing}")
    return {
        "phase": phase, "request_count": len(rows), "started_ns": started_ns,
        "stopped_ns": stopped_ns, "wall_seconds": (stopped_ns - started_ns) / 1e9,
        "completion_tokens": completion_tokens, "delivered_non_special": delivered, "finish_reasons": finish_reasons,
        "outputs": outputs,
    }


def native_decode_timing(ledger: Path, delivered: int) -> dict[str, Any]:
    """Decode CUDA time of the measured interval from the rank-0 scheduler ledger."""
    phases = importlib.import_module("release.llada_gsm.native_observer").summarize(ledger)
    measured = phases.get("measurement", {})
    seconds = measured.get("decode_cuda_ms", 0.0) / 1000.0
    return {
        "source": "rank-0 scheduler CUDA events around every forward issued by the dLLM algorithm",
        "warmup": phases.get("warmup", {}),
        "measurement": dict(measured, decode_cuda_seconds=seconds),
        "decode_cuda_tokens_per_second": delivered / seconds if seconds else None,
    }


def run_native(*, workload_path: str | Path, checkpoint: str | Path, output: str | Path,
               batch: int, gpu: int, gpu_uuid: str,
               mem_fraction_static: float = 0.85,
               max_total_tokens: int | None = None,
               tensor_parallel_size: int = 1) -> dict[str, Any]:
    """Run the unmodified SGLang engine; two ranks use the NVLink pair 0 and 4.

    With tensor parallelism SGLang replicates the scheduler on each rank and only rank 0
    keeps the decode CUDA events, so a two-rank engine is not counted twice.
    """
    if tensor_parallel_size not in (1, 2):
        raise ValueError("tensor_parallel_size must be 1 or 2")
    if gpu not in (0, 4):
        raise ValueError("native LLaDA requires registered physical GPU 0 or 4")
    if not gpu_uuid:
        raise ValueError("--gpu-uuid is required")
    workload = load_workload(workload_path, require_manifest=True)
    tokenizer = load_llada_tokenizer(checkpoint)
    plan = build_queue(workload, tokenizer, batch=batch)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "queue-manifest.jsonl", plan.manifests())
    write_json(output / "plan.json", plan_manifest(plan, arm="native"))

    import torch
    if torch.cuda.device_count() != tensor_parallel_size:
        raise RuntimeError(
            f"native execution requires exactly {tensor_parallel_size} visible CUDA_VISIBLE_DEVICES device(s)")
    checkpoint = Path(checkpoint).resolve()
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    if config.get("architectures") != [ARCHITECTURE]:
        raise RuntimeError(f"checkpoint architectures {config.get('architectures')!r} are not LLaDA")
    sizing = load_kv_sizing(checkpoint)
    estimate = required_max_total_tokens(plan.max_prompt_tokens, plan.cap, plan.batch)
    if max_total_tokens is None:
        max_total_tokens = estimate
    elif max_total_tokens < estimate:
        raise ValueError(
            f"max_total_tokens {max_total_tokens} cannot hold {plan.batch} full prompts plus cap")
    algorithm_config = output / "joint-threshold.json"
    algorithm_config.write_text(json.dumps(
        {"block_size": BLOCK_SIZE, "threshold": THRESHOLD, "edit_threshold": 0.0,
         "max_post_edit_steps": 16}, sort_keys=True) + "\n")
    import sglang
    import importlib
    handoff = importlib.import_module("experiments.sdar-serving.gpu_handoff")
    verify_device = handoff.verify_device

    kwargs: dict[str, Any] = {
        "model_path": str(checkpoint), "trust_remote_code": True,
        "dtype": "bfloat16", "tp_size": tensor_parallel_size,
        "max_running_requests": plan.batch,
        "max_total_tokens": max_total_tokens,
        "disable_radix_cache": True, "random_seed": 20261206,
        "attention_backend": "flashinfer",
        "disable_cuda_graph": plan.batch < 16,
        "dllm_algorithm": ALGORITHM,
        "dllm_algorithm_config": str(algorithm_config),
    }
    if mem_fraction_static is not None:
        kwargs["mem_fraction_static"] = mem_fraction_static
    receipt = {
        "schema": "llada-gsm-native-receipt-v1", "arm": "native", "status": "starting",
        "checkpoint": str(checkpoint), "checkpoint_architecture": ARCHITECTURE,
        "gpu": gpu, "tensor_parallel_size": tensor_parallel_size,
        "batch": plan.batch, "sglang_version": sglang.__version__,
        "algorithm": ALGORITHM, "algorithm_config": {"block_size": BLOCK_SIZE,
                                                      "threshold": THRESHOLD},
        "kv_sizing": sizing.to_dict(), "required_max_total_tokens": estimate,
        "requested_max_total_tokens": max_total_tokens, "queue": plan_manifest(plan, arm="native"),
        "requested_gpu_uuid": gpu_uuid,
        "official_manifest": True,
    }
    write_json(output / "receipt.json", receipt)
    try:
        if tensor_parallel_size > 1:
            # The two-card lease names both GPUs; rank 0 is the first one.
            verify_devices = importlib.import_module("experiments.sdar-serving.tp2_handoff").verify_devices
            receipt["gpu_uuids"] = list(verify_devices())
        else:
            # This is the registered holder FD/UUID check, not a numeric-selector guess.
            receipt["holder_uuid"] = verify_device(gpu)
            visible_uuid = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            requested_uuid = gpu_uuid.lower().removeprefix("gpu-")
            if visible_uuid != requested_uuid:
                raise RuntimeError(f"CUDA device UUID {visible_uuid} is not requested {requested_uuid}")
            receipt["gpu_uuid"] = visible_uuid
        # Rank 0 of the scheduler records the decode CUDA events in a ledger outside the engine.
        stage_ledger = output / "native-decode-ledger.jsonl"
        os.environ["LLADA_NATIVE_STAGE_LEDGER"] = str(stage_ledger)
        engine_class = importlib.import_module("release.llada_gsm.native_observer").observed_engine_class()
        engine = engine_class(**kwargs)
        receipt["gpu_started"] = True
        write_json(output / "receipt.json", receipt)
        specials = set(tokenizer.all_special_ids) | {156895}
        warmup = generate_phase(engine, plan, plan.warmup, phase="warmup", seed=20261206,
                                special_ids=specials)
        measurement = generate_phase(engine, plan, plan.measurement, phase="measurement",
                                     seed=20261206, special_ids=specials)
        summary = {
            "schema": "llada-gsm-native-speed-v1", "arm": "native", "status": "complete",
            "batch": plan.batch, "unique_count": plan.unique_count,
            "measurement_count": plan.count, "warmup_count": plan.warmup_count,
            "queue_sha256": plan.queue_sha256, "workload_sha256": plan.workload_sha256,
            "manifest_samples_sha256": workload.manifest["samples_sha256"],
            "warmup": {key: warmup[key] for key in ("request_count", "wall_seconds",
                                                    "completion_tokens", "finish_reasons")},
            "measurement": {key: measurement[key] for key in (
                "request_count", "started_ns", "stopped_ns", "wall_seconds",
                "completion_tokens", "delivered_non_special", "finish_reasons")},
            "speed": native_metrics(measurement),
            "native_counters": native_counter_audit(),
            "decode_timing": native_decode_timing(stage_ledger, measurement["delivered_non_special"]),
            "quality_status": "pending_score_phase",
            "timing_hot_path": {
                "score_operations": 0, "tokenizer_decode_operations": 0,
                "added_per_step_cpu_readbacks": 0, "added_file_writes": 0,
                "stop_clock_before_export_ns": measurement["stopped_ns"],
            },
        }
        write_json(output / "summary.json", summary)
        # This write and any engine cleanup are intentionally after stop_ns.
        write_jsonl(output / "outputs.jsonl", measurement["outputs"])
        receipt.update(status="complete")
        return receipt
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "receipt.json", receipt)
