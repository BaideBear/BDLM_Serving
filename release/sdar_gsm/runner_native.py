"""Native SGLang SDAR arm for the formal GSM8K queue.

This reuses the registered native engine, scheduler observers, physical-ledger
reader and finite-FIFO driver.  Only the workload changes; the historical
90-task 256/2048 replay remains untouched.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from .runner_common import combine_phases, output_rows, write_json, write_jsonl
from .workload import QueuePlan


def explicit_output_ids(result):
    meta = result.get("meta_info") or {}
    ids = result.get("output_ids")
    if ids is None:
        ids = meta.get("output_ids")
    if ids is None:
        raise ValueError("native response omitted output_ids in both result and meta_info")
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if not isinstance(ids, (list, tuple)):
        raise ValueError("native output_ids is not a sequence")
    if not ids:
        reason = meta.get("finish_reason")
        if isinstance(reason, Mapping):
            reason = reason.get("type") or reason.get("name")
        if reason not in ("eos", "stop") or result.get("text"):
            raise ValueError("empty native output_ids without a confirmed empty stop")
    return tuple(ids)


def _native_modules():
    native = importlib.import_module("experiments.sdar-serving.native_sdar_sglang")
    contract = importlib.import_module("experiments.sdar-serving.native_contract")
    sdar_fifo = importlib.import_module("experiments.sdar-serving.native_fifo")
    driver = importlib.import_module("experiments.gemma-serving.native_fifo")
    return native, contract, sdar_fifo, driver


def validate_native_contract(*, checkpoint: str | Path, sglang_root: str | Path,
                             tokenizer) -> dict[str, Any]:
    native, contract, sdar_fifo, _ = _native_modules()
    source = contract.build_source_contract(
        sglang_root=Path(sglang_root), checkpoint_root=Path(checkpoint),
    )
    tokenizer_facts = sdar_fifo.validate_sdar_tokenizer(
        tokenizer, mask_id=native.MASK_ID,
    )
    return {
        "source_contract_sha256": source["contract_sha256"],
        "source_contract": source,
        "tokenizer_contract": tokenizer_facts,
    }


def run_native(
    *,
    plan: QueuePlan,
    checkpoint: str | Path,
    sglang_root: str | Path,
    output: str | Path,
    tokenizer,
    max_total_tokens: int,
    gpu: int,
    mem_fraction_static: float | None = None,
    tensor_parallel_size: int = 1,
) -> dict[str, Any]:
    """Run the unmodified SGLang engine; two ranks use the NVLink pair 0 and 4.

    With tensor parallelism SGLang replicates the scheduler on each rank. Only rank 0
    keeps the physical ledger and the CUDA events; the ledger is not doubled.
    """
    if tensor_parallel_size not in (1, 2):
        raise ValueError("tensor_parallel_size must be 1 or 2")
    native, contract, _, _ = _native_modules()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    engine_dir = output / "native-engine"
    prepared = native.prepare_run(
        checkpoint=checkpoint, output=engine_dir, max_active=plan.batch,
    )
    overrides: dict[str, Any] = {"max_total_tokens": int(max_total_tokens)}
    if tensor_parallel_size > 1:
        overrides["tp_size"] = tensor_parallel_size
    if mem_fraction_static is not None:
        overrides["mem_fraction_static"] = float(mem_fraction_static)
    server_args = native.build_server_args(
        checkpoint=checkpoint,
        algorithm_config_path=prepared["algorithm_config_path"],
        max_active=plan.batch,
        **overrides,
    )
    gpu_handoff = importlib.import_module("experiments.sdar-serving.gpu_handoff")
    verify_device = gpu_handoff.verify_device

    source = contract.build_source_contract(
        sglang_root=Path(sglang_root), checkpoint_root=Path(checkpoint),
    )
    receipt: dict[str, Any] = {
        "schema": "sdar-gsm-native-receipt-v1",
        "arm": "native",
        "status": "starting",
        "gpu_started": False,
        "gpu": gpu,
        "tensor_parallel_size": tensor_parallel_size,
        "batch": plan.batch,
        "queue_count": plan.count,
        "unique_count": plan.unique_count,
        "cap": plan.cap,
        "source_contract_sha256": source["contract_sha256"],
        "queue_sha256": plan.queue_sha256,
        "max_total_tokens": int(max_total_tokens),
        "prepared": prepared,
        "server": {
            "max_running_requests": server_args.max_running_requests,
            "max_total_tokens": server_args.max_total_tokens,
            "mem_fraction_static": server_args.mem_fraction_static,
            "disable_radix_cache": server_args.disable_radix_cache,
            "disable_overlap_schedule": server_args.disable_overlap_schedule,
            "dllm_algorithm": server_args.dllm_algorithm,
            "tp_size": server_args.tp_size,
        },
    }
    os.environ["SDAR_NATIVE_LEDGER"] = str(Path(prepared["ledger_path"]).resolve())
    if tensor_parallel_size > 1:
        verify_devices = importlib.import_module("experiments.sdar-serving.tp2_handoff").verify_devices
        receipt["gpu_uuids"] = list(verify_devices())
    else:
        receipt["gpu_uuid"] = verify_device(gpu)
    engine = native.observed_engine_class()(server_args=server_args)
    receipt["gpu_started"] = True
    special_ids = set(tokenizer.all_special_ids) | {native.MASK_ID}
    class ExplicitOutputBackend(native.SGLangNativeBackend):
        _output_ids = staticmethod(explicit_output_ids)

    backend = ExplicitOutputBackend(
        engine,
        max_active=2 * plan.batch,
        special_ids=special_ids,
        ledger_path=prepared["ledger_path"],
    )
    try:
        actual_tokens = engine.scheduler_info["max_total_num_tokens"]
        receipt["effective_max_total_tokens"] = actual_tokens
        if actual_tokens != max_total_tokens:
            raise RuntimeError(
                f"Native allocated {actual_tokens} KV rows; expected {max_total_tokens}"
            )
        backend.engine_limit = plan.batch
        receipt["client_limit"] = 2 * plan.batch
        warmup = native.run_fifo(
            plan.warmup_requests(native.NativeRequest), backend, max_active=2 * plan.batch,
        )
        measurement = native.run_fifo(
            plan.measurement_requests(native.NativeRequest), backend, max_active=2 * plan.batch,
        )
        ledger = native.ledger_summary(prepared["ledger_path"])
        for key, source_key in (
            ("physical_forwards", "decoder_forwards"),
            ("physical_q", "decoder_query_rows"),
            ("mask_to_token", "decoder_m2t"),
        ):
            if warmup[source_key] + measurement[source_key] != ledger[key]:
                raise RuntimeError(
                    f"native phase and scheduler {key} disagree: "
                    f"{warmup[source_key] + measurement[source_key]} != {ledger[key]}"
                )
        summary = combine_phases(warmup, measurement)
        outputs = output_rows(plan, measurement, output_source="native-explicit-response")
        write_jsonl(output / "outputs.jsonl", outputs)
        write_jsonl(output / "queue-manifest.jsonl",
                    [item.manifest() for item in (*plan.warmup, *plan.measurement)])
        write_json(output / "physical-ledger-summary.json", ledger)
        receipt.update(status="complete", ledger=ledger, summary=summary,
                       outputs_exported=True)
        return receipt
    except Exception as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            backend.close()
        finally:
            write_json(output / "receipt.json", receipt)
