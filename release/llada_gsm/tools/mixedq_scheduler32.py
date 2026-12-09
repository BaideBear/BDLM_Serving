"""Bridge ``samples`` into the frozen edge-r2 entry without editing it.

The launcher puts this directory first on ``PYTHONPATH`` but keeps
``MIXEDQ_ENTRY=tools.mixedq_scheduler32``.  This module executes the exact
historical file selected by ``LLADA_GSM_MIXEDQ_ROOT``, validates its SHA-256,
replaces only its workload loader, and installs an export hook for output IDs
that the historical fixed FIFO already stores in its request report.

Timing, warmup, admission, planning and accounting remain the historical code.
The hook holds references while requests finish and serializes JSON only after
``run_window`` has stopped the measurement clock.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

from release.llada_gsm.runner_common import write_jsonl

EXPECTED_SHA256 = "ab00cf96fdc9f20c6668b5cf9b095a151c53b2d19fe960cf8d3da9c2b5078695"
SHADOW_MODULE = "release.llada_gsm.tools.mixedq_scheduler32"
CAPTURE_ROWS: list[dict[str, Any]] = []
PLAN_BY_RID: dict[str, Any] = {}
EXPORT_RECEIPT: dict[str, Any] = {
    "enabled": False, "written": False, "source": "same_inference_request_report",
    "decode_during_speed": False, "written_after_stop_clock": True,
}


def _load_original(path: Path, *, fifo_capacity=False):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            f"edge-r2 scheduler hash mismatch: {path} has {digest}, expected {EXPECTED_SHA256}")
    unique = "_llada_gsm_edge_r2_scheduler32" + ("_fifo_capacity" if fifo_capacity else "")
    if unique in sys.modules:
        return sys.modules[unique]
    spec = importlib.util.spec_from_file_location(unique, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load historical scheduler {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique] = module
    if fifo_capacity:
        source = path.read_text()
        edits = {
            'n*(max(len(p) for _, p in prompts)+CAP) > capacity["kv_slots"]':
            '_llada_fifo_capacity(prompts, n, CAP, B, request_count) > capacity["kv_slots"]',
            'max_tokens=args.count*(max(len(p) for _, p in prompts)+CAP)+B':
            'max_tokens=max(_llada_fifo_capacity(prompts, args.count, CAP, B, count) '
            'for count in (max(256, 2*args.count), args.fixed_request_count))',
        }
        for old, new in edits.items():
            if source.count(old) != 1:
                raise RuntimeError("pinned scheduler changed its KV sizing contract")
            source = source.replace(old, new)
        module._llada_fifo_capacity = fifo_slots
        module._llada_fifo_capacity_source_sha256 = hashlib.sha256(source.encode()).hexdigest()
        exec(compile(source, str(path), "exec"), module.__dict__)
    else:
        spec.loader.exec_module(module)
    return module


def fifo_slots(prompts, batch, cap, block, count):
    """Size for the largest concurrently resident subset of the finite queue."""
    from itertools import cycle, islice
    from release.benchmark_queue import resident_kv_bound

    if type(count) is not int or count < batch:
        raise ValueError("FIFO capacity override requires a finite full-batch queue")
    lengths = (len(ids) for _, ids in islice(cycle(prompts), count))
    return resident_kv_bound(lengths, batch, cap, alignment=block) + block


def install_output_export(original, plan, output_dir: Path):
    """Patch the classes/entry used by ``main`` without changing its timing path."""
    global PLAN_BY_RID
    runtime = importlib.import_module("bdlm_serving.runtime.mixedq_request_srt")
    base_driver = runtime._Driver
    PLAN_BY_RID = {f"fifo-{row.ordinal:04d}-task-{row.queue_index:03d}": row
                   for row in plan.measurement}
    capturing = False
    CAPTURE_ROWS.clear()
    EXPORT_RECEIPT.update(enabled=True, written=False, expected_rows=plan.count,
                          output_path=str(output_dir / "outputs.jsonl"))

    class CaptureReport(dict):
        """Record the report row immediately before the historical pop."""

        def pop(self, key, *args):
            value = self.get(key)
            if (capturing and key in PLAN_BY_RID and isinstance(value, dict)
                    and value.get("output_ids") is not None):
                item = PLAN_BY_RID[key]
                CAPTURE_ROWS.append({
                    "rid": item.rid, "engine_rid": key, "phase": item.phase, "ordinal": item.ordinal,
                    "queue_index": item.queue_index, "task_id": item.task_id,
                    "seed": item.seed, "first_pass": item.first_pass,
                    "max_new_tokens": item.max_new_tokens,
                    "output_ids": value.get("output_ids"),
                    "stop": value.get("stop"),
                    "output_source": "same_inference_request_report",
                })
            return super().pop(key, *args)

    class CaptureDriver(base_driver):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.report["requests"] = CaptureReport(self.report["requests"])

    runtime._Driver = CaptureDriver
    historical_run_window = original.run_window
    next_window = 0

    def run_window_with_export(*args, request_count=None, **kwargs):
        nonlocal capturing, next_window
        # The pinned fixed-FIFO scheduler calls warmup then measurement per arm.
        formal = next_window == 1
        expected_count = plan.count if formal else plan.warmup_count
        if request_count != expected_count:
            raise RuntimeError(f"unexpected {'measurement' if formal else 'warmup'} "
                               f"window count {request_count}, expected {expected_count}")
        CAPTURE_ROWS.clear()
        capturing = formal
        try:
            result = historical_run_window(*args, request_count=request_count, **kwargs)
        finally:
            capturing = False
        next_window = 1 - next_window
        if not formal:
            return result
        if len(CAPTURE_ROWS) != plan.count:
            raise RuntimeError(
                f"same-inference output export captured {len(CAPTURE_ROWS)} rows; "
                f"expected exactly {plan.count}")
        rows = sorted(CAPTURE_ROWS, key=lambda row: row["ordinal"])
        expected = {row.rid for row in plan.measurement}
        if {row["rid"] for row in rows} != expected:
            raise RuntimeError("exported output roster differs from the formal measurement queue")
        # The historical scheduler creates output_dir after run_window returns.
        write_jsonl(output_dir.with_suffix(".outputs.pending.jsonl"), rows)
        EXPORT_RECEIPT.update(written=True, rows=len(rows),
                              first_pass_rows=sum(bool(row["first_pass"]) for row in rows))
        return result

    original.run_window = run_window_with_export


def main() -> None:
    if os.environ.get("LLADA_GSM_MIXEDQ_SHADOW") != "1":
        raise RuntimeError("use the sealed GSM8K launcher")
    root = Path(os.environ["LLADA_GSM_MIXEDQ_ROOT"]).resolve()
    workload_path = Path(os.environ["LLADA_GSM_WORKLOAD"]).resolve()
    use_fifo_capacity = os.environ.get("LLADA_GSM_FIFO_KV_POOL") == "1"
    original = _load_original(root / "tools" / "mixedq_scheduler32.py", fifo_capacity=use_fifo_capacity)
    from release.llada_gsm.workload import (
        BATCHES, CAP, EOS_ID, MASK_ID, WorkloadError, build_queue,
        load_llada_tokenizer, load_workload, measurement_count)

    tasks = load_workload(workload_path, require_manifest=True)
    tokenizer = load_llada_tokenizer(os.environ["CHECKPOINT"])
    cache: dict[str, tuple[int, ...]] = {}
    encoded = []
    for sample in tasks.samples:
        ids = cache.get(sample.prompt)
        if ids is None:
            value = tokenizer.apply_chat_template(
                [{"role": "user", "content": sample.prompt}], tokenize=True,
                add_generation_prompt=True)
            if hasattr(value, "tolist"):
                value = value.tolist()
            ids = tuple(int(item) for item in value)
            if not ids or MASK_ID in ids:
                raise WorkloadError(f"invalid or masked prompt for {sample.task_id}")
            cache[sample.prompt] = ids
        encoded.append((sample.index, ids))
    special = frozenset(tokenizer.all_special_ids) | {EOS_ID, MASK_ID}

    def gsm_workload(corpus, checkpoint, seed, cohort="extension90"):
        del corpus, checkpoint, seed, cohort
        return list(encoded), special

    arguments = sys.argv[1:]
    batch = int(arguments[arguments.index("--count") + 1])
    out = Path(arguments[arguments.index("--out") + 1])
    if batch not in BATCHES:
        raise WorkloadError(f"formal GSM8K rejects batch {batch}")
    expected_count = measurement_count(tasks.unique_count, batch)
    if "--fixed-request-count" not in arguments:
        raise WorkloadError("edge-r2 GSM8K requires --fixed-request-count")
    if int(arguments[arguments.index("--fixed-request-count") + 1]) != expected_count:
        raise WorkloadError("the launcher's fixed request count is not the registered GSM8K count")
    plan = build_queue(tasks, tokenizer, batch=batch, cap=CAP)
    capacity = None
    if use_fifo_capacity:
        bounds = {phase: fifo_slots(encoded, batch, CAP, original.B, count)
                  for phase, count in (("warmup", plan.warmup_count), ("measurement", plan.count))}
        capacity = {
            "method": "largest-live-subset-full-cap-v1", "phase_bounds": bounds,
            "required_tokens": max(bounds.values()),
            "source_sha256": original._llada_fifo_capacity_source_sha256,
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "gsm-plan.json").write_text(
        json.dumps({"schema": "llada-gsm-queue-plan-v1",
                    "arm": "mixedq_edge_r2_include_zero", "batch": plan.batch,
                    "unique_count": plan.unique_count, "measurement_count": plan.count,
                    "warmup_count": plan.warmup_count, "cap": plan.cap,
                    "first_pass_count": len(plan.first_pass()),
                    "min_prompt_tokens": plan.min_prompt_tokens,
                    "max_prompt_tokens": plan.max_prompt_tokens,
                    "workload_sha256": plan.workload_sha256,
                    "manifest_samples_sha256": tasks.manifest.get("samples_sha256")
                    if tasks.manifest else None,
                    "queue_sha256": plan.queue_sha256,
                    "kv_capacity_override": capacity,
                    "output_export": "same_inference_request_report"}, sort_keys=True) + "\n")

    historical_dump = original.dump

    def sealed_dump(path, value):
        if Path(path).name == "summary.json" and value.get("status") == "complete":
            if Path(path).parent == out:
                out.with_suffix(".outputs.pending.jsonl").rename(out / "outputs.jsonl")
            value["_llada_gsm_audit"] = {
                "arm": "mixedq_edge_r2_include_zero", "headroom_percent": 10,
                "kv_layout": "sealed-private-slot-prefix-v1",
                "workload": str(workload_path), "workload_sha256": plan.workload_sha256,
                "manifest_samples_sha256": tasks.manifest.get("samples_sha256")
                if tasks.manifest else None,
                "queue_sha256": plan.queue_sha256, "batch": batch,
                "unique_count": tasks.unique_count, "measurement_count": expected_count,
                "kv_capacity_override": capacity,
                "output_export": dict(EXPORT_RECEIPT),
                "timing_hot_path_score_operations": 0,
            }
        return historical_dump(path, value)

    install_output_export(original, plan, out)
    original.dump = sealed_dump
    original.workload = gsm_workload
    sys.argv[0] = str(root / "tools" / "mixedq_scheduler32.py")
    original.main()


if __name__ == "__main__":
    main()
