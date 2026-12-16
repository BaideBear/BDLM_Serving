"""Command line entry for formal SDAR GSM8K serving.

Examples (CPU plan, no GPU)::

    python -m release.sdar_gsm.cli --mode plan --arm native --batch 16 \
        --workload "$GSM_WORKLOAD" --checkpoint "$SDAR_ROOT/models/SDAR-8B-Chat-b32" \
        --output /fresh/plan-bs16

The GPU modes are launched through ``release.sdar_gsm.holder`` so the existing
SDAR GPU lease is inherited; the CLI itself refuses ``--mode run`` without
``--allow-gpu``.
"""
from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

from bdlm_serving.runtime import mixedq_tp

from . import capacity as capacity_mod
from . import scoring
from .caliber import build_caliber, verify_caliber
from .workload import (
    BATCHES,
    CAP,
    EXPECTED_COUNTS,
    GSM8K_UNIQUE,
    QueueSourceUnavailable,
    WorkloadError,
    build_queue,
    load_workload,
    measurement_count,
    queue_source_module,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _tokenizer(checkpoint: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=True,
    )


def _tokenizer_name(tokenizer, checkpoint: Path) -> str:
    name = getattr(tokenizer, "name_or_path", None)
    return str(name or checkpoint)


def _queue_counts(unique: int, current_batch: int) -> dict[int, int]:
    """Build capacity-table counts without leaking one tiny-batch override to others."""
    override = os.environ.get("MIXEDQ_MEASUREMENT_COUNT")
    counts = {}
    for batch in BATCHES:
        if override is None or batch >= 16 or batch == current_batch:
            counts[batch] = measurement_count(unique, batch)
            continue
        del os.environ["MIXEDQ_MEASUREMENT_COUNT"]
        try:
            counts[batch] = measurement_count(unique, batch)
        finally:
            os.environ["MIXEDQ_MEASUREMENT_COUNT"] = override
    return counts


def _capacity(checkpoint: Path, queue_counts: dict[int, int], *,
              max_prompt_tokens: int, cap: int, gpu_memory_gb: float,
              mem_fraction_static: float, activation_reserve_gb: float,
              tensor_parallel_size: int = 1):
    sizing = capacity_mod.load_kv_sizing(checkpoint, tensor_parallel_size)
    return capacity_mod.capacity_table(
        sizing,
        queue_counts=queue_counts,
        max_prompt_tokens=max_prompt_tokens,
        cap=cap,
        gpu_memory_gb=gpu_memory_gb,
        mem_fraction_static=mem_fraction_static,
        activation_reserve_gb=activation_reserve_gb,
    )


def _require_total(capacity_report: dict[str, Any], *, arm: str, batch: int,
                   allow_overflow: bool) -> int:
    row = next(row for row in capacity_report["rows"] if row["batch"] == batch)
    key = "native_total_tokens" if arm == "native" else "mixedq_total_tokens"
    required = int(row[key])
    available = capacity_report["available"].get("available_tokens")
    fits = row["native_fits"] if arm == "native" else row["mixedq_fits"]
    if available is not None and fits is False and not allow_overflow:
        raise capacity_mod.CapacityError(
            f"BS{batch} {arm} needs {required} KV tokens; estimate has {available}. "
            "Reduce batch, raise mem-fraction-static, or pass "
            "--allow-capacity-overflow after an operator review."
        )
    return required


def _select_max_tokens(args, plan, capacity_report) -> tuple[int, dict[str, Any] | None]:
    if (args.arm == "mixedq" and abs(args.mem_fraction_static - 0.80) > 1e-9
            and not args.paired_fifo_kv_pool):
        raise ValueError("a different Mixed-Q memory fraction requires paired FIFO sizing")
    if args.paired_fifo_kv_pool:
        if args.bs256_kv_pool is not None or args.allow_capacity_overflow:
            raise ValueError("paired FIFO sizing cannot bypass the measured GPU capacity")
        bounds = capacity_mod.paired_fifo_pool(plan)
        required = bounds["required_tokens"]
        available = capacity_report["available"].get("available_tokens")
        requested = args.max_total_tokens or required
        if available is None or not required <= requested <= available:
            raise capacity_mod.CapacityError(
                f"BS{plan.batch} common FIFO pool needs at least {required} KV tokens; "
                f"requested {requested}, estimated available {available}"
            )
        capacity_report["paired_fifo_pool"] = dict(bounds, selected_tokens=requested)
        return requested, None
    if args.bs256_kv_pool is None:
        return _require_total(
            capacity_report, arm=args.arm, batch=args.batch,
            allow_overflow=args.allow_capacity_overflow,
        ), None
    if plan.batch != 256:
        raise ValueError("--bs256-kv-pool is only valid with --batch 256")
    available = capacity_report["available"].get("available_tokens")
    lengths = [item.templated_prompt_tokens for item in plan.measurement]
    bounds = capacity_mod.bs256_pool_bounds(lengths, available)
    if not bounds["valid"]:
        raise capacity_mod.CapacityError(
            f"BS256 bounded pool has no feasible range: {bounds}"
        )
    floor, ceiling = bounds["valid_range"]
    if not floor <= args.bs256_kv_pool <= ceiling:
        raise capacity_mod.CapacityError(
            f"--bs256-kv-pool {args.bs256_kv_pool} is outside [{floor}, {ceiling}]; "
            "the floor is the 256-prompt queue-window admission bound plus "
            "64 decode tokens per request"
        )
    return args.bs256_kv_pool, bounds


def _write_plan_files(output: Path, payload: dict[str, Any], queue,
                      *, tokenizer, workload, plan, capacity_report) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output / "queue-manifest.jsonl").write_text(
        "".join(json.dumps(item.manifest(), separators=(",", ":")) + "\n"
                for item in (*queue.warmup, *queue.measurement)),
        encoding="utf-8",
    )
    (output / "caliber.json").write_text(
        json.dumps(build_caliber(workload, queue, tokenizer=tokenizer,
                                 tokenizer_name=_tokenizer_name(tokenizer, Path(payload["checkpoint"]))),
                   indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "capacity.json").write_text(
        json.dumps(capacity_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _plan(args) -> dict[str, Any]:
    workload = load_workload(args.workload)
    if args.expected_workload_sha256 and workload.payload_sha256 != args.expected_workload_sha256:
        raise WorkloadError("workload SHA-256 differs from --expected-workload-sha256")
    tokenizer = _tokenizer(args.checkpoint)
    queue = build_queue(workload, tokenizer, batch=args.batch,
                        warmup_count=args.warmup_count, cap=args.cap)
    counts = _queue_counts(workload.unique_count, args.batch)
    capacity_report = _capacity(
        args.checkpoint, counts,
        max_prompt_tokens=queue.max_templated_prompt_tokens,
        cap=args.cap,
        gpu_memory_gb=args.gpu_memory_gb,
        mem_fraction_static=args.mem_fraction_static,
        activation_reserve_gb=args.activation_reserve_gb,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    source = None
    source_error = None
    if args.sglang_root is not None:
        try:
            contract = importlib.import_module("experiments.sdar-serving.native_contract")
            source = contract.build_source_contract(
                sglang_root=args.sglang_root, checkpoint_root=args.checkpoint,
            )
        except Exception as exc:
            source_error = f"{type(exc).__name__}: {exc}"
    max_tokens, pool_bounds = _select_max_tokens(args, queue, capacity_report)
    payload = {
        "schema": "sdar-gsm-plan-v1",
        "arm": args.arm,
        "gpu_started": False,
        "workload": workload.source,
        "workload_sha256": workload.payload_sha256,
        "checkpoint": str(args.checkpoint),
        "batch": args.batch,
        "cap": args.cap,
        "unique_count": workload.unique_count,
        "queue_count": queue.count,
        "queue_counts": {str(k): v for k, v in counts.items()},
        "queue_index_rule": "ordinal % unique_count",
        "first_pass_ordinals": [0, workload.unique_count - 1],
        "first_pass_padding": queue.count - workload.unique_count,
        "warmup_count": len(queue.warmup),
        "max_templated_prompt_tokens": queue.max_templated_prompt_tokens,
        "min_templated_prompt_tokens": queue.min_templated_prompt_tokens,
        "max_raw_prompt_tokens": queue.max_raw_prompt_tokens,
        "max_prefix_tokens": queue.max_prefix_tokens,
        "max_total_tokens": max_tokens,
        "bs256_kv_pool_bounds": pool_bounds,
        "queue_sha256": queue.queue_sha256,
        "capacity": capacity_report,
        "source_contract": source,
        "source_contract_error": source_error,
        "legacy_protocol": "historical 90-task 256/2048 replay left unchanged",
        "counters": {
            "M2T": "MASK-to-token transitions from the native scheduler/Mixed-Q controller",
            "T2T": "Mixed-Q controller event; native DLLM observer reports unavailable, not zero",
            "Q": "physical decoder query rows",
            "TPF": "M2T per physical decoder forward",
        },
    }
    if args.mode == "plan":
        _write_plan_files(args.output, payload, queue, tokenizer=tokenizer,
                          workload=workload, plan=queue,
                          capacity_report=capacity_report)
    return payload


_TP_COUNTERS = ("completed_requests", "decoder_forwards", "decoder_q", "decoder_m2t",
                "decoder_t2t", "decoder_request_participations", "delivered_non_special",
                "truncations")


def _outputs_digest(path: Path) -> str:
    digest = sha256()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            digest.update(json.dumps(json.loads(line)["output_ids"]).encode())
    return digest.hexdigest()


def _compare_tp_rank(primary_output: Path, primary: dict[str, Any], rank: int,
                     peer_output: Path) -> dict[str, Any]:
    """A peer rank is only accepted when it made the same decisions and delivered the same tokens."""
    peer = json.loads((peer_output / "receipt.json").read_text(encoding="utf-8"))
    mine = primary["summary"]["measurement"]
    theirs = peer["summary"]["measurement"]
    differing = [key for key in _TP_COUNTERS if mine.get(key) != theirs.get(key)]
    same_outputs = (_outputs_digest(primary_output / "outputs.jsonl")
                    == _outputs_digest(peer_output / "outputs.jsonl"))
    return {
        "rank": rank,
        "agree": not differing and same_outputs,
        "counters_differ": differing,
        "same_outputs": same_outputs,
        "timing": {key: theirs.get(key) for key in (
            "wall_seconds", "decode_span_ms", "forward_cuda_ms", "prefill_wall_ms")},
    }


def _run(args) -> dict[str, Any]:
    # The formal launcher wraps this process in
    # ``python -m release.phase_gate measure -- ...``.  Do not acquire a second
    # flock here: a launcher-held shared lock is already the measurement gate.
    if not args.allow_gpu or args.gpu not in (0, 4):
        raise ValueError("--mode run requires --allow-gpu and --gpu 0|4")
    group = mixedq_tp.from_env()
    # The Mixed-Q controller is replicated per rank by this launcher; the native arm gets
    # its ranks from SGLang's own engine and must not carry the controller group.
    if args.arm == "mixedq":
        if (group.size if group is not None else 1) != args.tensor_parallel_size:
            raise ValueError("--tensor-parallel-size must match the MIXEDQ_TP_* launch environment")
    elif group is not None:
        raise ValueError("the native arm must not inherit MIXEDQ_TP_SIZE")
    # Rank 0 publishes the requested directory. Under tensor parallelism every other rank
    # of the Mixed-Q controller is a copy of this process writing beside it.
    output = args.output if group is None else group.output_dir(args.output)
    if group is not None and args.arm == "mixedq":
        group.start_peers(Path(str(args.output) + ".tp-peers"))
    workload = load_workload(args.workload)
    if args.expected_workload_sha256 and workload.payload_sha256 != args.expected_workload_sha256:
        raise WorkloadError("workload SHA-256 differs from --expected-workload-sha256")
    tokenizer = _tokenizer(args.checkpoint)
    queue = build_queue(workload, tokenizer, batch=args.batch,
                        warmup_count=args.warmup_count, cap=args.cap)
    counts = _queue_counts(workload.unique_count, args.batch)
    capacity_report = _capacity(
        args.checkpoint, counts,
        max_prompt_tokens=queue.max_templated_prompt_tokens,
        cap=args.cap,
        gpu_memory_gb=args.gpu_memory_gb,
        mem_fraction_static=args.mem_fraction_static,
        activation_reserve_gb=args.activation_reserve_gb,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    required, bs256_bounds = _select_max_tokens(args, queue, capacity_report)
    max_total_tokens = args.max_total_tokens or required
    if args.max_total_tokens and args.bs256_kv_pool is not None:
        raise ValueError("--max-total-tokens and --bs256-kv-pool are mutually exclusive")
    if max_total_tokens < required and not args.allow_capacity_overflow:
        raise capacity_mod.CapacityError(
            f"--max-total-tokens {max_total_tokens} is below the templated-prompt "
            f"requirement {required}"
        )
    if args.arm == "native":
        if args.sglang_root is None:
            raise ValueError("native arm requires --sglang-root")
        runner = importlib.import_module("release.sdar_gsm.runner_native")
        receipt = runner.run_native(
            plan=queue,
            checkpoint=args.checkpoint,
            sglang_root=args.sglang_root,
            output=args.output,
            tokenizer=tokenizer,
            max_total_tokens=max_total_tokens,
            gpu=args.gpu,
            mem_fraction_static=args.mem_fraction_static,
            tensor_parallel_size=args.tensor_parallel_size,
        )
    else:
        if args.headroom_percent != 0:
            raise ValueError(
                "this round pins SDAR Mixed-Q headroom at 0%; soft Q budget is retained"
            )
        for name in ("checkout", "timing", "gains"):
            if getattr(args, name) is None:
                raise ValueError(f"mixedq arm requires --{name.replace('_', '-')}")
        for name in ("timing_sha256", "gains_sha256", "atlas_sha256"):
            if not getattr(args, name):
                raise ValueError(f"mixedq arm requires --{name.replace('_', '-')}")
        runner = importlib.import_module("release.sdar_gsm.runner_mixedq")
        receipt = runner.run_mixedq(
            plan=queue,
            checkpoint=args.checkpoint,
            checkout=args.checkout,
            timing=args.timing,
            timing_sha256=args.timing_sha256,
            gains=args.gains,
            gains_sha256=args.gains_sha256,
            atlas_sha256=args.atlas_sha256,
            output=output,
            tokenizer=tokenizer,
            max_total_tokens=max_total_tokens,
            headroom_percent=args.headroom_percent,
            mem_fraction_static=args.mem_fraction_static,
            group=group,
        )
    if group is not None and args.arm == "mixedq":
        receipt["tensor_parallel"] = group.finish(
            Path(args.output), compare=partial(_compare_tp_rank, Path(output), receipt))
    else:
        receipt["tensor_parallel"] = {"size": args.tensor_parallel_size, "rank": 0}
    receipt["gpu_started"] = True
    receipt["measurement_policy"] = {
        "wall_clock_stopped_before_export": True,
        "no_extra_per_request_decode_or_sync": True,
        "scoring_export": "after run_fifo returned and the backend synchronized",
        "engine_physical_ledger": "existing native/Mixed-Q ledger only",
    }
    receipt["caliber"] = build_caliber(
        workload, queue, tokenizer=tokenizer,
        tokenizer_name=_tokenizer_name(tokenizer, args.checkpoint),
    )
    receipt["capacity"] = capacity_report
    if bs256_bounds is not None:
        receipt["bs256_kv_pool_bounds"] = bs256_bounds
    # Scoring is a separate gated process.  The measurement process exports
    # outputs only; it never grades, decodes during the timed interval, or
    # writes a score that could be mistaken for an in-band measurement.
    receipt["quality_status"] = (
        "not_scored" if receipt.get("outputs_exported") else "unaccepted"
    )
    receipt["score"] = None
    (output / "caliber.json").write_text(
        json.dumps(receipt["caliber"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "capacity.json").write_text(
        json.dumps(capacity_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return receipt


def _score(args) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.seal:
        seal = json.loads(Path(args.seal).read_text(encoding="utf-8"))
        actual = _sha256_file(args.inputs)
        if seal.get("outputs_sha256") != actual:
            raise ValueError(
                f"sealed outputs differ from --inputs: {seal.get('outputs_sha256')} != {actual}"
            )
    workload = load_workload(args.workload)
    outputs = scoring.load_jsonl(args.inputs)
    if args.official_scorer is None:
        raise scoring.ScoringError(
            "--official-scorer is required; only the shared official scorer is supported"
        )
    tokenizer = _tokenizer(args.checkpoint)
    score = scoring.score_official(
        workload, outputs, args.official_scorer, tokenizer,
    )
    scoring.write_score(score, args.output)
    return {key: score.get(key) for key in (
        "status", "scored", "correct", "accuracy", "metric",
        "truncation_rate", "quality_publishable", "reason",
    )}


def _caliber(args) -> dict[str, Any]:
    workload = load_workload(args.workload)
    if args.expected_caliber:
        expected = json.loads(Path(args.expected_caliber).read_text(encoding="utf-8"))
        result = verify_caliber(expected, workload)
        if not result["ok"]:
            raise ValueError(f"caliber mismatch: {json.dumps(result, sort_keys=True)}")
        return result
    tokenizer = _tokenizer(args.checkpoint)
    queue = build_queue(workload, tokenizer, batch=args.batch,
                        warmup_count=args.warmup_count, cap=args.cap)
    return build_caliber(workload, queue, tokenizer=tokenizer,
                         tokenizer_name=_tokenizer_name(tokenizer, args.checkpoint))


def _sha256_file(path: str | Path) -> str:
    from hashlib import sha256

    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seal(args) -> dict[str, Any]:
    """Seal the post-measurement export without decoding or touching a GPU."""
    workload = load_workload(args.workload)
    rows = scoring.load_jsonl(args.inputs)
    measurement = [row for row in rows if row.get("phase") == "measurement"]
    first_pass = [row for row in measurement if row.get("first_pass") is True]
    first_pass_ids = {row.get("task_id") for row in first_pass}
    seal = {
        "schema": "sdar-gsm-seal-v1",
        "workload_sha256": workload.payload_sha256,
        "workload_file_sha256": _sha256_file(args.workload),
        "unique_count": workload.unique_count,
        "outputs": str(args.inputs),
        "outputs_sha256": _sha256_file(args.inputs),
        "outputs_bytes": Path(args.inputs).stat().st_size,
        "rows": len(rows),
        "measurement_rows": len(measurement),
        "first_pass_rows": len(first_pass),
        "first_pass_complete": (
            first_pass_ids == set(workload.task_ids)
            and len(first_pass_ids) == workload.unique_count
        ),
        "phase": "post_measurement",
        "gpu_started": False,
        "decode": False,
        "scoring": False,
    }
    if args.queue_manifest:
        seal["queue_manifest"] = str(args.queue_manifest)
        seal["queue_manifest_sha256"] = _sha256_file(args.queue_manifest)
    Path(args.output).write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return seal


def _doctor(args) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "sdar-gsm-doctor-v1",
        "gpu_started": False,
        "modules": {},
        "paths": {},
    }
    for name in ("release.benchmark_queue", "release.phase_gate",
                 "transformers", "torch", "sglang"):
        report["modules"][name] = importlib.util.find_spec(name) is not None
    try:
        module = queue_source_module()
        report["queue_source"] = {
            "available": True,
            "measurement_count": hasattr(module, "measurement_count"),
        }
        if hasattr(module, "measurement_count"):
            report["queue_counts"] = {
                str(batch): measurement_count(GSM8K_UNIQUE, batch)
                for batch in BATCHES
            }
    except QueueSourceUnavailable as exc:
        report["queue_source"] = {"available": False, "error": str(exc)}
    for name in ("workload", "checkpoint", "sglang_root"):
        value = getattr(args, name, None)
        report["paths"][name] = {
            "value": str(value) if value is not None else None,
            "exists": bool(value and Path(value).exists()),
        }
    report["expected_counts"] = {
        str(batch): EXPECTED_COUNTS[(GSM8K_UNIQUE, batch)]
        for batch in BATCHES
    }
    report["formal_cap"] = CAP
    report["unique_count"] = GSM8K_UNIQUE
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "run", "score", "seal", "caliber", "doctor"),
                        default="plan")
    parser.add_argument("--arm", choices=("native", "mixedq"), default="native")
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--inputs", type=Path, help="outputs.jsonl for --mode score")
    parser.add_argument("--seal", type=Path, help="seal.json produced after timing")
    parser.add_argument("--official-scorer", type=Path,
                        help="pinned upstream gsm8k dataset.py for official is_correct")
    parser.add_argument("--queue-manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, choices=BATCHES, default=16)
    parser.add_argument("--cap", type=int, default=CAP)
    parser.add_argument("--warmup-count", type=int, default=256)
    parser.add_argument("--sglang-root", type=Path)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--timing-sha256")
    parser.add_argument("--gains", type=Path)
    parser.add_argument("--gains-sha256")
    parser.add_argument("--atlas-sha256")
    parser.add_argument("--headroom-percent", type=int, choices=(0, 10, 20, 30), default=0)
    parser.add_argument("--gpu", type=int, choices=(0, 4))
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2), default=1,
                        help="ranks over GPUs 0 and 4 (NVLink); the launcher names the devices")
    parser.add_argument("--allow-gpu", action="store_true")
    parser.add_argument("--gpu-memory-gb", type=float, default=80.0)
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--activation-reserve-gb", type=float, default=4.0)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--bs256-kv-pool", type=int,
                        help="optional bounded KV pool for BS256 only")
    parser.add_argument("--paired-fifo-kv-pool", action="store_true",
                        help="size both arms from the largest live subset of the exact FIFO")
    parser.add_argument("--allow-capacity-overflow", action="store_true")
    parser.add_argument("--expected-workload-sha256")
    parser.add_argument("--expected-caliber", type=Path)
    args = parser.parse_args(argv)
    if args.mode != "doctor" and args.output is None:
        parser.error(f"--output is required for --mode {args.mode}")
    if args.mode in ("plan", "run", "caliber") and args.workload is None:
        parser.error(f"--workload is required for --mode {args.mode}")
    if args.mode in ("plan", "caliber") and args.checkpoint is None:
        parser.error(f"--checkpoint is required for --mode {args.mode}")
    if args.mode == "run" and args.checkpoint is None:
        parser.error("--checkpoint is required for --mode run")
    if args.mode in ("score", "seal") and args.inputs is None:
        parser.error(f"--inputs is required for --mode {args.mode}")
    if args.mode == "score" and args.official_scorer is None:
        parser.error("--official-scorer is required for --mode score")
    if args.mode == "score" and args.checkpoint is None:
        parser.error("--checkpoint is required for --mode score (offline decoding)")
    if args.bs256_kv_pool is not None and args.batch != 256:
        parser.error("--bs256-kv-pool is only valid with --batch 256")
    if args.bs256_kv_pool is not None and args.max_total_tokens is not None:
        parser.error("--bs256-kv-pool and --max-total-tokens are mutually exclusive")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == "plan":
        result = _plan(args)
    elif args.mode == "run":
        result = _run(args)
    elif args.mode == "score":
        result = _score(args)
    elif args.mode == "seal":
        result = _seal(args)
    elif args.mode == "caliber":
        result = _caliber(args)
    else:
        result = _doctor(args)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
