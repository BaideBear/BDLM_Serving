"""CPU planning, official-score, bridge, and comparison entry points."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from .capacity import load_kv_sizing, required_max_total_tokens
from .runner_common import (
    mixedq_metrics, plan_manifest, write_json, write_jsonl)
from .scoring import refresh_quality_status, score_official
from .workload import (
    BATCHES, GSM8K_UNIQUE, QueueSourceUnavailable, build_queue,
    load_llada_tokenizer, load_workload, measurement_count, queue_source_module)


def _native_summary(path: Path) -> dict[str, Any]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    expected = {"schema": "llada-gsm-native-speed-v1", "arm": "native", "status": "complete"}
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"not a completed native GSM8K summary: {path}")
    return summary


def _mixedq_summary(path: Path) -> dict[str, Any]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete" or summary.get("request_count") is None:
        raise ValueError(f"not a completed Mixed-Q speed summary: {path}")
    if summary.get("_llada_gsm_audit", {}).get("arm") != "mixedq_edge_r2_include_zero":
        raise ValueError("Mixed-Q summary lacks the explicit GSM8K edge-r2 audit seal")
    export = summary.get("_llada_gsm_audit", {}).get("output_export", {})
    if export.get("written") is not True or export.get("rows") != summary.get("request_count"):
        raise ValueError("Mixed-Q summary does not seal an export of every same-inference output")
    summary["speed"] = mixedq_metrics(summary)
    summary["manifest_samples_sha256"] = summary.get("_llada_gsm_audit", {}).get(
        "manifest_samples_sha256")
    return summary


def _plan(args) -> dict[str, Any]:
    workload = load_workload(args.workload, require_manifest=True)
    tokenizer = load_llada_tokenizer(args.checkpoint)
    plan = build_queue(workload, tokenizer, batch=args.batch)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "bridge.jsonl", workload.bridge_rows())
    write_jsonl(output / "queue-manifest.jsonl", plan.manifests())
    sizing = load_kv_sizing(args.checkpoint)
    result = {
        "schema": "llada-gsm-plan-v1", "workload_source": str(args.workload),
        "workload_sha256": workload.payload_sha256, "queue": plan_manifest(plan, arm="plan"),
        "official_manifest": True,
        "kv_sizing": sizing.to_dict(),
        "full_batch_max_total_tokens": required_max_total_tokens(
            plan.max_prompt_tokens, plan.cap, plan.batch),
    }
    write_json(output / "plan.json", result)
    return result


def _bridge(args) -> dict[str, Any]:
    workload = load_workload(args.workload)
    rows = workload.bridge_rows()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, rows)
    return {"schema": "llada-gsm-bridge-v1", "source": str(args.workload),
            "source_sha256": workload.payload_sha256, "rows": len(rows), "output": str(output)}


def _run(args) -> dict[str, Any]:
    if not args.allow_gpu:
        parser.error("GPU execution requires --allow-gpu")
    if os.environ.get("LLADA_GSM_REQUIRE_PHASE_GATE") != "1":
        parser.error("run through release.phase_gate measure via release/llada_gsm/run.sh")
    from .runner_native import run_native
    return run_native(workload_path=args.workload, checkpoint=args.checkpoint,
                      output=args.output, batch=args.batch, gpu=args.gpu,
                      gpu_uuid=args.gpu_uuid,
                      mem_fraction_static=args.mem_fraction_static,
                      max_total_tokens=args.max_total_tokens,
                      tensor_parallel_size=args.tensor_parallel_size)


def _score(args) -> dict[str, Any]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        if os.environ["CUDA_VISIBLE_DEVICES"] != "":
            parser.error("score mode must run under release.phase_gate score with CUDA hidden")
    workload = load_workload(args.workload, require_manifest=True)
    input_dir = Path(args.inputs)
    output_path = Path(args.output)
    if output_path == input_dir / "outputs.scored.jsonl":
        output_path.parent.mkdir(parents=True, exist_ok=True)
    if not (input_dir / "outputs.jsonl").exists():
        raise FileNotFoundError(
            f"{input_dir}/outputs.jsonl is required; Mixed-Q must export the same inference")
    raw_rows = [json.loads(line) for line in (input_dir / "outputs.jsonl").read_text().splitlines()]
    if any(row.get("output_ids") is not None for row in raw_rows):
        if args.checkpoint is None:
            parser.error("decoding exported output_ids requires --checkpoint")
        tokenizer = load_llada_tokenizer(args.checkpoint)
    else:
        tokenizer = None
    quality = score_official(workload, raw_rows, str(args.scorer), tokenizer=tokenizer)
    write_jsonl(output_path, quality.pop("per_task"))
    summary_path = input_dir / "summary.json"
    if not summary_path.exists():
        summary = {"schema": "llada-gsm-score-only-v1", "speed_summary_available": False}
    elif json.loads(summary_path.read_text()).get("arm") == "native":
        summary = _native_summary(summary_path)
    else:
        try:
            summary = _mixedq_summary(summary_path)
        except ValueError as exc:
            summary = {"schema": "llada-gsm-speed-audit-unavailable-v1",
                       "speed_summary_available": True, "error": str(exc)}
    refresh_quality_status(summary, quality)
    write_json(input_dir / "quality.json", quality)
    write_json(input_dir / "summary.scored.json", summary)
    return summary


def _compare(args) -> dict[str, Any]:
    native = _native_summary(Path(args.native) / "summary.scored.json")
    mixedq = _mixedq_summary(Path(args.mixedq) / "summary.scored.json")
    native_q = native.get("quality", {}).get("quality_publishable") is True
    mixedq_q = mixedq.get("quality", {}).get("quality_publishable") is True
    result = {
        "schema": "llada-gsm-comparison-v1",
        "queue_sha256_equal": native["queue_sha256"] == mixedq["queue_sha256"],
        "manifest_samples_sha256_equal": (
            native.get("manifest_samples_sha256") == mixedq.get("manifest_samples_sha256")),
        "batch_equal": native["batch"] == mixedq["batch"],
        "count_equal": native["measurement_count"] == mixedq["measurement_count"],
        "native": {"wall_seconds": native["speed"]["wall_seconds"],
                   "requests_per_second": native["speed"]["requests_per_second"]},
        "mixedq": {"wall_seconds": mixedq["speed"]["wall_seconds"],
                   "requests_per_second": mixedq["speed"]["requests_per_second"]},
        "native_over_mixedq_wall_seconds": (
            native["speed"]["wall_seconds"] / mixedq["speed"]["wall_seconds"]
            if mixedq["speed"]["wall_seconds"] else None),
        "quality_publishable": bool(native_q and mixedq_q),
    }
    if native_q and mixedq_q:
        result["accuracy_delta_native_minus_mixedq"] = (
            native["quality"]["accuracy"] - mixedq["quality"]["accuracy"])
    else:
        result["accuracy_delta_native_minus_mixedq"] = None
        result["quality_note"] = "comparison of quality withheld until both arms are complete"
    write_json(args.output, result)
    return result


def _doctor(args) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "llada-gsm-doctor-v1", "gpu_started": False,
        "expected_counts": {str(batch): EXPECTED for batch, EXPECTED in (
            (batch, measurement_count(GSM8K_UNIQUE, batch)) for batch in BATCHES)},
        "paths": {}, "modules": {},
    }
    try:
        module = queue_source_module()
        report["queue_source"] = {"available": True,
                                  "measurement_count": hasattr(module, "measurement_count")}
    except QueueSourceUnavailable as exc:
        report["queue_source"] = {"available": False, "error": str(exc)}
    import importlib.util
    for name in ("transformers", "torch", "sglang"):
        report["modules"][name] = importlib.util.find_spec(name) is not None
    for name in ("workload", "checkpoint"):
        value = getattr(args, name, None)
        report["paths"][name] = {"value": str(value) if value else None,
                                 "exists": bool(value and Path(value).exists())}
    return report


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=("plan", "bridge", "run", "score", "compare", "doctor"),
                    default="doctor")
parser.add_argument("--arm", choices=("native", "mixedq"), default="native")
parser.add_argument("--workload", type=Path)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--scorer", type=Path, help="pinned upstream GSM8K dataset.py")
parser.add_argument("--output", type=Path)
parser.add_argument("--inputs", type=Path, help="directory containing outputs.jsonl and summary.json")
parser.add_argument("--native", type=Path)
parser.add_argument("--mixedq", type=Path)
parser.add_argument("--batch", type=int, choices=BATCHES, default=16)
parser.add_argument("--gpu", type=int, choices=(0, 4), default=0)
parser.add_argument("--gpu-uuid")
parser.add_argument("--allow-gpu", action="store_true")
parser.add_argument("--mem-fraction-static", type=float, default=0.85)
parser.add_argument("--max-total-tokens", type=int)
parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2), default=1,
                    help="ranks over GPUs 0 and 4 (NVLink); the two-card launcher names the devices")


def main(argv=None) -> int:
    args = parser.parse_args(argv)
    if args.mode in ("plan", "run") and (args.workload is None or args.checkpoint is None):
        parser.error(f"--mode {args.mode} requires --workload and --checkpoint")
    if args.mode in ("plan", "run", "compare") and args.output is None:
        parser.error(f"--mode {args.mode} requires --output")
    if args.mode == "bridge" and (args.workload is None or args.output is None):
        parser.error("--mode bridge requires --workload and --output")
    if args.mode == "score" and (args.workload is None or args.inputs is None
                                 or args.output is None or args.scorer is None):
        parser.error("--mode score requires --workload, --inputs, --output and --scorer")
    if args.mode == "compare" and (args.native is None or args.mixedq is None):
        parser.error("--mode compare requires --native and --mixedq")
    if args.mode == "run" and args.arm != "native":
        parser.error("run mode exposes only the direct native arm; edge-r2 uses run.sh")
    handlers = {"plan": _plan, "bridge": _bridge, "run": _run, "score": _score,
                "compare": _compare, "doctor": _doctor}
    result = handlers[args.mode](args)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
