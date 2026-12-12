#!/usr/bin/env python3
"""Frozen-ShareGPT external-feed runner for the pinned FOCUS SGLang path.

CPU-only contract: ``--validate-only`` reads and audits local files only and
never imports or constructs an SGLang Engine.  The full run mode must be launched
separately after an explicit GPU authorization.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter_ns
from typing import Any


PINNED_SHA = "277f1d158b977867425a50ed17a6218466139c9e"
EXPECTED_SCHEMA = "sharegpt-serving-workload/v1"
EXPECTED_COUNT = 1024
EXPECTED_CAP = 512
MODELS = {
    "llada": ("LLaDA2MoeModelLM", 156892, "<|mask|>", 156895),
    "sdar": ("SDARForCausalLM", 151643, "<|MASK|>", 151669),
}
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SAMPLING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 1,
    "max_new_tokens": EXPECTED_CAP,
    "ignore_eos": False,
}


@dataclass
class Audit:
    manifest_sha256: str
    samples_sha256: str
    count: int
    cap: int
    prompt_token_min: int
    prompt_token_max: int
    prompt_token_mean: float
    prompt_token_median: float
    prompt_token_total: int
    required_max_total_tokens: int


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="llada", choices=MODELS)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--focus-root", required=True, type=Path)
    parser.add_argument("--algorithm-config", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", required=True, type=int, choices=BATCHES)
    parser.add_argument("--smoke", action="store_true", help="Unreported two-request mechanics check")
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--warmup-count", type=int, default=0)
    parser.add_argument("--validate-only", action="store_true")


def verify_upstream(root: Path) -> dict[str, str]:
    if not (root / "python/sglang").is_dir():
        raise ValueError(f"focus root has no python/sglang: {root}")
    repo = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True
    ).strip()
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != PINNED_SHA:
        raise ValueError(f"FOCUS commit {commit} is not pinned {PINNED_SHA}")
    dirty = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--short", "--", "SGLangFOCUS"],
        text=True,
    ).strip()
    if dirty:
        raise ValueError(f"pinned SGLangFOCUS tree is dirty:\n{dirty}")
    return {"repository": repo, "commit": commit}


def load_workload(path: Path, expected_file_sha: str | None) -> dict:
    blob = path.read_bytes()
    file_sha = sha256(blob).hexdigest()
    if expected_file_sha and file_sha != expected_file_sha:
        raise ValueError(f"manifest file SHA mismatch: {file_sha}")
    manifest = json.loads(blob)
    samples = manifest.get("samples")
    if manifest.get("schema") == "other-scoring-workload/v1":
        from release.eval_manifest import checked

        if checked(path, manifest):
            return manifest
    if manifest.get("schema") == "gsm8k-workload/v1":
        if not isinstance(samples, list) or not samples:
            raise ValueError("GSM8K manifest has no samples")
        if manifest.get("generation", {}).get("max_new_tokens") != EXPECTED_CAP:
            raise ValueError("GSM8K manifest cap mismatch")
        if manifest.get("unique_count") != len(samples):
            raise ValueError("GSM8K manifest unique_count mismatch")
        if sha256(canonical(samples)).hexdigest() != manifest.get("samples_sha256"):
            raise ValueError("canonical GSM8K samples SHA mismatch")
        task_ids = [row.get("task_id") for row in samples]
        prompts = [row.get("prompt") for row in samples]
        if len(set(task_ids)) != len(samples) or len(set(prompts)) != len(samples):
            raise ValueError("GSM8K manifest has duplicate task IDs or prompts")
        return manifest
    fields_ok = (
        manifest.get("schema") == EXPECTED_SCHEMA
        and manifest.get("task") == "sharegpt"
        and manifest.get("max_new_tokens") == EXPECTED_CAP
        and isinstance(samples, list)
        and manifest.get("count") == len(samples)
    )
    if not fields_ok:
        raise ValueError("ShareGPT manifest protocol fields mismatch")
    samples_sha = sha256(canonical(samples)).hexdigest()
    if samples_sha != manifest.get("samples_sha256"):
        raise ValueError("canonical ShareGPT samples SHA mismatch")
    task_ids = [row.get("task_id") for row in samples]
    prompts = [row.get("prompt") for row in samples]
    if len(set(task_ids)) != len(samples) or len(set(prompts)) != len(samples):
        raise ValueError("ShareGPT manifest has duplicate task IDs or prompts")
    if any(row.get("reference") != {"scoring": "not_applicable"} for row in samples):
        raise ValueError("ShareGPT manifest is not the non-grading serving corpus")
    return manifest


def validate_model_config(args: argparse.Namespace) -> dict:
    import yaml

    architecture, _, _, _ = MODELS[args.model]
    checkpoint_config = json.loads((args.checkpoint / "config.json").read_text())
    if checkpoint_config.get("architectures") != [architecture]:
        raise ValueError(f"checkpoint architecture mismatch: {checkpoint_config.get('architectures')}")
    native_name = {"llada": "llada2_focus.yaml", "sdar": "sdar_focus.yaml"}[args.model]
    expected = yaml.safe_load((args.focus_root / "configs" / native_name).read_text())
    if args.model == "sdar":
        expected["threshold"] = 0.9
    actual = yaml.safe_load(args.algorithm_config.read_text())
    if actual != expected:
        raise ValueError(f"unexpected FOCUS {args.model} configuration: {actual!r}")
    return actual


def load_tokenizer(checkpoint: Path, model: str):
    from transformers import AutoTokenizer

    _, eos_id, mask_token, mask_id = MODELS[model]
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint), local_files_only=True, trust_remote_code=(model == "sdar")
    )
    if tokenizer.eos_token_id != eos_id:
        raise ValueError(f"{model} EOS is {tokenizer.eos_token_id!r}, expected {eos_id}")
    if tokenizer.convert_tokens_to_ids(mask_token) != mask_id:
        raise ValueError(f"{model} generation mask ID mismatch")
    return tokenizer


def encode_workload(manifest: dict, tokenizer, model: str) -> tuple[list[list[int]], Audit]:
    mask_id = MODELS[model][3]
    encoded: list[list[int]] = []
    cache: dict[str, tuple[int, ...]] = {}
    for row in manifest["samples"]:
        prompt = row["prompt"]
        ids = cache.get(prompt)
        if ids is None:
            value = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
            if hasattr(value, "tolist"):
                value = value.tolist()
            ids = tuple(int(token) for token in value)
            if not ids or any(token < 0 for token in ids):
                raise ValueError(f"invalid prompt IDs for {row['task_id']}")
            if model == "sdar":
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
                )
                if ids != tuple(tokenizer.encode(rendered, add_special_tokens=False)):
                    raise ValueError(f"SDAR chat-template tokenize/direct paths disagree: {row['task_id']}")
            if mask_id in ids:
                raise ValueError(f"prompt contains generation mask: {row['task_id']}")
            cache[prompt] = ids
        encoded.append(list(ids))
    lengths = [len(ids) for ids in encoded]
    audit = Audit(
        manifest_sha256="",
        samples_sha256=manifest["samples_sha256"],
        count=len(encoded),
        cap=EXPECTED_CAP,
        prompt_token_min=min(lengths),
        prompt_token_max=max(lengths),
        prompt_token_mean=statistics.mean(lengths),
        prompt_token_median=statistics.median(lengths),
        prompt_token_total=sum(lengths),
        required_max_total_tokens=0,
    )
    return encoded, audit


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_outputs(
    path: Path,
    rows: list[dict],
    special_ids: set[int],
    expected_rids: list[str],
    task_ids: list[str],
    seeds: list[int],
    first_pass_count: int | None = None,
) -> dict:
    completion_tokens = 0
    delivered = 0
    finish_reasons: dict[str, int] = {}
    expected = {rid: index for index, rid in enumerate(expected_rids)}
    seen: set[str] = set()
    with path.open("w", encoding="utf-8") as handle:
        for raw in rows:
            rid = raw["meta_info"]["id"]
            if rid not in expected or rid in seen:
                raise RuntimeError(f"unknown or repeated output rid: {rid}")
            seen.add(rid)
            index = expected[rid]
            ids = raw.get("output_ids")
            if not isinstance(ids, list) or not all(type(token) is int for token in ids):
                raise RuntimeError(f"missing integer output_ids for {rid}")
            reason = str(
                raw.get("meta_info", {}).get("finish_reason", {}).get("type", "unknown")
            )
            if len(ids) > EXPECTED_CAP or reason not in {"stop", "length"}:
                raise RuntimeError(f"invalid finish reason or token count for {rid}")
            finish_reasons[reason] = finish_reasons.get(reason, 0) + 1
            engine_tokens = raw.get("meta_info", {}).get("completion_tokens")
            if engine_tokens is not None:
                engine_tokens = int(engine_tokens)
                if not 0 <= engine_tokens <= EXPECTED_CAP:
                    raise RuntimeError(f"completion token count outside cap for {rid}")
                completion_tokens += engine_tokens
            delivered += sum(token not in special_ids for token in ids)
            text = raw.get("text")
            row = {
                "rid": rid,
                "ordinal": index,
                "task_id": task_ids[index],
                "seed": seeds[index],
                "output_ids": ids,
                "text_present": isinstance(text, str),
                "text": text if isinstance(text, str) else None,
                "completion_tokens": engine_tokens,
                "finish_reason": reason,
            }
            if first_pass_count is not None:
                row["first_pass"] = index < first_pass_count
            handle.write(
                json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
            )
    return {
        "request_count": len(rows),
        "all_requested_rids_observed": seen == set(expected),
        "completion_tokens": completion_tokens,
        "delivered_non_special": delivered,
        "finish_reasons": finish_reasons,
    }


def run_validate(args: argparse.Namespace) -> Audit:
    upstream = verify_upstream(args.focus_root)
    algorithm = validate_model_config(args)
    manifest = load_workload(args.manifest, args.expected_manifest_sha256)
    tokenizer = load_tokenizer(args.checkpoint, args.model)
    _, audit = encode_workload(manifest, tokenizer, args.model)
    audit.manifest_sha256 = sha256(args.manifest.read_bytes()).hexdigest()
    audit.required_max_total_tokens = args.max_total_tokens or (
        args.batch * (audit.prompt_token_max + EXPECTED_CAP)
    )
    print(
        json.dumps(
            {
                "mode": "cpu_validate",
                "upstream": upstream,
                "model": args.model,
                "checkpoint": str(args.checkpoint),
                "batch": args.batch,
                "algorithm_config": str(args.algorithm_config),
                "threshold": algorithm["threshold"],
                "audit": asdict(audit),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return audit


def run_native(args: argparse.Namespace) -> None:
    if args.warmup_count < 0:
        raise ValueError("warmup count must be nonnegative")
    if not args.output:
        raise ValueError("--output is required outside --validate-only")
    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")
    verify_upstream(args.focus_root)
    algorithm = validate_model_config(args)
    manifest = load_workload(args.manifest, args.expected_manifest_sha256)
    tokenizer = load_tokenizer(args.checkpoint, args.model)
    input_ids, audit = encode_workload(manifest, tokenizer, args.model)
    samples = manifest["samples"]
    first_pass_count = None
    if os.environ.get("BDLM_QUALITY_SPEED_QUEUE") == "1":
        from release.benchmark_queue import measurement_rows

        first_pass_count = len(samples)
        indices = [index for _, index, _ in measurement_rows(first_pass_count, args.batch)]
        input_ids = [input_ids[i] for i in indices]
        samples = [samples[i] for i in indices]
    if args.smoke:
        input_ids, samples = input_ids[:2], samples[:2]
    rids = [
        f"focus-sharegpt-{args.model}-bs{args.batch}-{index:05d}"
        for index in range(len(input_ids))
    ]
    required = args.max_total_tokens or (
        args.batch * (audit.prompt_token_max + EXPECTED_CAP)
    )

    sys.path.insert(0, str(args.focus_root / "python"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataclasses import asdict as dataclass_asdict
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs
    from phase_timing import finish_native, install_native

    class ObservedEngine(Engine):
        pass

    ObservedEngine.run_scheduler_process_func = staticmethod(install_native)
    server_args = ServerArgs(
        model_path=str(args.checkpoint.resolve()),
        trust_remote_code=True,
        dtype="bfloat16",
        tp_size=1,
        max_running_requests=args.batch,
        max_total_tokens=required,
        disable_radix_cache=True,
        random_seed=args.seed,
        attention_backend="flashinfer",
        disable_cuda_graph=True,
        dllm_algorithm="LowConfidence",
        dllm_enable_focus=True,
        dllm_enable_delayed_cache=True,
        dllm_algorithm_config=str(args.algorithm_config.resolve()),
        mem_fraction_static=args.mem_fraction_static,
    )
    args.output.mkdir(parents=True)
    os.environ["BDLM_SHAREGPT_NATIVE_PHASE_DIR"] = str(args.output.resolve())
    run_manifest = {
        "schema": "focus-sharegpt-native-run/v1",
        "upstream_commit": PINNED_SHA,
        "host": os.uname().nodename,
        "cluster_alias": os.environ["FOCUS_CLUSTER"],
        "gpu_uuid": os.environ["FOCUS_GPU_UUID"],
        "gpu_index": int(os.environ["FOCUS_GPU_INDEX"]),
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "samples_sha256": manifest["samples_sha256"],
        "model": args.model,
        "checkpoint": str(args.checkpoint.resolve()),
        "algorithm_config": str(args.algorithm_config.resolve()),
        "algorithm_config_sha256": sha256(args.algorithm_config.read_bytes()).hexdigest(),
        "threshold": algorithm["threshold"],
        "block_size": algorithm["block_size"],
        "focus_alpha": algorithm["focus_alpha"],
        "batch": args.batch,
        "request_count": len(input_ids),
        "diagnostic_only": args.smoke,
        "warmup_count": args.warmup_count,
        "algorithm": "LowConfidence",
        "repeat_block_stop": False,
        "cap": EXPECTED_CAP,
        "sampling": SAMPLING,
        "prompt_token_audit": dataclass_asdict(audit),
        "required_max_total_tokens": required,
    }
    write_json(args.output / "run-manifest.json", run_manifest)
    engine = None
    try:
        engine = ObservedEngine(**dataclass_asdict(server_args))
        if args.warmup_count:
            warm = [input_ids[i % len(input_ids)] for i in range(args.warmup_count)]
            engine.generate(input_ids=warm, rid=[f"focus-warmup-{i}" for i in range(len(warm))],
                            sampling_params=[dict(SAMPLING) for _ in warm])
            finish_native(args.output, "warmup", require_focus=False)
        if os.environ.get("FOCUS_PROFILE_RANGE") == "1":
            import torch as _t
            _t.cuda.cudart().cudaProfilerStart()
        _profiler = None
        _prof_timer = None
        if os.environ.get("FOCUS_SGLANG_PROFILE"):
            _start, _count = os.environ["FOCUS_SGLANG_PROFILE"].split(":")
            engine.start_profile(output_dir=str(args.output / "profile"),
                                 start_step=int(_start), num_steps=int(_count),
                                 activities=["GPU"])
        if os.environ.get("FOCUS_TORCH_PROFILE_FULL") == "1":
            import torch as _t
            _profiler = _t.profiler.profile(activities=[_t.profiler.ProfilerActivity.CUDA])
            _profiler.start()
        elif os.environ.get("FOCUS_TORCH_PROFILE"):
            import torch as _t, threading as _th
            _profiler = _t.profiler.profile(activities=[_t.profiler.ProfilerActivity.CUDA])
            _profiler.start()
            _prof_timer = _th.Timer(float(os.environ["FOCUS_TORCH_PROFILE"]), _profiler.stop)
            _prof_timer.start()
        started_ns = perf_counter_ns()
        raw_outputs = engine.generate(
            input_ids=input_ids,
            rid=rids,
            sampling_params=[dict(SAMPLING) for _ in input_ids],
        )
        stopped_ns = perf_counter_ns()
        if os.environ.get("FOCUS_PROFILE_RANGE") == "1":
            import torch as _t
            _t.cuda.cudart().cudaProfilerStop()
        if os.environ.get("FOCUS_SGLANG_PROFILE"):
            try:
                engine.stop_profile()
            except Exception:
                pass
        if _profiler is not None:
            if _prof_timer is not None:
                _prof_timer.cancel()
            try:
                _profiler.stop()
            except Exception:
                pass
        phase = finish_native(args.output, "measurement")
    finally:
        if engine is not None:
            try:
                engine.shutdown()
            except Exception:
                pass
    wall_seconds = (stopped_ns - started_ns) / 1e9
    special_ids = set(tokenizer.all_special_ids) | {MODELS[args.model][3]}
    measurement = write_outputs(
        args.output / "outputs.jsonl",
        raw_outputs,
        special_ids,
        rids,
        [row["task_id"] for row in samples],
        [int(row["seed"]) for row in samples],
        first_pass_count=first_pass_count,
    )
    if not measurement["all_requested_rids_observed"]:
        raise RuntimeError("missing measured requests")
    phases = phase["phases"]
    total_cuda_s = sum(row["cuda_ms"] for row in phases.values()) / 1000.0
    prefill_cuda_s = phases["prefill"]["cuda_ms"] / 1000.0
    decode_cuda_s = phases["decode"]["cuda_ms"] / 1000.0
    mixed_cuda_s = phases["mixed"]["cuda_ms"] / 1000.0
    delivered = measurement["delivered_non_special"]
    adjusted_wall = wall_seconds - prefill_cuda_s
    summary = {
        **run_manifest,
        "schema": "focus-sharegpt-native-summary/v1",
        "started_ns": started_ns,
        "stopped_ns": stopped_ns,
        "wall_seconds": wall_seconds,
        "global_requests_per_second": len(input_ids) / wall_seconds,
        "global_delivered_tokens_per_second": delivered / wall_seconds,
        "cuda_forward": phase,
        "total_cuda_forward_seconds": total_cuda_s,
        "prefill_cuda_seconds": prefill_cuda_s,
        "decode_cuda_seconds": decode_cuda_s,
        "mixed_cuda_seconds": mixed_cuda_s,
        "prefill_cuda_adjusted_wall_seconds": adjusted_wall,
        "prefill_adjusted_delivered_tokens_per_second": (
            delivered / adjusted_wall if adjusted_wall > 0 else None
        ),
        "decode_cuda_delivered_tokens_per_second": (
            delivered / (decode_cuda_s + mixed_cuda_s) if decode_cuda_s + mixed_cuda_s else None
        ),
        "measurement": measurement,
        "timing_metric_notes": {
            "prefill_adjusted": (
                "wall minus pure-prefill CUDA time; mixed rows retained"
            ),
            "decode": (
                "denominator includes all decode-bearing forwards; mixed reported separately"
            ),
        },
    }
    write_json(args.output / "summary.json", summary)
    if _profiler is not None:
        rows = [{"name": e.key, "self_cuda_ms": e.self_device_time_total / 1000.0, "calls": e.count}
                for e in _profiler.key_averages()]
        rows.sort(key=lambda row: -row["self_cuda_ms"])
        write_json(args.output / "torch-profile.json",
                   {"window_seconds": float(os.environ.get("FOCUS_TORCH_PROFILE", "0")),
                    "rows": rows[:40]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    args = parser.parse_args()
    if args.validate_only:
        run_validate(args)
    else:
        run_native(args)


if __name__ == "__main__":
    main()
