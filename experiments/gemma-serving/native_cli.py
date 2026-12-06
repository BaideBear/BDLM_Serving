"""Executable SGLang native Gemma FIFO and same-process native qualification.

  python -m experiments.gemma-serving.native_cli --checkpoint PATH --sglang-checkout PATH \
      --corpus PATH --out FRESH_DIR --batch-size 64 --mode fifo

Use native_handoff on n164 to transfer GPU4 through the registered gpu-hold
script. ``--mode qualify`` compares native generate with its SRT decoder leaf.
``--mode fifo`` uses the shared finite FIFO contract (256 warmup, 2048 measured).
Nonstandard counts require ``--pilot`` and can never produce a formal result.
The default --memory-mode v4 preserves the executed comparison and its BS64 OOM.
--memory-mode bounded explicitly selects the unvalidated memory experiment;
qualification runs again for that mode. Historical v4 evidence never transfers.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
import time
import traceback

from .native_fifo import NativeRequest, run_fifo


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _requests(rows):
    return tuple(NativeRequest(r.rid, tuple(r.input_ids), r.seed, r.max_new_tokens) for r in rows)


def _progress():
    last = 0.0

    def report(row):
        nonlocal last
        now = time.monotonic()
        if now - last >= 10 or row["completed"] == row["total"]:
            print(json.dumps(row), flush=True)
            last = now
    return report


def qualify(runner, tokenizer, out, *, memory_mode="v4"):
    from bdlm_serving.runtime.diffusiongemma import observe
    from .native_request import generate_native, verify_native_runtime
    from .native_sglang import NativeSGLangBackend
    import torch

    model = runner.model.hf_model
    verify_native_runtime(model)
    texts = ["Answer with one word. What is the capital of France?",
             "Answer with one word. What is the opposite of hot?"]
    requests = tuple(NativeRequest(
        f"native-qualify-{i}", tuple(tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
            return_dict=False)),
        20261206 + i, 256) for i, text in enumerate(texts))
    from .native_acceptance import M2T_BOUNDARY, observe_acceptance
    reference = []
    for request in requests:
        counts = []
        with observe_acceptance(model, lambda kw, count: counts.append(count)):
            result = generate_native(model, request, torch=torch,
                                     special_ids=tokenizer.all_special_ids, observer=observe)
        if len(counts) != result.decoder_forwards:
            raise RuntimeError("native oracle acceptance and forward counts disagree")
        reference.append(replace(result, decoder_m2t=sum(counts)))
    # Isolate coroutine wiring and per-request RNG from attention numerics.
    control = NativeSGLangBackend(runner, max_active=2,
        span=max(len(r.input_ids) + r.max_new_tokens for r in requests),
        special_ids=tokenizer.all_special_ids, qualification_leaf=True, memory_mode=memory_mode)
    try:
        control_report = run_fifo(requests, control, max_active=2)
    finally:
        control.close()
    control_exact = all(
        asdict(expected) == actual for expected, actual in zip(reference, control_report["results"]))
    if not control_exact:
        evidence = dict(status="wiring_or_rng_difference", implementation_qualified=False,
                        memory_mode=memory_mode,
                        reference=[asdict(r) for r in reference], native_leaf_control=control_report)
        save(out / "qualification.json", evidence)
        return evidence
    backend = NativeSGLangBackend(runner, max_active=2,
                                 span=max(len(r.input_ids) + r.max_new_tokens for r in requests),
                                 special_ids=tokenizer.all_special_ids, audit_logits=True,
                                 memory_mode=memory_mode)
    try:
        report = run_fifo(requests, backend, max_active=2)
        comparisons = []
        for expected, actual in zip(reference, report["results"]):
            eos = tuple(model.generation_config.eos_token_id)
            comparisons.append(dict(
                rid=expected.rid, output_ids_exact=list(expected.output_ids) == actual["output_ids"]
                if isinstance(actual["output_ids"], list) else expected.output_ids == actual["output_ids"],
                stop_exact=expected.stop == actual["stop"],
                content_ids_exact=tuple(expected.output_ids[:-1] if expected.output_ids[-1] in eos
                                        else expected.output_ids) == tuple(
                    actual["output_ids"][:-1] if actual["output_ids"][-1] in eos else actual["output_ids"]),
                native_terminal_id=expected.output_ids[-1], srt_terminal_id=actual["output_ids"][-1],
                native_decoder_f=expected.decoder_forwards, srt_decoder_f=actual["decoder_forwards"]))
        exact = all(x["output_ids_exact"] and x["stop_exact"] and
                    x["native_decoder_f"] == x["srt_decoder_f"] for x in comparisons)
        semantics = all(x["content_ids_exact"] and x["stop_exact"] for x in comparisons)
        evidence = dict(status="qualified_exact" if exact else (
                            "qualified_numerical_difference" if semantics else "content_difference"),
                        implementation_qualified=True,
                        memory_mode=memory_mode,
                        performance_qualified=semantics, numerical_exact=exact,
                        native_leaf_control_exact=control_exact,
                        native_leaf_control=control_report, paired_logits=backend.logit_audit,
                        m2t_boundary=M2T_BOUNDARY,
                        scope="two short requests, full B256, native generate sampling/stop, TP1 eager",
                        reference=[asdict(r) for r in reference], comparisons=comparisons,
                        fifo=report, waves=backend.wave_records)
        save(out / "qualification.json", evidence)
        return evidence
    finally:
        backend.close()


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(2, 4, 8, 16, 32, 64), default=64)
    parser.add_argument("--mode", choices=("qualify", "fifo"), default="qualify")
    parser.add_argument("--measure-count", type=int, default=2048)
    parser.add_argument("--warmup-count", type=int, default=256)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--memory-mode", choices=("v4", "bounded"), default="v4",
                        help="v4: original comparison; bounded: unvalidated memory experiment")
    parser.add_argument("--sliding", choices=("flashinfer_fa2", "sglang_triton", "sgl_fa3"),
                        default="flashinfer_fa2")
    return parser


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    if not args.pilot and (args.measure_count != 2048 or args.warmup_count != max(256, 2 * args.batch_size)):
        parser.error("nonstandard FIFO counts require --pilot")
    if min(args.measure_count, args.warmup_count) < 1:
        parser.error("request counts must be positive")
    if args.mode == "fifo" and args.corpus is None:
        parser.error("--corpus is required for finite FIFO")
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "integrations.sglang"
    sys.path.insert(0, str(args.sglang_checkout / "python"))
    import torch
    from transformers import AutoProcessor
    from integrations.sglang.gemma_runner import open_gemma_runner
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute

    stage = "model_load"
    try:
        processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
        with open_gemma_runner(args.checkpoint, route=GemmaAttentionRoute(args.sliding, "sglang_triton")) as runner:
            if args.mode == "qualify":
                stage = "qualification"
                evidence = qualify(runner, processor.tokenizer, args.out, memory_mode=args.memory_mode)
                print(json.dumps(dict(status=evidence["status"], out=str(args.out))), flush=True)
                return 0 if evidence.get("performance_qualified", False) else 4
            stage = "qualification"
            evidence = qualify(runner, processor.tokenizer, args.out, memory_mode=args.memory_mode)
            if not evidence.get("performance_qualified", False):
                raise RuntimeError("native/SRT implementation or content qualification failed; FIFO not started")
            print("native/SRT short-request qualification passed", flush=True)
            from .fifo_contract import build_fifo_contract, load_extension90_snapshot
            from .native_sglang import NativeSGLangBackend

            tasks, corpus_sha = load_extension90_snapshot(args.corpus)
            contract = build_fifo_contract(tasks, processor.tokenizer, batch_size=args.batch_size,
                                           corpus_manifest_sha256=corpus_sha)
            save(args.out / "contract.json", contract.to_dict() | {"contract_sha256": contract.contract_sha256})
            warmup = _requests(contract.warmup_requests[:args.warmup_count])
            measured = _requests(contract.measurement_requests[:args.measure_count])
            span = max(len(r.input_ids) + r.max_new_tokens for r in (*warmup, *measured))
            backend = NativeSGLangBackend(runner, max_active=args.batch_size, span=span,
                                         special_ids=processor.tokenizer.all_special_ids,
                                         memory_mode=args.memory_mode)
            try:
                stage = "warmup"
                print(f"native SRT warmup: BS{args.batch_size}, {len(warmup)} requests", flush=True)
                warmed = run_fifo(warmup, backend, max_active=args.batch_size, progress=_progress())
                save(args.out / "warmup.json", warmed)
                warmup_waves = list(backend.wave_records)
                backend.wave_records.clear()
                # Fresh RIDs and caches. Retain only a loaded model and private slab storage.
                stage = "measurement"
                print(f"native SRT measurement: {len(measured)} requests", flush=True)
                report = run_fifo(measured, backend, max_active=args.batch_size, progress=_progress())
                actual_full = report["decoder_occupancy_histogram"].get(args.batch_size, 0)
                report["backend"]["bs64_qualified"] = args.batch_size == 64 and actual_full > 0
                report.update(
                    status="pilot_complete" if args.pilot else "complete",
                    contract_sha256=contract.contract_sha256,
                    measurement_input_sha256=contract.measurement_input_sha256,
                    warmup_input_sha256=contract.warmup_input_sha256,
                    formal_finite_fifo=not args.pilot, full_occupancy_decoder_waves=actual_full,
                    memory_mode=args.memory_mode,
                    m2t_comparison_eligible=report["decoder_m2t"] is not None,
                    native_sampler="upstream entropy-bound multinomial; observed native accept-mask transitions")
                save(args.out / "result.json", report)
                save(args.out / "waves.json", dict(warmup=warmup_waves, measurement=backend.wave_records))
                print(json.dumps({k: report[k] for k in (
                    "status", "completed_requests", "wall_seconds", "committed_tokens_per_second",
                    "decoder_forwards", "decoder_occupancy_histogram")}), flush=True)
            finally:
                backend.close()
    except Exception as exc:
        oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()
        failure = dict(status="oom_excluded" if oom else "failed", stage=stage,
                       memory_mode=args.memory_mode,
                       performance_metrics=None, error=repr(exc), traceback=traceback.format_exc())
        save(args.out / "failure.json", failure)
        print(json.dumps(dict(status=failure["status"], stage=stage, error=str(exc))), flush=True)
        return 3 if oom else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
