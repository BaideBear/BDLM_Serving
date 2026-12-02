"""Run two real LLaDA 2.1 requests to EOS or token cap on a guarded H800."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from tools import mixedq_llada_runner as loader

PROMPTS = (
    "Answer with exactly one word and no punctuation. What is the capital of France?",
    "Give a short answer without explanation. For example, the answer to "
    "'What is the opposite of hot?' is 'cold'. What is the opposite of up?",
)
MASK_ID = 156895  # LLaDA2.1 checkpoint generate() default.
TRACE_KEYS = ("prefill_waves", "decoder_waves", "requests")


def _compare_requests(runner, run_arm, report, names, repeats):
    import torch

    audits = report["audited_arms"] = {}
    samples = report["timed_cohorts"] = []
    report["timing_scope"] = (
        "Synchronized wall time for two requests from admission through pool reclaim, "
        "including prefill, sampling, transport and driver checks; excludes model load, "
        "tokenization and per-layer KV audit. Not server latency."
    )
    for name in names:
        audits[name] = {}
        run_arm(audits[name], name, True)
    report["audit_comparison"] = {
        key: audits[names[0]][key] == audits[names[1]][key] for key in TRACE_KEYS
    }
    # Discard one untimed warmup per arm; alternate order within pairs thereafter.
    for i in range(repeats + 1):
        order = names if i % 2 else names[::-1]
        for name in order:
            arm = {}
            torch.cuda.synchronize(runner.device)
            start = perf_counter()
            run_arm(arm, name, False)
            torch.cuda.synchronize(runner.device)
            ms = 1000 * (perf_counter() - start)
            equal = all(arm[k] == audits[name][k] for k in TRACE_KEYS)
            if not equal:
                report["unexpected_trace"] = {"arm": name, "round": i, "receipt": arm}
                raise RuntimeError("Unaudited cohort changed from this backend's audited trajectory")
            if i:
                samples.append(dict(round=i, backend=name, ms=ms))
    report["median_ms"] = {name: median(x["ms"] for x in samples if x["backend"] == name)
                           for name in names}


def _exercise(args, config, expected_import, report):
    from bdlm_serving.runtime.mixedq_request import RequestSpec

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False,
    )
    eos = tokenizer.eos_token_id
    if eos != config["pad_token_id"] or eos != 156892:
        raise RuntimeError("Tokenizer EOS does not match the LLaDA2.1 checkpoint")
    specs = []
    for i, (text, q) in enumerate(zip(args.prompts, args.q), start=1):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True, add_generation_prompt=True,
        )
        specs.append(RequestSpec(f"request-{i}", tuple(ids), q, args.max_new_tokens))
    report.update(
        attention_backend=args.backend if not args.compare_backend else "paired",
        eos_ids=[eos], mask_id=MASK_ID,
        tokenizer_sha256={
            name: hashlib.file_digest((args.checkpoint / name).open("rb"), "sha256").hexdigest()
            for name in ("tokenizer.json", "tokenizer_config.json")
        },
    )

    def exercise_loaded(runner, runner_config, receipt, bind):
        from bdlm_serving.runtime.mixedq_request_srt import run_requests

        def run_arm(arm, name, audit):
            run_requests(runner, runner_config, bind, specs, MASK_ID, [eos], arm,
                         schedule_transport=args.schedule_transport, backend=name, audit_kv=audit)
            mixed_waves = sum(len({x["actual_q"] for x in wave}) > 1 for wave in arm["decoder_waves"])
            if not mixed_waves:
                raise RuntimeError("The requests never shared a physical decoder wave with unequal Q")
            arm["mixed_actual_q_waves"] = mixed_waves

        if args.compare_backend:
            _compare_requests(runner, run_arm, receipt, (args.backend, args.compare_backend),
                              args.repeats)
            arms = receipt["audited_arms"].values()
        else:
            run_arm(receipt, args.backend, True)
            arms = [receipt]
        for arm in arms:
            for spec, text in zip(specs, args.prompts):
                result = arm["requests"][spec.request_id]
                result["prompt"] = text
                result["output_text"] = tokenizer.decode(result["output_ids"], skip_special_tokens=True)

    loader.run(
        args, config, report, expected_import, exercise_loaded=exercise_loaded,
        max_tokens=max(512, sum(len(s.prompt_ids) + s.max_new_tokens for s in specs)),
        max_requests=len(specs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="fresh JSON receipt")
    parser.add_argument("--prompts", nargs=2, default=PROMPTS)
    parser.add_argument("--q", nargs=2, type=int, choices=(4, 8, 16, 32), default=(8, 16))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--schedule-transport", action="store_true",
                        help="transport every decoder wave via real SGLang worker batch metadata")
    parser.add_argument("--backend", choices=loader.BACKENDS, default="sglang_triton")
    parser.add_argument("--compare-backend", choices=loader.BACKENDS)
    parser.add_argument("--repeats", type=int, default=10, help="even number of timed pairs")
    args = parser.parse_args()
    if args.compare_backend and (args.compare_backend == args.backend or
                                 args.repeats < 2 or args.repeats % 2):
        parser.error("paired comparison requires different backends and an even >=2 repeat count")
    if args.q[0] == args.q[1] or args.max_new_tokens < 1:
        parser.error("provide distinct Q offers and a positive generation cap")
    args.benchmark = False
    args.checkpoint = args.checkpoint.resolve()
    report = {"mode": "llada21_fixed_head_request_to_stop", "status": "running"}
    with args.out.open("x") as out:
        try:
            config, metadata = loader.check_checkpoint(
                args.checkpoint, loader.ROOT / "benchmarks/checkpoints/llada21.json",
            )
            report.update(metadata)
            expected_import = loader.check_checkout(args.sglang_checkout.resolve(),
                                                    require_transport=args.schedule_transport)
            _exercise(args, config, expected_import, report)
            report["status"] = "pass"
        except Exception as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print(f"{report['status']}: request receipt written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
