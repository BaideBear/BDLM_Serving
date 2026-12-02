"""Run two real LLaDA 2.1 requests to EOS or token cap on guarded H800 Triton."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from tools import mixedq_llada_runner as loader

PROMPTS = (
    "Answer with exactly one word and no punctuation. What is the capital of France?",
    "Give a short answer without explanation. For example, the answer to "
    "'What is the opposite of hot?' is 'cold'. What is the opposite of up?",
)
MASK_ID = 156895  # LLaDA2.1 checkpoint generate() default.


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
        attention_backend="sglang_triton", eos_ids=[eos], mask_id=MASK_ID,
        tokenizer_sha256={
            name: hashlib.file_digest((args.checkpoint / name).open("rb"), "sha256").hexdigest()
            for name in ("tokenizer.json", "tokenizer_config.json")
        },
    )

    def exercise_loaded(runner, runner_config, receipt, bind):
        from bdlm_serving.runtime.mixedq_request_srt import run_requests

        run_requests(runner, runner_config, bind, specs, MASK_ID, [eos], receipt,
                     schedule_transport=args.schedule_transport)
        mixed_waves = sum(
            len({item["actual_q"] for item in wave}) > 1 for wave in receipt["decoder_waves"]
        )
        if not mixed_waves:
            raise RuntimeError("The requests never shared a physical decoder wave with unequal Q")
        receipt["mixed_actual_q_waves"] = mixed_waves
        for spec, text in zip(specs, args.prompts):
            result = receipt["requests"][spec.request_id]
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
    args = parser.parse_args()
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
