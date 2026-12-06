"""Measure a finite request FIFO using the native SGLang AR engine."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import perf_counter

from bdlm_serving.evaluation.response_extension import load_tasks
from bdlm_serving.runtime.mixedq_timedb import fingerprint


def generate(engine, prompts, size, prefix):
    ids = [f"{prefix}-{i:04d}" for i in range(size)]
    inputs = [prompts[i % len(prompts)][1] for i in range(size)]
    start = perf_counter()
    outputs = engine.generate(input_ids=inputs, rid=ids, sampling_params={
        "temperature": 0, "max_new_tokens": 512, "ignore_eos": False,
    })
    duration = perf_counter()-start
    if len(outputs) != size or {o["meta_info"]["id"] for o in outputs} != set(ids):
        raise RuntimeError("SGLang did not complete the exact request roster")
    completions = []
    for output in outputs:
        info = output["meta_info"]
        reason = info["finish_reason"]["type"]
        length = int(info["completion_tokens"])
        if reason not in {"stop", "length"} or not 0 <= length <= 512:
            raise RuntimeError(f"unexpected termination: {reason}, {length}")
        completions.append((info["id"], length, reason))
    return duration, completions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, choices=(16, 32, 64, 128, 256), required=True)
    p.add_argument("--request-count", type=int, default=2048)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--decode-log-interval", type=int, default=40)
    args = p.parse_args()
    if args.request_count < 2*args.batch_size or args.decode_log_interval < 1:
        p.error("need at least two batches, and a positive decode log interval")

    import torch
    import sglang
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("use one guarded GPU")
    tasks = list(load_tasks(args.corpus, "extension90").values())
    Random(args.seed).shuffle(tasks)
    texts = [(t["index"], t["prompt"]) for t in tasks]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    prompts = [(i, tokenizer(s, add_special_tokens=True)["input_ids"]) for i, s in texts]
    args.out.mkdir()
    engine = sglang.Engine(
        model_path=str(args.checkpoint.resolve()), tp_size=1, dtype="bfloat16",
        max_running_requests=args.batch_size, disable_radix_cache=True,
        random_seed=args.seed, decode_log_interval=args.decode_log_interval, log_level="info",
    )
    try:
        warm_count = max(256, 2*args.batch_size)
        print("AR_BEGIN_WARMUP", flush=True)
        warm, _ = generate(engine, prompts, warm_count, "ar-warm")
        print("AR_BEGIN_MEASUREMENT", flush=True)
        wall, completed = generate(engine, prompts, args.request_count, "ar-measure")
        print("AR_END_MEASUREMENT", flush=True)
    finally:
        engine.shutdown()

    lengths = [n for _, n, _ in completed]
    result = dict(
        status="complete", method="SGLang AR", checkpoint=str(args.checkpoint.resolve()),
        tokenizer=type(tokenizer).__name__, sglang=sglang.__version__,
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        batch_size=args.batch_size, request_count=args.request_count, seed=args.seed,
        warmup_requests=warm_count, warmup_seconds=warm, wall_seconds=wall,
        requests_per_s=args.request_count/wall, generated_tokens=sum(lengths),
        generated_tokens_per_s=sum(lengths)/wall, stop_reasons=Counter(r for _, _, r in completed),
        output_length_hist=Counter(lengths), prompt_tokens_min=min(len(ids) for _, ids in prompts),
        prompt_tokens_max=max(len(ids) for _, ids in prompts), prompt_text_sha256=fingerprint(texts),
        prompt_id_sha256=fingerprint(prompts), decode_log_interval=args.decode_log_interval,
        prompt_format="registered raw user text with native tokenizer special tokens",
        decoding="greedy, eos enabled, cap 512, no speculative decoding",
    )
    with (args.out/"summary.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
