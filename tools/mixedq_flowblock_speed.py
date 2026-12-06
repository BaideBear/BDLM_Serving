"""Run the pinned, unmodified FlowBlock evaluator on the serving FIFO."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter

from bdlm_serving.runtime.mixedq_timedb import fingerprint
from tools.mixedq_scheduler32 import CAP, workload

UPSTREAM = "8f730a2173140792a4324736efdcba27a2bdee75"


def upstream_module(source):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != UPSTREAM or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("FlowBlock must be a clean checkout at the registered pin")
    sys.path[:0] = [str(source/"dInfer/evaluations"), str(source/"dInfer/python")]
    import eval_dinfer_sglang as upstream

    if Path(upstream.__file__).resolve() != source/"dInfer/evaluations/eval_dinfer_sglang.py":
        raise RuntimeError("imported a different FlowBlock evaluator")
    if upstream.FlowBlockJointDiffusionLLM is None:
        raise RuntimeError("native FlowBlock Joint decoder unavailable")
    return upstream


def run(source, upstream, checkpoint, corpus, batch, count, out, seed):
    import torch
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise ValueError("use one guarded GPU")
    expected_uuid = os.environ.get("FLOWBLOCK_GPU_UUID")
    if expected_uuid:
        visible_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if visible_uuid.lower().removeprefix("gpu-") != expected_uuid.lower().removeprefix("gpu-"):
            raise RuntimeError(f"numeric CUDA selector resolved to {visible_uuid}, expected {expected_uuid}")
    prompts, _ = workload(corpus, checkpoint, seed, "extension90")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    warm = max(256, 2*batch)
    inputs = [ids for length in (warm, count) for _, ids in
              (prompts[i % len(prompts)] for i in range(length))]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    out.mkdir()
    args = upstream.EvalConfig(
        model_name=str(checkpoint), batch_size=batch, gen_len=CAP, block_length=32,
        threshold=.9, max_post_edit_steps=16, cache="prefix", use_bd=True,
        model_type="llada2", parallel_decoding="joint_threshold", phase1_enable=True,
        phase1_window_size=2, phase1_spawn_signal="acceptance_ratio", phase1_spawn_threshold=.8,
        phase1_joint_batch_mode="async_packed", phase1_record_blocks=False,
        save_path=str(out/"upstream.jsonl"), speed_path=str(out/"upstream-speed.txt"),
        master_port=port,
    )
    args.all_input_ids = [torch.tensor([ids], dtype=torch.long) for ids in inputs]
    args.padded_gen_lens = [CAP]*len(inputs)
    batches = []
    clocks = {}
    native_trange = upstream.trange

    def timed_trange(*values, **options):
        if values != (0, len(inputs), batch):
            return native_trange(*values, **options)

        def measured():
            torch.cuda.synchronize()
            clocks["start"] = perf_counter()
            for i in range(*values):
                if i == warm:
                    torch.cuda.synchronize()
                    clocks["measurement"] = perf_counter()
                start = perf_counter()
                yield i
                torch.cuda.synchronize()
                if i >= warm:
                    batches.append(dict(offset=i-warm, n=min(batch, len(inputs)-i),
                                        wall_seconds=perf_counter()-start))
            clocks["finish"] = perf_counter()

        return measured()

    # Only observe the outer evaluation loop; the upstream generation path is untouched.
    upstream.trange = timed_trange
    try:
        os.chdir(source)
        upstream.set_seed(seed)
        upstream.run_benchmark(1, 0, 0, tokenizer, args)
    finally:
        upstream.trange = native_trange
    if len(batches) != count//batch or sum(b["n"] for b in batches) != count:
        raise RuntimeError("native evaluator did not execute the full static measurement")
    with (out/"upstream.jsonl").open() as f:
        lengths = [int(json.loads(line)["generated_length"]) for line in f]
    if len(lengths) != len(inputs) or min(lengths[warm:]) < 0:
        raise RuntimeError("invalid upstream request ledger")
    wall = clocks["finish"]-clocks["measurement"]
    measured_lengths = lengths[warm:]
    summary = dict(status="complete", method="FlowBlock W2 (static batch)", upstream=UPSTREAM,
                   model="llada21-mini", batch_size=batch, request_count=count, seed=seed,
                   queue_sha256=fingerprint(prompts), warmup_requests=warm,
                   warmup_seconds=clocks["measurement"]-clocks["start"],
                   wall_seconds=wall, requests_per_s=count/wall,
                   native_generated_tokens=sum(measured_lengths),
                   native_lengths_over_cap=sum(n > CAP for n in measured_lengths),
                   capped_output_tokens=sum(min(n, CAP) for n in measured_lengths),
                   capped_output_tokens_per_s=sum(min(n, CAP) for n in measured_lengths)/wall,
                   batches=batches)
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, choices=(16, 32, 64, 128, 256))
    parser.add_argument("--request-count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if not args.check and (not all((args.checkpoint, args.corpus, args.out, args.batch_size))
                           or args.request_count < 2*args.batch_size
                           or args.request_count % args.batch_size):
        parser.error("a complete static run needs full batches, checkpoint, corpus and output")
    upstream = upstream_module(source)
    if not args.check:
        run(source, upstream, args.checkpoint.resolve(strict=True), args.corpus.resolve(strict=True),
            args.batch_size, args.request_count, args.out.resolve(), args.seed)


if __name__ == "__main__":
    main()
