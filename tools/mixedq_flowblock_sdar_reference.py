"""Time the pinned FlowBlock controller on the SDAR Transformers bridge."""

import argparse
import functools
import json
import os
from pathlib import Path
from time import perf_counter
from typing import TypedDict
from unittest.mock import patch

import torch

from bdlm_serving.methods.flowblock.control import FlowBlockControl, TailCache
from bdlm_serving.methods.flowblock.profiles import WINDOW, profile_for
from bdlm_serving.runtime.audited_batch import AuditedBatcher
from bdlm_serving.runtime.batch import ModelFacade
from bdlm_serving.upstream import control_directory
from release.sdar_gsm.workload import CAP, _tokenize, load_workload


class TimedBatcher(AuditedBatcher):
    def __init__(self, model, batch_size, prefill_batch_size):
        super().__init__(model, "sdar", batch_size)
        self.prefill_batch_size = prefill_batch_size
        self.decode_intervals = []

    def execute(self, jobs):
        native_forward = self.model.forward
        if not isinstance(jobs[0]["execution_cache"], TailCache):
            for start in range(0, len(jobs), self.prefill_batch_size):
                super().execute(jobs[start:start + self.prefill_batch_size])
            return

        def timed_forward(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = native_forward(*args, **kwargs)
            end.record()
            self.decode_intervals.append((start, end))
            return result

        with patch.object(self.model, "forward", timed_forward):
            return super().execute(jobs)


def run(args):
    import transformers.utils as transformers_utils
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bdlm_serving.runtime.sdar_numerics import configure_sdar_rmsnorm

    if not hasattr(transformers_utils, "LossKwargs"):
        class LossKwargs(TypedDict, total=False):
            num_items_in_batch: int

        transformers_utils.LossKwargs = LossKwargs
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one guarded device")
    configure_sdar_rmsnorm(4)
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa").eval().to("cuda")
    mask_id = tokenizer.convert_tokens_to_ids("<|MASK|>")
    eos_ids = json.loads((args.checkpoint / "generation_config.json").read_text())["eos_token_id"]
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop = set(eos_ids)
    special = set(tokenizer.all_special_ids) | {mask_id} | stop
    workload = load_workload(args.corpus)
    selected = workload.samples[:args.request_count]
    if len(selected) != args.request_count:
        raise ValueError("the frozen manifest does not contain enough requests")
    prepared = [(row, torch.tensor([_tokenize(tokenizer, row.prompt)[0]], device="cuda"))
                for row in selected]
    # Preserve the registered SDAR checkpoint settings and original W=2 admission.
    profile = profile_for("sdar")
    config = {"confidence_threshold": profile.confidence, "editing_threshold": profile.edit,
              "max_post_steps": profile.post_edit}
    prefill_batch_size = int(os.environ.get("FLOWBLOCK_SDAR_PREFILL_BATCH_SIZE", args.batch_size))
    if not 1 <= prefill_batch_size <= args.batch_size:
        raise ValueError("SDAR prefill batch size must be between one and the cohort size")
    driver = TimedBatcher(model, args.batch_size, prefill_batch_size)
    args.out.mkdir()

    def one(row, ids):
        facade = ModelFacade(driver, row.task_id, row.seed)
        original = FlowBlockControl(facade, WINDOW, mask_id, eos_ids[0], config,
                                    ignore_prompt_eos=True, spawn_threshold=profile.spawn)
        raw, _, provenance = original.run(ids, CAP)
        result = raw[0, ids.shape[1]:ids.shape[1]+CAP].tolist()
        eos_at = next((index for index, token in enumerate(result) if token in stop), None)
        if eos_at is not None:
            result = result[:eos_at]
        receipt = dict(task_id=row.task_id, prompt_tokens=ids.shape[1],
                       delivered_tokens=sum(token not in special for token in result),
                       remaining_masks=result.count(mask_id), eos=eos_at is not None)
        return receipt, provenance["provenance"], result if args.quality_output else None

    completed = []
    try:
        torch.cuda.synchronize()
        start = perf_counter()
        for first in range(0, len(prepared), args.batch_size):
            cohort = prepared[first:first+args.batch_size]
            completed.extend(driver.run([functools.partial(one, row, ids) for row, ids in cohort]))
            print(f"completed {len(completed)}/{len(prepared)}", flush=True)
        torch.cuda.synchronize()
        wall = perf_counter() - start
        decode = sum(start.elapsed_time(end) for start, end in driver.decode_intervals) / 1000
    finally:
        driver.close()
    receipts = [receipt for receipt, _, _ in completed]
    tokens = sum(row["delivered_tokens"] for row in receipts)
    if not decode:
        raise RuntimeError("the SDAR run contained no measured decode forwards")
    result = dict(status="complete", model="sdar", method="FlowBlock W2 control + SDAR bridge",
                  scheduling="static cohorts", batch_size=args.batch_size, request_count=len(receipts),
                  prefill_batch_size=prefill_batch_size,
                  warmup_requests=0, max_new_tokens=CAP, corpus_sha256=workload.payload_sha256,
                  wall_seconds=wall, decode_cuda_seconds=decode,
                  requests_per_s=len(receipts)/wall, delivered_tokens=tokens,
                  global_output_tokens_per_s=tokens/wall, decode_cuda_output_tokens_per_s=tokens/decode,
                  decode_forward_batches=len(driver.decode_intervals),
                  controller=completed[0][1], decoder=config, requests=receipts)
    if args.quality_output:
        with (args.out / "first-pass.jsonl").open("x") as handle:
            for receipt, _, token_ids in completed:
                completion = tokenizer.decode(token_ids, skip_special_tokens=True)
                handle.write(json.dumps(dict(task_id=receipt["task_id"], completion=completion),
                                        ensure_ascii=False) + "\n")
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--request-count", type=int, default=32)
    parser.add_argument("--quality-output", action="store_true")
    args = parser.parse_args()
    control_directory("FlowBlock")
    if args.check:
        return
    if (not all((args.checkpoint, args.corpus, args.out, args.batch_size)) or
            args.batch_size < 1 or args.request_count < 1 or
            (not args.quality_output and args.request_count % args.batch_size)):
        parser.error("provide paths and a request count covering complete batches")
    run(args)


if __name__ == "__main__":
    main()
