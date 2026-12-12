"""FlowBlock W=2 serving over the audited SGLang block-causal KV transport."""

import argparse
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch

from bdlm_serving.methods.flowblock.control import SOURCE_COMMIT
from bdlm_serving.methods.flowblock.profiles import WINDOW, profile_for
from bdlm_serving.methods.flowblock.w2 import B, Request, SlotUpdates
from bdlm_serving.runtime.mixedq_plan import MixedQReceipt
from bdlm_serving.runtime.mixedq_request_srt import _Driver
from release.benchmark_queue import measurement_rows, quality_speed_queue, resident_kv_bound
from release.llada_gsm.workload import load_llada_tokenizer
from release.sdar_gsm.runner_common import write_json, write_jsonl
from release.sdar_gsm.workload import BATCHES, CAP, _tokenize, load_workload
from tools import mixedq_llada_runner as srt

fifo = import_module("experiments.gemma-serving.native_fifo")


class FlowBlockBackend:
    def __init__(self, runner, config, bind, model, batch, mask_id, eos_ids, special_ids, profile):
        self.runner = runner
        self.model = model
        self.profile = profile
        self.max_active = batch
        self.mask_id, self.eos_ids, self.special_ids = mask_id, eos_ids, special_ids
        direct_slot_views = model == "sdar" and batch == 256
        self.identity = dict(backend="flowblock_sglang", window=WINDOW, block_size=B,
                             physical_blocks_per_request=WINDOW, model=model,
                             upstream=SOURCE_COMMIT, profile=asdict(profile),
                             sdar_direct_slot_views=direct_slot_views)
        self.intervals = []
        self.logical_two_block_participations = 0
        peak_rows = batch * WINDOW * B
        self.driver = _Driver(
            runner, config, bind, {}, frozen=True, audit_kv=False,
            backend="flashinfer_fa2", prefill_backend="sglang_triton",
            prefill_kv_only=model == "llada", prefill_max_requests=16,
            reuse_committed_residents=True, use_committed_prefix=True,
            setwise_slot_checks=True, reuse_read_prefix=True, sealed_active_window=True,
            reduce_logit_extrema=True, decoder_forward=self._decode_forward,
            decoder_max_query_rows=peak_rows if peak_rows > MixedQReceipt.max_query_rows else None)
        self.update_slots = SlotUpdates(model, mask_id, profile=profile, direct_slot_views=direct_slot_views)
        self.t2t_by_id = {}

    def _decode_forward(self, batch):
        if batch.extend_seq_lens_cpu != [WINDOW * B] * batch.batch_size:
            raise RuntimeError("FlowBlock decode must physically execute two full blocks per request")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = self.runner.forward(batch)
        end.record()
        self.intervals.append((start, end))
        return result

    def synchronize(self):
        torch.cuda.synchronize(self.runner.device)

    def open(self, request):
        return self.driver.admit(Request(request, self.mask_id, self.eos_ids,
                                         self.special_ids, self.model, self.runner.device,
                                         profile=self.profile))

    def release(self, live):
        self.driver.release(live)
        for index, candidate in enumerate(self.driver.live):
            if candidate is live:
                del self.driver.live[index]
                break

    def advance(self, active):
        self.driver.prefill()
        states = [live.state for live in active]
        calls = [state.select() for state in states]
        selected = [(live, call, call.end) for live, call in zip(active, calls, strict=True)]
        jobs = [(live, call.rows, end, live.state.head) for live, call, end in selected]
        self.driver.reserve_wave(jobs)
        logits, _ = self.driver.forward(jobs, selected=selected, direct_decoder=True)
        self.logical_two_block_participations += sum(len(call.sampled) == WINDOW * B for call in calls)
        paid_updates = self.update_slots(states, calls, logits)
        completed = []
        m2t = 0
        for state, call, updates in zip(states, calls, paid_updates, strict=True):
            m2t += state.settle(call, updates)
            if state.stop_reason:
                tokens, stop = state.output()
                rid = state.spec.request_id
                self.t2t_by_id[rid] = state.t2t
                completed.append(fifo.NativeResult(
                    rid=rid, output_ids=tokens, committed_tokens=sum(t not in self.special_ids for t in tokens),
                    stop=stop, decoder_forwards=state.forwards, decoder_q=state.decoder_q,
                    decoder_m2t=state.m2t, generation_encoder_forwards=0, generation_encoder_q=0,
                    prefill_q=state.prefill_end))
        return fifo.NativeWave(tuple(completed), sum(len(call.rows) for call in calls), (len(active),), m2t)


def prepare(args):
    import json
    from transformers import AutoTokenizer

    workload = load_workload(args.corpus)
    if args.model == "llada":
        tokenizer = load_llada_tokenizer(args.checkpoint)
        mask, eos = tokenizer.convert_tokens_to_ids("<|mask|>"), (tokenizer.eos_token_id,)
        model_identity = (srt.ARCH, "sglang.srt.models.llada2")

        def encode(prompt):
            return tuple(map(int, tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)))
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.checkpoint, local_files_only=True, trust_remote_code=True)
        mask = tokenizer.convert_tokens_to_ids("<|MASK|>")
        eos = tuple(json.loads((args.checkpoint / "generation_config.json").read_text())["eos_token_id"])
        model_identity = ("SDARForCausalLM", "mixedq_sdar_models.sdar")

        def encode(prompt):
            return _tokenize(tokenizer, prompt)[0]

    if quality_speed_queue():
        unique = [fifo.NativeRequest(row.task_id, encode(row.prompt), row.seed, CAP)
                  for row in workload.samples]
        requests = []
        for ordinal, index, first_pass in measurement_rows(len(unique), args.batch_size):
            row = unique[index]
            requests.append(row if first_pass else replace(row, rid=f"repeat/{ordinal}/{row.rid}"))
    else:
        count = args.request_count or (256 if args.batch_size < 16 else 1024)
        samples = workload.samples[:count]
        if len(samples) != count or count < args.batch_size:
            raise ValueError("The manifest must cover the entire measurement cohort")
        requests = [fifo.NativeRequest(row.task_id, encode(row.prompt), row.seed, CAP) for row in samples]
    special = frozenset(tokenizer.all_special_ids) | {mask} | set(eos)
    return workload, tokenizer, requests, mask, eos, special, model_identity


def run(args, expected_import):
    import json

    workload, tokenizer, requests, mask, eos, special, model_identity = prepare(args)
    config = json.loads((args.checkpoint / "config.json").read_text())
    profile = profile_for(args.model)
    required = resident_kv_bound((len(row.input_ids) for row in requests),
                                 args.batch_size, CAP + (WINDOW - 1) * B, alignment=B)
    pool_size = args.max_total_tokens or max(4096, required)
    args.out.mkdir()
    receipt = dict(status="starting", model=args.model, batch_size=args.batch_size,
                   batch_queue_count=len(requests), corpus_sha256=workload.payload_sha256,
                   warmup_requests=args.warmup_count, max_new_tokens=CAP,
                   mem_fraction_static=args.mem_fraction_static)
    write_json(args.out / "start.json", receipt)

    def exercise(runner, cfg, report, bind):
        backend = FlowBlockBackend(runner, cfg, bind, args.model, args.batch_size,
                                   mask, eos, special, profile)
        starting = backend.driver.available()
        if args.warmup_count:
            warmup = [
                replace(requests[i % len(requests)], rid=f"warmup/{i}")
                for i in range(args.warmup_count)
            ]
            warm = fifo.run_fifo(warmup, backend, max_active=args.batch_size,
                                 prefill_block=B, prefill_min_block=True)
            if backend.driver.live or backend.driver.available() != starting:
                raise RuntimeError("FlowBlock warmup left outstanding SGLang KV leases")
            receipt["warmup_wall_seconds"] = warm["wall_seconds"]
            del warm
            backend.intervals.clear()
            backend.t2t_by_id.clear()
            backend.logical_two_block_participations = 0
        print(f"start FIFO {args.model} BS{args.batch_size} n={len(requests)} slots={starting}", flush=True)

        def progress(info):
            if info["decoder_forwards"] % 100 == 0:
                print(info, flush=True)

        result = fifo.run_fifo(requests, backend, max_active=args.batch_size, progress=progress,
                               prefill_block=B, prefill_min_block=True)
        if backend.driver.live or backend.driver.available() != starting:
            raise RuntimeError("FlowBlock FIFO left outstanding SGLang KV leases")
        decode_ms = sum(a.elapsed_time(b) for a, b in backend.intervals)
        if len(backend.intervals) != result["decoder_forwards"] or decode_ms <= 0:
            raise RuntimeError("FlowBlock model-forward CUDA time is incomplete")
        if result["decoder_query_rows"] != WINDOW * B * result["decoder_request_participations"]:
            raise RuntimeError("The physical FlowBlock decoder ledger omitted a block")
        rows = result.pop("results")
        result.pop("dispatches")
        for index, row in enumerate(rows):
            if quality_speed_queue():
                row["task_id"] = workload.samples[index % len(workload.samples)].task_id
                row["ordinal"] = index
                row["first_pass"] = index < len(workload.samples)
            row["output_text"] = tokenizer.decode(row["output_ids"], skip_special_tokens=True)
            row["t2t"] = backend.t2t_by_id[row["rid"]]
        result.update(receipt, status="complete", runtime=report,
                      max_total_tokens=runner.max_total_num_tokens, pool_restored=starting,
                      logical_two_block_participations=backend.logical_two_block_participations,
                      decode_forward_cuda_ms=decode_ms,
                      decode_cuda_tokens_per_second=result["committed_non_special_tokens"]*1000/decode_ms)
        write_jsonl(args.out / "outputs.jsonl", rows)
        write_json(args.out / "summary.json", result)

    srt.run(SimpleNamespace(benchmark=False, checkpoint=args.checkpoint), config, {},
            expected_import, exercise_loaded=exercise, max_tokens=pool_size,
            max_requests=args.batch_size, model_identity=model_identity,
            mem_fraction_static=args.mem_fraction_static)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llada", "sdar"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, choices=BATCHES)
    parser.add_argument("--request-count", type=int)
    parser.add_argument("--warmup-count", type=int, default=0)
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--mem-fraction-static", type=float, default=.80)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    import os
    from bdlm_serving.upstream import control_directory

    if not args.check and not all((args.corpus, args.out, args.batch_size)):
        parser.error("corpus, batch size and output directory are required")
    if args.warmup_count < 0 or (quality_speed_queue() and args.request_count):
        parser.error("provide a nonnegative warmup and use the full registered quality queue")
    control_directory("FlowBlock")
    if args.model == "sdar" and os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != "mixedq_sdar_models":
        parser.error("expected the pinned SGLang SDAR model overlay")
    if args.model == "llada":
        srt.check_checkpoint(args.checkpoint, srt.ROOT / "benchmarks/checkpoints/llada21.json")
    expected = srt.check_checkout(args.checkout, require_transport=True)
    if not args.check:
        run(args, expected)


if __name__ == "__main__":
    main()
