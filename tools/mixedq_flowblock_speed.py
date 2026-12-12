"""Run the pinned FlowBlock evaluator on the frozen prompt order."""

import argparse
from contextlib import ExitStack
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

from bdlm_serving.methods.flowblock.profiles import WINDOW, profile_for
from bdlm_serving.runtime.mixedq_timedb import fingerprint
from tools.mixedq_scheduler32 import CAP, workload

UPSTREAM = "8f730a2173140792a4324736efdcba27a2bdee75"
ATTENTION_CHUNK_MIN_CONTEXT = 2048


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


def observe_m2t(stack, cls, state, torch):
    """Count native slot updates without changing inputs or returned tensors."""
    native_decode = cls._joint_decode_slot_packed
    native_generate = cls.flowblock_joint_generate_packed

    def decode(self, logits, tokens, prompt, post_edit, finished, active):
        result = native_decode(self, logits, tokens, prompt, post_edit, finished, active)
        if state["measuring"]:
            mask = self.decoder.mask_id
            changed = (tokens == mask) & (result[0] != mask) & ~prompt
            updating = (active & ~finished).unsqueeze(1)
            state["updates"].append((changed & updating).sum())
        return result

    def generate(self, *args, **kwargs):
        result = native_generate(self, *args, **kwargs)
        if state["measuring"]:
            metrics, = self.last_generation_metrics
            forwards = metrics["total_forward_calls"]
            updates = state["updates"]
            if forwards <= 0 or not updates:
                raise RuntimeError("native decoder did not emit a complete measurement batch")
            state["counts"].append(dict(decoder_forwards=forwards,
                                        m2t=int(torch.stack(updates).sum().item())))
            updates.clear()
        return result

    stack.enter_context(patch.object(cls, "_joint_decode_slot_packed", decode))
    stack.enter_context(patch.object(cls, "flowblock_joint_generate_packed", generate))


def observe_delivered(stack, upstream, state, torch):
    original_generate = upstream.FlowBlockJointDiffusionLLM.flowblock_joint_generate_packed
    array = original_generate.__wrapped__.__globals__["TokenArray"]
    array_return = array.get_generated_tokens
    runner_call = upstream.ModelRunner.__call__

    def return_observed(self):
        if state["measuring"]:
            state["raw"].append(self.data.detach().clone())
        return array_return(self)

    def timed_forward(self, *args, **kwargs):
        if not state["measuring"] or kwargs.get("inputs_embeds") is None:
            return runner_call(self, *args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = runner_call(self, *args, **kwargs)
        end.record()
        state["intervals"].append((start, end))
        return result

    stack.enter_context(patch.object(array, "get_generated_tokens", return_observed))
    stack.enter_context(patch.object(upstream.ModelRunner, "__call__", timed_forward))


def attend_by_request(attention, q, k, v, mask, chunk_size, profiler):
    import torch

    sdpa = torch.nn.functional.scaled_dot_product_attention
    if q.shape[0] <= chunk_size or k.shape[2] < ATTENTION_CHUNK_MIN_CONTEXT:
        k, v = attention._apply_repeat(k, v)
        if profiler is not None:
            profiler.record(attention.layer_id, q, k, mask)
        return sdpa(q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)

    if profiler is not None:
        raise RuntimeError("attention request tiling is incompatible with upstream attention profiling")
    outputs = []
    for start in range(0, q.shape[0], chunk_size):
        span = slice(start, start + chunk_size)
        keys, values = attention._apply_repeat(k[span], v[span])
        mask_chunk = mask[span] if mask is not None and mask.shape[0] > 1 else mask
        outputs.append(sdpa(q[span], keys, values, attn_mask=mask_chunk, dropout_p=0.0, is_causal=False))
        del keys, values
    return torch.cat(outputs)


def bound_attention_memory(stack, upstream, source, chunk_size):
    from dinfer.model import modeling_llada2_moe_sglang as module

    cls = module.LLaDA2Attention
    original = cls.forward
    filename = source / "dInfer/python/dinfer/model/modeling_llada2_moe_sglang.py"
    if Path(inspect.getfile(original)).resolve() != filename:
        raise RuntimeError("attention memory tiling requires the exact upstream model")

    code = dedent(inspect.getsource(original))
    original_repeat = "    k, v = self._apply_repeat(k, v)\n"
    original_profile = ("    profiler = FLOWBLOCK_ATTENTION_PROFILER\n"
                        "    if profiler is not None:\n"
                        "        profiler.record(self.layer_id, q, k, attention_mask)\n")
    original_initial = "    present_key_values = None\n"
    original_present = "    if use_cache:\n        present_key_values = (k, v)\n"
    if any(code.count(text) != 1 for text in (original_repeat, original_profile,
                                             original_initial, original_present)):
        raise RuntimeError("upstream attention ordering changed")
    code = code.replace(original_repeat, "").replace(original_profile, "")
    # Packed writeback reads only the newly evaluated tail. Keep the original
    # concatenation for attention, but avoid retaining every layer's full copy.
    code = code.replace(original_initial,
                        "    packed_tail_only = (use_cache and past_key_values is not None\n"
                        "                        and isinstance(replace_position, tuple)\n"
                        "                        and replace_position == (0, 0)\n"
                        "                        and q_len == packed_query_width\n"
                        "                        and past_key_values[0].shape[2] >= chunk_min_context)\n"
                        "    present_key_values = (k, v) if packed_tail_only else None\n")
    code = code.replace(original_present,
                        "    if use_cache and not packed_tail_only:\n        present_key_values = (k, v)\n")
    start = code.index("    attn_output = torch.nn.functional.scaled_dot_product_attention(\n")
    end = code.index("\n    attn_output = attn_output.transpose", start)
    code = code[:start] + "    attn_output = bounded_sdpa(self, q, k, v, attention_mask)\n" + code[end:]
    measured = {"request_chunk_size": chunk_size, "chunked_layer_calls": 0, "tail_only_writebacks": 0}

    def bounded_sdpa(self, q, k, v, mask):
        if q.shape[0] > chunk_size and k.shape[2] >= ATTENTION_CHUNK_MIN_CONTEXT:
            measured["chunked_layer_calls"] += 1
        return attend_by_request(self, q, k, v, mask, chunk_size,
                                 module.FLOWBLOCK_ATTENTION_PROFILER)

    namespace = dict(original.__globals__, bounded_sdpa=bounded_sdpa, packed_query_width=WINDOW * 32,
                     chunk_min_context=ATTENTION_CHUNK_MIN_CONTEXT)
    exec(compile(code, str(filename), "exec"), namespace)
    stack.enter_context(patch.object(cls, "forward", namespace["forward"]))
    decoder = upstream.FlowBlockJointDiffusionLLM
    original_writeback = decoder._packed_kv_writeback

    def writeback(self, data, present, dst_idx, tail_start, q_len):
        if tail_start and present[0].shape[2] == q_len:
            if any(tensor.shape[2] != q_len for tensor in present):
                raise RuntimeError("inconsistent compact FlowBlock KV returns")
            tail_start = 0
            measured["tail_only_writebacks"] += 1
        return original_writeback(self, data, present, dst_idx, tail_start, q_len)

    stack.enter_context(patch.object(decoder, "_packed_kv_writeback", writeback))
    return measured


def delivered_ids(row, prompt_length, eos, cap):
    # Upstream fills the shorter prompts' padding with the generation MASK.
    # Those positions are decoded and form the start of the continuation.
    tokens = row[prompt_length:prompt_length + cap]
    stop = tokens.index(eos) if eos in tokens else len(tokens)
    return tokens[:stop]


def run(source, upstream, checkpoint, corpus, batch, count, out, seed, *,
        m2t_probe=False, warmup_count=None, delivery_probe=False, quality_output=False):
    import torch
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise ValueError("use one guarded GPU")
    expected_uuid = os.environ.get("FLOWBLOCK_GPU_UUID")
    if expected_uuid:
        visible_uuid = str(torch.cuda.get_device_properties(0).uuid)
        if visible_uuid.lower().removeprefix("gpu-") != expected_uuid.lower().removeprefix("gpu-"):
            raise RuntimeError(f"numeric CUDA selector resolved to {visible_uuid}, expected {expected_uuid}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    data = json.loads(corpus.read_text())
    schema = data.get("schema") if isinstance(data, dict) else None
    manifest = schema == "sharegpt-serving-workload/v1" or quality_output
    if manifest:
        from release.llada_gsm.workload import load_llada_tokenizer, load_workload

        tokenizer = load_llada_tokenizer(checkpoint)
        samples = load_workload(corpus).bridge_rows() if quality_output else data["samples"]
        if count > len(samples):
            raise ValueError("the serving manifest does not cover the requested measurement")
        prompts = [
            (i, tuple(map(int, tokenizer.apply_chat_template(
                [{"role": "user", "content": sample["prompt"]}],
                tokenize=True, add_generation_prompt=True,
            ))))
            for i, sample in enumerate(samples)
        ]
    else:
        prompts, _ = workload(corpus, checkpoint, seed, "extension90")
    profile = profile_for("llada")
    warm = max(256, 2*batch) if warmup_count is None else warmup_count
    inputs = [ids for length in (warm, count) for _, ids in
              (prompts[i % len(prompts)] for i in range(length))]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    out.mkdir()
    args = upstream.EvalConfig(
        model_name=str(checkpoint), batch_size=batch, gen_len=CAP, block_length=32,
        threshold=profile.confidence, edit_threshold=profile.edit,
        max_post_edit_steps=profile.post_edit, cache="prefix", use_bd=True,
        model_type="llada2", parallel_decoding="joint_threshold", phase1_enable=True,
        phase1_window_size=WINDOW, phase1_spawn_signal="acceptance_ratio",
        phase1_spawn_threshold=profile.spawn,
        phase1_joint_batch_mode="async_packed", phase1_record_blocks=False,
        save_path=str(out/"upstream.jsonl"), speed_path=str(out/"upstream-speed.txt"),
        master_port=port,
    )
    args.all_input_ids = [torch.tensor([ids], dtype=torch.long) for ids in inputs]
    args.padded_gen_lens = [CAP]*len(inputs)
    batches = []
    clocks = {}
    observation = {"measuring": False, "updates": [], "counts": [], "raw": [], "intervals": []}
    native_trange = upstream.trange
    chunk_size = int(os.environ.get("FLOWBLOCK_LLADA_ATTENTION_REQUEST_CHUNK", "0"))
    if chunk_size < 0 or (chunk_size and not quality_output):
        raise ValueError("attention request tiling is reserved for the native quality runner")
    memory = None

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
                observation["measuring"] = (m2t_probe or delivery_probe) and i >= warm
                start = perf_counter()
                yield i
                torch.cuda.synchronize()
                if i >= warm:
                    batches.append(dict(offset=i-warm, n=min(batch, len(inputs)-i),
                                        wall_seconds=perf_counter()-start))
            observation["measuring"] = False
            clocks["finish"] = perf_counter()

        return measured()

    with ExitStack() as stack:
        stack.enter_context(patch.object(upstream, "trange", timed_trange))
        if chunk_size:
            memory = bound_attention_memory(stack, upstream, source, chunk_size)
        if delivery_probe:
            observe_delivered(stack, upstream, observation, torch)
        if m2t_probe:
            observe_m2t(stack, upstream.FlowBlockJointDiffusionLLM, observation, torch)
        os.chdir(source)
        upstream.set_seed(seed)
        upstream.run_benchmark(1, 0, 0, tokenizer, args)
    if len(batches) != (count + batch - 1)//batch or sum(b["n"] for b in batches) != count:
        raise RuntimeError("native evaluator did not execute the full static measurement")
    with (out/"upstream.jsonl").open() as f:
        lengths = [int(json.loads(line)["generated_length"]) for line in f]
    if len(lengths) != len(inputs) or (not delivery_probe and min(lengths[warm:]) < 0):
        raise RuntimeError("invalid upstream request ledger")
    wall = clocks["finish"]-clocks["measurement"]
    measured_lengths = lengths[warm:]
    summary = dict(status="complete", method="FlowBlock W2 (static batch)", upstream=UPSTREAM,
                   model="llada21-mini", batch_size=batch, request_count=count, seed=seed,
                   queue_sha256=fingerprint(prompts[:count] if manifest else prompts),
                   warmup_requests=warm, window=WINDOW,
                   decode_threshold=args.threshold, spawn_threshold=args.phase1_spawn_threshold,
                   warmup_seconds=clocks["measurement"]-clocks["start"],
                   wall_seconds=wall, requests_per_s=count/wall,
                   native_generated_tokens=sum(measured_lengths),
                   native_lengths_over_cap=sum(n > CAP for n in measured_lengths),
                   capped_output_tokens=sum(min(n, CAP) for n in measured_lengths),
                   capped_output_tokens_per_s=sum(min(n, CAP) for n in measured_lengths)/wall,
                   batches=batches)
    if memory is not None:
        summary["attention_memory"] = memory
    if delivery_probe:
        raw = [row for group in observation["raw"] for row in group.cpu().tolist()]
        if len(raw) != count or not observation["intervals"]:
            raise RuntimeError("native evaluator did not expose every measured request")
        eos = tokenizer.eos_token_id
        special = set(tokenizer.all_special_ids) | {eos, 156895}
        lengths, completions = [], []
        for row, prompt in zip(raw, inputs[warm:], strict=True):
            delivered = delivered_ids(row, len(prompt), eos, CAP)
            lengths.append(sum(token not in special for token in delivered))
            if quality_output:
                completions.append(tokenizer.decode(delivered, skip_special_tokens=True))
        decode_ms = sum(a.elapsed_time(b) for a, b in observation["intervals"])
        summary.update(delivered_tokens=sum(lengths), delivered_lengths=lengths,
                       delivered_output_tokens_per_s=sum(lengths)/wall,
                       decode_forward_cuda_ms=decode_ms,
                       decode_cuda_tokens_per_second=sum(lengths)*1000/decode_ms,
                       decode_forward_batches=len(observation["intervals"]),
                       continuation_start="unpadded_prompt_width")
        if quality_output:
            with (out/"first-pass.jsonl").open("x") as handle:
                for sample, completion in zip(samples[:count], completions, strict=True):
                    handle.write(json.dumps(dict(task_id=sample["task_id"], completion=completion),
                                            ensure_ascii=False) + "\n")
    if m2t_probe:
        counts = observation["counts"]
        if len(counts) != len(batches):
            raise RuntimeError("native observation count does not match the timed batch count")
        m2t = sum(c["m2t"] for c in counts)
        forwards = sum(c["decoder_forwards"] for c in counts)
        summary["m2t_probe"] = dict(batches=counts, m2t=m2t, decoder_forwards=forwards,
                                    tpf=m2t/forwards, wall_is_instrumented=True)
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8, 16, 32, 64, 128, 256))
    parser.add_argument("--request-count", type=int, default=2048)
    parser.add_argument("--warmup-count", type=int, help="explicit warmup request count")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--m2t-probe", action="store_true")
    parser.add_argument("--delivery-probe", action="store_true")
    parser.add_argument("--quality-output", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if not args.check and (not all((args.checkpoint, args.corpus, args.out, args.batch_size))
                           or args.request_count < 1 or (not args.quality_output and
                               (args.request_count < 2*args.batch_size or args.request_count % args.batch_size))):
        parser.error("a complete static run needs full batches, checkpoint, corpus and output")
    upstream = upstream_module(source)
    if not args.check:
        if args.quality_output and args.warmup_count not in (0, None):
            parser.error("quality output records a single first pass")
        if args.warmup_count is not None and (args.warmup_count < 0 or args.warmup_count % args.batch_size):
            parser.error("warmup requests must form complete static batches")
        run(source, upstream, args.checkpoint.resolve(strict=True), args.corpus.resolve(strict=True),
            args.batch_size, args.request_count, args.out.resolve(), args.seed,
            m2t_probe=args.m2t_probe, warmup_count=0 if args.quality_output else args.warmup_count,
            delivery_probe=args.delivery_probe or args.quality_output, quality_output=args.quality_output)


if __name__ == "__main__":
    main()
