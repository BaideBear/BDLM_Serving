"""Uniform full-model calibration, with real nonshared resident block-causal KV."""
import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median

from tools.mixedq_llada_runner import BLOCK, ROOT, check_checkpoint, check_checkout, make_batch, run
from tools.mixedq_runner_pairs import package_versions


NS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def ids(i, start, vocab):
    return [257 + (7919 * i + 104729 * p) % (vocab - 512)
            for p in range(start, start + BLOCK)]


def geometry(n, prefix):
    return dict(model="llada21-mini", B=BLOCK, layer_type="decoder", backend="sglang_native_triton",
                graph_mode="eager", cache_mode="resident_private_warm", scope="T_fwd",
                n=n, q=BLOCK, S=n*BLOCK, prefix=prefix, kv_tier=prefix+BLOCK,
                visible_qk_pairs_per_head=n*BLOCK*(prefix+BLOCK),
                visible_qk_pairs_all_heads=16*n*BLOCK*(prefix+BLOCK),
                requested_q_vec=[BLOCK]*n,
                actual_q_vec=[BLOCK]*n, S_phys=n*BLOCK)


def calibrate(runner, config, report, bind, *, prefix, ns, out, warmup, repeats):
    import torch

    randomizer = random.Random(37011)
    count, length = max(ns), prefix + BLOCK
    pool, allocator = runner.req_to_token_pool, runner.token_to_kv_pool_allocator
    report.update(gpu_device=str(torch.cuda.get_device_properties(0)), versions=package_versions(),
                  prefix=prefix, B=BLOCK, mode="native_uniform_decoder_forward",
                  requested_n=ns, prefill_cohort=16, warmup=warmup, repeats=repeats,
                  trial_order_seed=37011, rows=[], prefill_physical_forwards=0, phase="resident_allocate")
    req = pool.alloc(count)
    if req is None:
        raise RuntimeError("SGLang request pool cannot admit calibration cohort")
    allocation = None
    try:
        allocation = allocator.alloc(length * count)
        if allocation is None:
            raise RuntimeError("SGLang KV pool cannot admit fresh, private contexts")
        slots = allocation.view(count, length)
        for r, addresses in zip(req, slots):
            pool.write((r, slice(0, length)), addresses.int())

        def batch(subset, start):
            n = len(subset)
            return make_batch(runner, [req[i] for i in subset],
                              [t for i in subset for t in ids(i, start, config["vocab_size"])],
                              list(range(start, start+BLOCK))*n,
                              slots[subset, start:start+BLOCK].flatten(),
                              [BLOCK]*n, seq_lens=[start+BLOCK]*n, prefix_lens=[start]*n)

        # Separate physical blocks, never a long bidirectional prompt. No duplicated
        # prefix, zero-filled residents or copies of another request's activations.
        report["phase"] = "prefix_seed"
        for start in range(0, prefix, BLOCK):
            for first in range(0, count, 16):
                fb = batch(list(range(first, min(count, first+16))), start)
                pre, graph = runner.forward(fb)
                if graph or pre.full_logits.shape[0] != fb.extend_num_tokens:
                    raise RuntimeError("Native block prefill geometry mismatch")
                del pre
                report["prefill_physical_forwards"] += 1
            if start % 512 == 0:
                print("prefix", start+BLOCK, "/", prefix, flush=True)
        torch.cuda.synchronize()
        batches = {}
        for n in ns:
            report.update(phase="decoder_forward", attempt_n=n,
                          device_free_before_forward_bytes=torch.cuda.mem_get_info()[0],
                          torch_allocated_before_forward_bytes=torch.cuda.memory_allocated(),
                          torch_reserved_before_forward_bytes=torch.cuda.memory_reserved())
            fb = batch(list(range(n)), prefix)
            result, graph = runner.forward(fb)
            logits = result.full_logits
            torch.cuda.synchronize()
            report["phase"] = "validate_output"
            if graph or tuple(logits.shape) != (n * BLOCK, config["vocab_size"]):
                raise RuntimeError("Not an eager all-row native model forward")
            # Avoid a logits-sized Boolean temporary on the largest shapes.
            if not all(torch.isfinite(v).all().item() for v in logits.split(64)):
                raise ValueError("Nonfinite model logits")
            del result, logits
            batches[n] = fb
        def issue(n):
            # All 32 rows of the head are overwritten before attention reads them.
            # Earlier blocks are read-only; restoring written head slots isn't needed.
            res, graph = runner.forward(batches[n])
            if graph:
                raise RuntimeError("Unexpected graph replay")
            del res

        report.pop("attempt_n")
        report["phase"] = "warmup"
        for _ in range(warmup):
            order = list(ns)
            randomizer.shuffle(order)
            for n in order:
                issue(n)
        torch.cuda.synchronize()
        events = {n: [] for n in ns}
        torch.cuda.reset_peak_memory_stats()
        orders = []
        report["phase"] = "timed_forward"
        for _ in range(repeats):
            order = list(ns)
            randomizer.shuffle(order)
            orders.append(order)
            for n in order:
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                issue(n)
                end.record()
                events[n].append((begin, end))
        torch.cuda.synchronize()
        report.update(measured_order=orders, allocator_tokens=allocator.size,
                      peak_torch_allocated_bytes=torch.cuda.max_memory_allocated())
        for n in ns:
            samples = [b.elapsed_time(e) for b, e in events[n]]
            if not all(math.isfinite(t) and t > 0 for t in samples):
                raise ValueError("Invalid CUDA event measurement")
            med = median(samples)
            row = dict(geometry(n, prefix), status="measured", samples_ms=samples, median_ms=med,
                       p95_ms=sorted(samples)[math.ceil(.95*len(samples))-1],
                       rows_per_sec=n*BLOCK*1000/med)
            report["rows"].append(row)
            print(n, n*BLOCK, med, row["rows_per_sec"], flush=True)
        report.update(status="measured", phase="complete")
    finally:
        if allocation is not None:
            allocator.free(allocation)
        pool.free(req)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=int)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=os.environ.get("CHECKPOINT"))
    p.add_argument("--sglang-checkout", type=Path, default=os.environ.get("SGLANG_CHECKOUT"))
    p.add_argument("--ns", default=os.environ.get("MIXEDQ_N_GRID", ",".join(map(str, NS))))
    p.add_argument("--warmup", type=int, default=int(os.environ.get("MIXEDQ_WARMUP", "10")))
    p.add_argument("--repeats", type=int, default=int(os.environ.get("MIXEDQ_REPEATS", "30")))
    args = p.parse_args()
    ns = sorted(set(map(int, args.ns.split(","))))
    if args.prefix < 0 or args.prefix % BLOCK or min(ns) < 1 or min(args.repeats, args.warmup) < 1:
        p.error("Expected positive n, repeats and warmups, and an aligned prefix")
    args.benchmark = False
    config, report = check_checkpoint(args.checkpoint, ROOT / "benchmarks/checkpoints/llada21.json")
    expected = check_checkout(args.sglang_checkout)
    report["entry_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["phase"] = "model_startup"
    with args.out.open("x") as f:
        try:
            run(args, config, report, expected, max_tokens=(args.prefix+BLOCK)*max(ns)+32,
                max_requests=max(ns), exercise_loaded=partial(calibrate, prefix=args.prefix,
                    ns=ns, out=args.out, warmup=args.warmup, repeats=args.repeats))
        except Exception as e:
            report.update(status="failed", error_type=type(e).__name__, error=str(e))
            raise
        finally:
            json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
