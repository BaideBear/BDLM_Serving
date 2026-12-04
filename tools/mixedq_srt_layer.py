"""H800 eager SRT layer: issued slots -> indexed overwrite -> grouped attention."""
import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

from bdlm_serving.runtime.mixedq_plan import (
    MixedQReceipt, RequestReceipt, ResidentSlot, WriteSlot, build_plan,
)
from bdlm_serving.runtime.mixedq_srt import bind


def fixture(budgets, prefix, backend, check_holes=False, *, reuse_read_ownership=False):
    hq, hkv, dim, block = 16, 4, 128, 32
    device, dtype = "cuda", torch.bfloat16
    stride = prefix + 2 * block
    n, rows = len(budgets), sum(budgets)
    pool = MHATokenToKVPool(n * stride, 1, dtype, hkv, dim, 1, device, False)
    alloc = TokenToKVPoolAllocator(pool.size, dtype, device, pool, False)
    issued = alloc.alloc(n * stride)
    generator = torch.Generator(device=device).manual_seed(1904)
    physical = issued[torch.randperm(issued.numel(), generator=generator, device=device)].view(n, stride)
    req_pool = ReqToTokenPool(n, stride, device, False)
    req_ids = req_pool.alloc(n)
    req_pool.write(req_ids, physical.to(torch.int32))
    def noise(*shape):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)
    q, k, v = noise(rows, hq, dim), noise(rows, hkv, dim), noise(rows, hkv, dim)
    k0, v0 = pool.get_kv_buffer(0)
    base = [noise(n, stride, hkv, dim) for _ in range(2)]
    requests, refs, all_slots, all_pos, ends = [], [], [], [], []
    cursor = 0
    for i, (count, slots) in enumerate(zip(budgets, physical.tolist())):
        end = prefix + (2 * block if count == 2 * block else block)
        # Sparse query abs positions; invert head/tail row order in the adversarial fixture.
        offsets = sorted(random.Random(7 + i).sample(range(end - prefix), count))
        pos = [prefix + a for a in offsets]
        if check_holes:
            pos = pos[::-1]
        ws = [slots[j] for j in pos]
        # Independent construction: logical arrays include the freshly projected values.
        for vals, buf, new in zip(base, (k0, v0), (k, v)):
            buf[physical[i, :end]] = vals[i, :end]
            vals[i, pos] = new[cursor:cursor+count]
            buf[ws] = float("nan")
        unseen = {1, 3} if check_holes else set()
        visible = [j for j in range(end) if j not in unseen]
        if unseen:
            k0[[slots[j] for j in unseen]] = float("nan")
            v0[[slots[j] for j in unseen]] = float("nan")
        resident = tuple(ResidentSlot(j, slots[j], 0 if check_holes and j == 3 else 1)
                         for j in range(end) if not (check_holes and j == 1))
        requests.append(RequestReceipt(str(i), count, tuple(pos), prefix, prefix+block,
                                       prefix, 1, tuple(map(WriteSlot, pos, ws)), resident,
                                       tail_state="open" if count == 64 else "closed",
                                       tail_end=end if count == 64 else None))
        mask = ((torch.tensor(visible, device=device)[None, :] < prefix + block) |
                (torch.tensor(pos, device=device)[:, None] >= prefix + block))
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            ref = torch.nn.functional.scaled_dot_product_attention(
                q[cursor:cursor+count].float().transpose(0, 1),
                *(vals[i, visible].float().transpose(0, 1).repeat_interleave(4, 0) for vals in base),
                attn_mask=mask)
        refs.append(ref.transpose(0, 1))
        all_pos.extend(pos)
        all_slots.extend(ws)
        ends.append(end)
        cursor += count
    torch.cuda.synchronize()
    start = time.monotonic()
    plan = build_plan(MixedQReceipt(tuple(requests)))
    def tensor(x):
        return torch.tensor(x, dtype=torch.int64, device=device)
    # The tagged branch needs none of Triton's normal scheduler scratch buffers.
    dispatch = object.__new__(TritonAttnBackend)
    fb = ForwardBatch(forward_mode=ForwardMode.DLLM_EXTEND, batch_size=n,
                      input_ids=tensor([1]*rows), req_pool_indices=tensor(req_ids),
                      seq_lens=tensor(ends), seq_lens_sum=sum(ends), positions=tensor(all_pos),
                      out_cache_loc=tensor(all_slots), extend_num_tokens=rows,
                      extend_seq_lens=tensor(budgets), attn_backend=dispatch, token_to_kv_pool=pool,
                      req_to_token_pool=req_pool)
    if check_holes:
        j = all_pos[0]
        req_pool.write((req_ids[0], j), 0)
        try:
            bind(fb, plan, backend, reuse_read_ownership=reuse_read_ownership)
        except ValueError as exc:
            if "request-to-token ownership" not in str(exc):
                raise
        else:
            raise AssertionError("stale physical slot accepted")
        req_pool.write((req_ids[0], j), all_slots[0])
        start = time.monotonic()
    bind(fb, plan, backend, reuse_read_ownership=reuse_read_ownership)
    dispatch.init_forward_metadata(fb)
    torch.cuda.synchronize()
    prep_ms = 1e3 * (time.monotonic() - start)
    layer = RadixAttention(hq, dim, dim ** -0.5, hkv, 0, attn_type=AttentionType.ENCODER_ONLY)
    def run():
        return layer(q.flatten(1), k, v, fb).view(rows, hq, dim)
    actual = run().float()
    ref = torch.cat(refs)
    delta = (actual - ref).abs()
    err = delta.max().item()
    cos = torch.nn.functional.cosine_similarity(actual.flatten(), ref.flatten(), dim=0).item()
    if not math.isfinite(err) or err > .025 or not cos >= .999:
        raise ValueError(f"layer output disagrees with logical FP32 reference: {err=} {cos=}")
    if not (torch.equal(k0[fb.out_cache_loc], k) and torch.equal(v0[fb.out_cache_loc], v)):
        raise ValueError("KV writes did not match original request-order rows")
    return run, dict(n=n, S=rows, budgets=budgets, prefix=prefix, groups=plan.group_qlens,
                     K=[len(x) for x in plan.group_read_slots],
                     P=hq*sum(g*len(x) for g, x in zip(plan.group_qlens, plan.group_read_slots)),
                     max_abs=err, cosine=cos, cold_bind_ms=prep_ms)


def timed_pair(runs, warmup, repeat):
    keys = list(runs)
    for _ in range(warmup):
        for fun in runs.values():
            fun()
    torch.cuda.synchronize()
    rng = random.Random(2718)
    samples = {s: [] for s in runs}
    for _ in range(repeat):
        rng.shuffle(keys)
        for s in keys:
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            runs[s]()
            b.record()
            samples[s].append((a, b))
    torch.cuda.synchronize()
    return {s: [a.elapsed_time(b)*1000 for a, b in vals] for s, vals in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--reuse-read-ownership", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or min(args.warmup, args.repeat) < 1:
        parser.error("fresh output and positive sample counts required")
    torch.backends.cuda.matmul.allow_tf32 = False
    rec = dict(backend=args.backend, gpu=torch.cuda.get_device_name(), dtype="BF16",
               scope="synthetic projections through real eager SRT RadixAttention + MHA pool, not ModelRunner",
               warmup=args.warmup, repeat=args.repeat, cases=[],
               reuse_read_ownership=args.reuse_read_ownership)
    try:
        with torch.inference_mode():
            _, rec["dual_correctness"] = fixture([4, 16, 64], 37, args.backend, check_holes=True,
                                                 reuse_read_ownership=args.reuse_read_ownership)
            for prefix in (128, 512, 2048):
                for n in (4, 16, 32):
                    rows, runs = {}, {}
                    for s, qs in (("uniform", [16]*n), ("mixed", [32,16,8,8]*(n//4))):
                        runs[s], rows[s] = fixture(qs, prefix, args.backend,
                                                   reuse_read_ownership=args.reuse_read_ownership)
                    assert all(rows["uniform"][k] == rows["mixed"][k] for k in ("n", "S", "K", "P"))
                    for s, times in timed_pair(runs, args.warmup, args.repeat).items():
                        rows[s].update(us=times, median_us=statistics.median(times),
                                       p95_us=sorted(times)[math.ceil(.95*len(times))-1])
                    rows["ratio"] = rows["mixed"]["median_us"] / rows["uniform"]["median_us"]
                    rec["cases"].append(rows)
                    print(prefix, n, round(rows["ratio"], 3), flush=True)
                    del runs
        rec["status"] = "ok"
    except Exception as exc:
        rec.update(status="failed", error_type=type(exc).__name__, error=str(exc)[-1000:])
        raise
    finally:
        args.out.write_text(json.dumps(rec, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
