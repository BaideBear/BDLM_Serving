"""H800 BF16, indexed resident KV. Operator screen, not a model/serving benchmark."""
import argparse
import json
import random
import statistics
from itertools import accumulate
from pathlib import Path

import torch
from bdlm_serving.runtime.mixedq_backends import GroupedAttention


def fixture(qcounts, prefix, seed):
    """Synthetic settled LLaDA geometry: valid head, optional tail, scattered physical slots."""
    rng = torch.Generator().manual_seed(seed)
    device, dtype = "cuda", torch.bfloat16
    b, hq, hkv, d = 32, 16, 4, 128
    n, stride = len(qcounts), prefix + 2*b
    # Some alias-free pool slots are unreachable. Poison everything except live rows.
    slots = torch.randperm(n*stride+17, generator=rng)[:n*stride].reshape(n, stride).to(device)
    shape = (n*stride+17, hkv, d)
    k, v = [torch.full(shape, float("nan"), device=device, dtype=dtype) for _ in range(2)]
    abs_k, abs_v = [torch.randn(n, stride, hkv, d, generator=rng).to(device, dtype)
                    for _ in range(2)]
    q = torch.randn(sum(qcounts), hq, d, generator=rng).to(device, dtype)
    raw_slots = slots.tolist()
    lens, reads, refs = [], [], []
    off = 0
    for i, count in enumerate(qcounts):
        end = prefix + (2*b if count == 2*b else b)
        k[slots[i, :end]], v[slots[i, :end]] = abs_k[i, :end], abs_v[i, :end]
        # Reference uses logical keys and an independent dense physical-block mask.
        query_pos = torch.arange(count, device=device) + prefix
        key_pos = torch.arange(end, device=device)
        mask = (key_pos[None, :] < prefix + b) | (query_pos[:, None] >= prefix+b)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[off:off+count].transpose(0, 1).float(),
            abs_k[i, :end].transpose(0, 1).float().repeat_interleave(hq//hkv, 0),
            abs_v[i, :end].transpose(0, 1).float().repeat_interleave(hq//hkv, 0),
            attn_mask=mask[None])
        refs.append(ref.transpose(0, 1))
        for j in range(0, count, b):
            lens.append(min(count-j, b))
            reads.append(raw_slots[i][:prefix+b+j])
        off += count
    meta = GroupedAttention(lens, reads, device)
    return (meta, q, k, v, torch.cat(refs), dict(q=list(qcounts), S=sum(qcounts), groups=lens,
            K=list(map(len, reads)), P=hq*sum(x*len(r) for x, r in zip(lens, reads))))


def main(args):
    import math
    cases = {"uniform": (16,16,16,16), "mixed": (32,16,8,8), "dual": (8,32,64)}
    rows, runs = {}, {}
    for name, counts in cases.items():
        meta, q, k, v, ref, row = fixture(counts, args.prefix, args.seed)
        kernel = meta.prepare(args.backend, 16, 4, 128, q.dtype)
        def call(kernel=kernel, q=q, k=k, v=v):
            return kernel(q, k, v)
        actual = call().float()
        delta = (actual-ref).abs()
        row.update(max_abs=delta.max().item(), mean_abs=delta.mean().item(),
                   relative_l2=((actual-ref).norm()/ref.norm()).item(),
                   cosine=torch.nn.functional.cosine_similarity(actual.flatten(), ref.flatten(), dim=0).item())
        if not torch.isfinite(actual).all() or row["max_abs"] > 0.025 or row["cosine"] < 0.999:
            raise ValueError(f"{name}: BF16 correctness screen failed {row}")
        runs[name], rows[name] = call, row
    assert all(rows["uniform"][x] == rows["mixed"][x] for x in ("S", "P", "K"))
    for _ in range(args.warmup):
        for call in runs.values():
            call()
    torch.cuda.synchronize()
    rng = random.Random(args.seed)
    events = {key: [] for key in runs}
    for _ in range(args.repeat):
        keys = list(runs)
        rng.shuffle(keys)
        for name in keys:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            runs[name]()
            end.record()
            events[name].append((start,end))
    torch.cuda.synchronize()
    for name in runs:
        us = [a.elapsed_time(b)*1000 for a,b in events[name]]
        rows[name].update(raw_us=us, median_us=statistics.median(us),
                          p95_us=sorted(us)[math.ceil(.95*len(us))-1])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend", choices=("sglang_triton","flashinfer_fa2","flashinfer_unified","sgl_fa3","sgl_fa4"))
    p.add_argument("--prefix", type=int, default=512)
    p.add_argument("--seed", type=int, default=4179)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--repeat", type=int, default=200)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.prefix < 0 or min(a.warmup,a.repeat) < 1 or a.out.exists():
        p.error("expected a fresh output, nonnegative prefix, positive repetitions")
    from importlib.metadata import version
    props = torch.cuda.get_device_properties(0)
    receipt = dict(backend=a.backend, gpu=props.name, gpu_uuid=str(props.uuid),
                   versions={k: version(k) for k in ("sglang","triton","torch","sgl-kernel","flashinfer-python")},
                   prefix=a.prefix, seed=a.seed, warmup=a.warmup, repeat=a.repeat,
                   scope="synthetic operator, warm resident KV; planning and KV write excluded")
    try:
        with torch.inference_mode():
            receipt["rows"] = main(a)
        receipt["status"] = "ok"
    except Exception as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc)[-2000:])
        raise
    finally:
        a.out.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
