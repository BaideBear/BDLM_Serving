"""Matched warm attention on synthetic resident Gemma canvas/encoder KV, not a model forward."""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

BACKENDS = ("sglang_triton", "optimus_native_ragged_paged")
CASES = (
    ("n1_q32", (32,)),
    ("n1_q256", (256,)),
    ("n2_q256", (256,) * 2),
    ("n4_q128", (128,) * 4),
    ("n8_q64", (64,) * 8),
    ("n8_mixed", (256, 64) + (32,) * 6),
    ("n16_q32", (32,) * 16),
    ("n32_q64", (64,) * 32),
    ("n32_mixed", ((256, 64) + (32,) * 6) * 4),
)


def run(layer, out):
    import torch
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("run via H800 handoff guard")
    torch.backends.cuda.matmul.allow_tf32 = False
    dim, hkv = (256, 8) if layer == "sliding" else (512, 2)
    hq, dtype = 16, torch.bfloat16
    warm, repeats = 20, 100
    report = dict(layer=layer, dim=dim, kv_heads=hkv, q_heads=hq, warm=warm, repeats=repeats,
                  gpu=str(torch.cuda.get_device_properties(0).uuid), torch=str(torch.__version__),
                  cuda=torch.version.cuda, scope="resident aligned prepared BF16 op, includes output",
                  canvas=256, seed=6941, cases=[])
    with torch.inference_mode():
        for prefix in (64, 512, 2048):
            read = (min(prefix, 1023) if layer == "sliding" else prefix) + 256
            stride = (read + 31) // 32 * 32
            for name, qs in CASES:
                reads = [range(i * stride, i * stride + read) for i in range(len(qs))]
                # Equal-n/equal-S pairs reuse exactly the same Q and private K/V slabs.
                gen = torch.Generator(device="cuda").manual_seed(6941 + prefix + len(qs))
                def noise(*shape):
                    return torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
                q = noise(sum(qs), hq, dim) * .25
                k = noise(stride * len(qs), hkv, dim) * .25
                v = noise(*k.shape)
                grouped = GroupedAttention(qs, reads, q.device)
                calls = {b: grouped.prepare(b, hq, hkv, dim, dtype, scale=1.) for b in BACKENDS}
                expected = []
                for i, group_q in enumerate(q.split(qs)):
                    def expanded(t):
                        return t[i*stride:i*stride+read].transpose(0, 1).float().repeat_interleave(hq//hkv, 0)
                    scores = group_q.transpose(0, 1).float() @ expanded(k).transpose(1, 2)
                    expected.append((scores.softmax(-1) @ expanded(v)).transpose(0, 1))
                ref = torch.cat(expected)
                err = {}
                for b, fn in calls.items():
                    got = fn(q, k, v).float()
                    err[b] = ((got - ref).flatten(1).norm(dim=1) /
                              ref.flatten(1).norm(dim=1).clamp_min(1e-10)).max().item()
                    if not 0 <= err[b] < .02:
                        raise ValueError((name, layer, prefix, b, err[b]))
                events = {b: [] for b in calls}
                rng = random.Random(6941 + prefix)
                for it in range(warm + repeats):
                    keys = list(BACKENDS)
                    rng.shuffle(keys)
                    if it == warm:
                        torch.cuda.synchronize()
                    for b in keys:
                        if it < warm:
                            calls[b](q, k, v)
                        else:
                            a, z = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                            a.record()
                            calls[b](q, k, v)
                            z.record()
                            events[b].append((a, z))
                torch.cuda.synchronize()
                times = {b: [a.elapsed_time(z)*1000 for a, z in pairs] for b, pairs in events.items()}
                row = dict(name=name, prefix=prefix, visible_k=read, n=len(qs), S=sum(qs),
                           histogram=dict(Counter(qs)), q_per_request=qs, pairs_all_heads=sum(qs)*hq*read,
                           max_row_rel_l2=err, samples_us=times,
                           median_us={b: median(t) for b, t in times.items()},
                           p95_us={b: sorted(t)[math.ceil(.95*len(t))-1] for b, t in times.items()})
                report["cases"].append(row)
                out.write_text(json.dumps(report, allow_nan=False))
                print(name, layer, prefix, row["median_us"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layer", choices=("sliding", "full"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("use a fresh receipt")
    run(args.layer, args.out)
