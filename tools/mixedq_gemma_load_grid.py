"""Matched warm attention on synthetic resident Gemma canvas/encoder KV, not a model forward."""
import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import median

BACKENDS = ("sglang_triton", "optimus_native_ragged_paged")
CANDIDATES = ("flashinfer_fa2", "sgl_fa3", "flashinfer_unified")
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
CAPACITY_N = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
TIERS = (32, 64, 128, 256, 512)


def layout(qs, encoder_keys, *, reserve_for=None):
    """Private resident canvases. Only a Q512 request has an OPEN successor."""
    if any(q not in TIERS for q in qs) or encoder_keys < 0:
        raise ValueError("need legal Gemma tiers and nonnegative visible encoder length")
    reserve_for = qs if reserve_for is None else reserve_for
    if len(reserve_for) != len(qs):
        raise ValueError("each request needs a private slab")
    base = 0
    qgroups, reads = [], []
    for q, reserved_q in zip(qs, reserve_for):
        head_end = base + encoder_keys + 256
        qgroups.append(min(q, 256))
        reads.append(range(base, head_end))
        if q == 512:
            if reserved_q != 512:
                raise ValueError("open successor needs a reserved tail")
            qgroups.append(256)
            reads.append(range(base, head_end + 256))
        end = head_end + (256 if reserved_q == 512 else 0)
        base = ((end + 31)//32)*32
    return qgroups, reads, base


def paired_shapes():
    """Initial coverage at the measured operator anchors and project seed sizes."""
    from tools.mixedq_shape_grid import permutations, select_histograms

    for n, q in ((3, 256), (4, 128), (6, 256), (8, 64), (8, 256), (12, 128),
                 (16, 64), (16, 128), (24, 64), (24, 128), (32, 128), (48, 64),
                 (64, 128), (96, 64), (128, 128)):
        for lane in ("head_only", "real_2b_geometry"):
            # The existing histogram search operates in B32 units.
            histograms, _ = select_histograms(n, q // 8, lane, 3, 6941 + n + q)
            for index, (counts, _, _) in enumerate(histograms[:3]):
                for permutation, small_q in permutations(counts, 6941, interleave=False):
                    name = f"n{n}_q{q}_{lane}_{index}_{permutation}"
                    yield name, (q,) * n, tuple(x * 8 for x in small_q)


def visible_work(qgroups, reads, hq, hkv, dim):
    by_k = Counter()
    intervals = []
    for q, slots in zip(qgroups, reads):
        by_k[len(slots)] += q
        intervals.append((slots.start, slots.stop))
    end = covered = 0
    for start, stop in sorted(intervals):
        covered += max(0, stop - max(start, end))
        end = max(end, stop)
    return dict(S=sum(qgroups), pairs=sum(k * q for k, q in by_k.items()) * hq,
                unique_kv_bytes=covered * hkv * dim * 4, rows_by_visible_k=sorted(by_k.items()))


def run_paired(layer, out, prefix):
    import torch
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("run via H800 handoff guard")
    torch.backends.cuda.matmul.allow_tf32 = False
    dim, hkv = (256, 8) if layer == "sliding" else (512, 2)
    hq, dtype = 16, torch.bfloat16
    backends = ("flashinfer_fa2", "sgl_fa3") if layer == "sliding" else BACKENDS
    encoder_keys = min(prefix, 1023) if layer == "sliding" else prefix
    warm, repeats = 12, 50
    result = dict(layer=layer, prefix=prefix, warm=warm, repeats=repeats,
                  gpu=str(torch.cuda.get_device_properties(0).uuid), backends=backends,
                  scope="prepared single attention; shared synthetic resident BF16 Q/K/V", cases=[])
    with torch.inference_mode():
        for index, (name, uniform, mixed) in enumerate(paired_shapes()):
            assert len(uniform) == len(mixed) and sum(uniform) == sum(mixed)
            arms = {"uniform": uniform, "mixed": mixed}
            geometries = {arm: layout(qs, encoder_keys, reserve_for=mixed) for arm, qs in arms.items()}
            works = {arm: visible_work(qgroups, reads, hq, hkv, dim)
                     for arm, (qgroups, reads, _) in geometries.items()}
            qgroups_u, reads_u, _ = geometries["uniform"]
            qgroups_m, reads_m, _ = geometries["mixed"]
            strict = reads_u == reads_m and works["uniform"] == works["mixed"]
            assert strict == (512 not in mixed)
            gen = torch.Generator(device="cuda").manual_seed(6941 + prefix + len(uniform))

            def noise(shape):
                return torch.randn(shape, dtype=dtype, device="cuda", generator=gen)

            nslots = geometries["mixed"][2]
            k = noise((nslots, hkv, dim)) * .25
            v = noise(k.shape)
            bank = [noise((max(a, b), hq, dim)) * .25 for a, b in zip(uniform, mixed)]
            queries = {arm: torch.cat([bank[i][:q] for i, q in enumerate(qs)])
                       for arm, qs in arms.items()}
            del bank
            calls, errors = {}, {}
            for arm, (groups, reads) in (("uniform", (qgroups_u, reads_u)),
                                         ("mixed", (qgroups_m, reads_m))):
                q = queries[arm]
                grouped = GroupedAttention(groups, reads, q.device)
                expected = attention_reference(q, k, v, groups, reads)
                for backend in backends:
                    call = grouped.prepare(backend, hq, hkv, dim, dtype, scale=1.)
                    try:
                        error = relative_error(call(q, k, v), expected)
                        if not 0 <= error < .02:
                            raise ValueError(f"FP32 operator oracle mismatch: {error}")
                    except Exception as exc:
                        result["failure"] = dict(shape=name, arm=arm, backend=backend, error=str(exc)[-2400:])
                        out.write_text(json.dumps(result, allow_nan=False))
                        raise
                    calls[backend, arm] = call
                    errors[backend, arm] = error
                del expected
            rng = random.Random(6941 + index)
            events = {key: [] for key in calls}
            order = list(calls)
            orders = []
            for i in range(warm + repeats):
                if i % 2 == 0:
                    rng.shuffle(order)
                else:
                    order.reverse()
                if i == warm:
                    torch.cuda.synchronize()
                if i >= warm:
                    orders.append(order.copy())
                for key in order:
                    if i < warm:
                        calls[key](queries[key[1]], k, v)
                        continue
                    a, z = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    calls[key](queries[key[1]], k, v)
                    z.record()
                    events[key].append((a, z))
            torch.cuda.synchronize()
            times = {b: {arm: [1000 * a.elapsed_time(z) for a, z in events[b, arm]] for arm in arms}
                     for b in backends}
            result["cases"].append(dict(name=name, match="strict_match" if strict else "semantic_partial_match",
                                        actual_q=arms, work=works, samples_us=times, orders=orders,
                                        max_row_rel_l2={b: {arm: errors[b, arm] for arm in arms} for b in backends}))
            out.write_text(json.dumps(result, allow_nan=False))
            print(layer, name, result["cases"][-1]["match"], flush=True)
            del calls, call, q, k, v, queries


def attention_reference(q, k, v, groups, reads, *, scale=1.):
    import torch

    hq, hkv = q.shape[1], k.shape[1]
    expected = []
    for indices, group_q in zip(reads, q.split(groups)):
        def expanded(t):
            return t[indices.start:indices.stop].transpose(0, 1).float().repeat_interleave(hq // hkv, 0)
        scores = group_q.transpose(0, 1).float() @ expanded(k).transpose(1, 2)
        expected.append(((scores * scale).softmax(-1) @ expanded(v)).transpose(0, 1))
    return torch.cat(expected)


def relative_error(actual, reference):
    return ((actual.float() - reference).flatten(1).norm(dim=1) /
            reference.flatten(1).norm(dim=1).clamp_min(1e-10)).max().item()


def run(layer, out, candidate=None, capacity_backend=None, fixed_prefix=512,
        capacity_tiers=TIERS, capacity_batches=CAPACITY_N):
    import torch
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("run via H800 handoff guard")
    torch.backends.cuda.matmul.allow_tf32 = False
    dim, hkv = (256, 8) if layer == "sliding" else (512, 2)
    hq, dtype = 16, torch.bfloat16
    warm, repeats = 20, 100
    backends = (capacity_backend,) if capacity_backend else BACKENDS if candidate is None else (*BACKENDS, candidate)
    cases = tuple((f"n{n}_q{q}", (q,) * n) for q in capacity_tiers for n in capacity_batches) if capacity_backend else CASES
    prefixes = (fixed_prefix,) if capacity_backend else (64, 512, 2048)
    report = dict(layer=layer, dim=dim, kv_heads=hkv, q_heads=hq, warm=warm, repeats=repeats,
                  gpu=str(torch.cuda.get_device_properties(0).uuid), torch=str(torch.__version__),
                  cuda=torch.version.cuda, scope="resident aligned prepared BF16 op, includes output",
                  canvas=256, seed=6941, backends=backends, capacity_backend=capacity_backend, cases=[])
    with torch.inference_mode():
        for prefix in prefixes:
            encoder_keys = min(prefix, 1023) if layer == "sliding" else prefix
            for name, qs in cases:
                qgroups, reads, nslots = layout(qs, encoder_keys)
                # Equal-n/equal-S pairs reuse exactly the same Q and private K/V slabs.
                gen = torch.Generator(device="cuda").manual_seed(6941 + prefix + len(qs))
                def noise(*shape):
                    return torch.randn(shape, dtype=dtype, device="cuda", generator=gen)
                q = noise(sum(qs), hq, dim) * .25
                k = noise(nslots, hkv, dim) * .25
                v = noise(*k.shape)
                grouped = GroupedAttention(qgroups, reads, q.device)
                calls = {}
                for b in backends:
                    try:
                        calls[b] = grouped.prepare(b, hq, hkv, dim, dtype, scale=1.)
                    except Exception as exc:
                        report["failure"] = dict(layer=layer, backend=b, shape=name, prefix=prefix, stage="prepare",
                                                 error=f"{type(exc).__name__}: {exc}"[-2400:])
                        out.write_text(json.dumps(report, allow_nan=False))
                        raise
                ref = attention_reference(q, k, v, qgroups, reads)
                err = {}
                for b, fn in calls.items():
                    try:
                        err[b] = relative_error(fn(q, k, v), ref)
                    except Exception as exc:
                        report["failure"] = dict(layer=layer, backend=b, shape=name, prefix=prefix, stage="execute",
                                                 error=f"{type(exc).__name__}: {exc}"[-2400:])
                        out.write_text(json.dumps(report, allow_nan=False))
                        raise
                    if not 0 <= err[b] < .02:
                        report["failure"] = dict(layer=layer, backend=b, shape=name, prefix=prefix, stage="oracle",
                                                 error=str(err[b]))
                        out.write_text(json.dumps(report, allow_nan=False))
                        raise ValueError((name, layer, prefix, b, err[b]))
                events = {b: [] for b in calls}
                rng = random.Random(6941 + prefix)
                for it in range(warm + repeats):
                    keys = list(backends)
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
                depths = sorted({len(r) for r in reads})
                row = dict(name=name, prefix=prefix, visible_k=depths[0] if len(depths)==1 else depths, n=len(qs), S=sum(qs),
                           histogram=dict(Counter(qs)), q_per_request=qs, group_q=qgroups,
                           tail_open_requests=sum(q == 512 for q in qs), allocated_kv_slots=nslots,
                           pairs_all_heads=sum(g*len(r) for g,r in zip(qgroups,reads))*hq,
                           max_row_rel_l2=err, samples_us=times,
                           median_us={b: median(t) for b, t in times.items()},
                           p95_us={b: sorted(t)[math.ceil(.95*len(t))-1] for b, t in times.items()})
                report["cases"].append(row)
                out.write_text(json.dumps(report, allow_nan=False))
                print(name, layer, prefix, row["median_us"], flush=True)
                del ref, q, k, v, calls, fn


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layer", choices=("sliding", "full"))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--candidate", choices=CANDIDATES)
    modes.add_argument("--capacity-backend", choices=BACKENDS+CANDIDATES)
    modes.add_argument("--paired", action="store_true")
    p.add_argument("--prefix", type=int, default=512)
    p.add_argument("--tier", type=int, nargs="+", choices=(32, 64, 128, 256, 512))
    p.add_argument("--batch", type=int, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("use a fresh receipt")
    if args.prefix < 0 or (not (args.capacity_backend or args.paired) and args.prefix != 512):
        p.error("a non-default prefix requires a uniform or paired sweep and nonnegative prefix")
    if not args.capacity_backend and (args.tier or args.batch):
        p.error("tier and batch overrides require a uniform sweep")
    if args.batch and any(n < 1 for n in args.batch):
        p.error("batch sizes must be positive")
    if args.paired:
        run_paired(args.layer, args.out, args.prefix)
    else:
        run(args.layer, args.out, args.candidate, args.capacity_backend, args.prefix,
            sorted(set(args.tier)) if args.tier else TIERS,
            sorted(set(args.batch)) if args.batch else CAPACITY_N)
