"""Paired H800 timings of prepared attention and the indexed resident path."""

import argparse
import importlib
import json
import math
import random
from contextlib import ExitStack, nullcontext
from functools import wraps
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from tools.mixedq_gemma_load_grid import attention_reference, relative_error, visible_work

FA = ("flashinfer_fa2", "sgl_fa3")
OPTIMUS = "optimus_native_ragged_paged"
LAYERS = {
    "llada21": (32, 16, 4, 128, 128**-0.5, (*FA, OPTIMUS)),
    "sliding": (256, 16, 8, 256, 1., FA),
    "full": (256, 16, 2, 512, 1., ("sglang_triton", OPTIMUS)),
}


def fixtures(layer, prefix):
    block = LAYERS[layer][0]
    small, mid, wide, dual = block // 8, block // 4, block // 2, 2 * block
    mixed = (small, block, mid, wide, dual, mid)
    n, large = (72, 448) if block == 32 else (24, 42)
    limit = 1023 if layer == "sliding" else prefix + 1
    aligned = min(prefix, limit)
    ragged = tuple(min(prefix * x // 12 + 1, limit) for x in (2, 4, 5, 7, 9, 12))
    return (
        ("light", (small,), (aligned,)),
        ("single_open", (dual,), (aligned,)),
        ("ragged_five", mixed, ragged),
        ("mixed_aligned", (block, wide, mid, mid) * (n // 4), (aligned,) * n),
        ("high_mixed", tuple(mixed[i % len(mixed)] for i in range(large)),
         tuple(ragged[i % len(ragged)] for i in range(large))),
    )


def matched_fixtures(layer, prefix):
    """Match B/4 and B/2 at fixed n, actual S, and exact visible KV slots."""
    block = LAYERS[layer][0]
    counts = (8, 32, 128, 256, 448, 704) if block == 32 else (8, 16, 24, 32, 40, 48)
    limit = 1023 if layer == "sliding" else prefix
    lengths = tuple(min(prefix*x//12+1, limit) for x in (2, 4, 5, 7, 9, 12))
    for n in counts:
        prefixes = tuple(lengths[(i//8) % len(lengths)] for i in range(n))
        for q in (block//4, block//2):
            if q == block//4:
                broad = (2*q, q//2, q, q//2) * 2
                skew = (block, *(q//2,)*6, q)
            else:
                broad = (block, q, q//2, q//2) * 2
                skew = (block, q//2, q//2, q, q, q, q, q)
            yield f"n{n}_q{q}", prefixes, {
                "uniform": (q,)*n, "broad": broad*(n//8), "skew": skew*(n//8),
            }


def geometry(budgets, prefixes, block):
    """Keep head and synthetic OPEN tail in one private, aligned slab."""
    if len(budgets) != len(prefixes) or not budgets:
        raise ValueError("each request needs its own visible prefix")
    groups, reads, writes = [], [], []
    base = 0
    for budget, prefix in zip(budgets, prefixes):
        if prefix < 0 or budget not in (block//8, block//4, block//2, block, 2*block):
            raise ValueError("invalid budget or prefix")
        head = base + prefix
        end = head + block
        q = min(budget, block)
        groups.append(q)
        reads.append(range(base, end))
        writes.extend(head + i * block // q for i in range(q))
        if budget == 2 * block:
            groups.append(block)
            reads.append(range(base, end + block))
            writes.extend(range(end, end + block))
            end += block
        base = ((end + 31) // 32) * 32
    return groups, reads, writes, base


def stats(values):
    return dict(p50_us=median(values), p95_us=sorted(values)[math.ceil(.95*len(values))-1])


def optimus_prepare_phases(prepare, baseline, iterations=5):
    """Instrument separate warm host calls. Primary paired samples stay unwrapped."""
    import torch
    from bdlm_serving.runtime import mixedq_optimus as optimus
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    targets = (
        ("source_audit", optimus, "audit_optimus_source"),
        ("source_bytes_and_callable", optimus, "_load_native_callable"),
        ("physical_pages", optimus, "native_page_block_ids"),
        ("metadata_tensorize", optimus.OptimusK3Contract, "tensorize"),
    )
    samples = {}
    for variant, implementation in (("legacy", baseline), ("loaded", GroupedAttention)):
        samples[variant] = []
        for _ in range(iterations):
            phases = {name: 0. for name, _, _ in targets}
            calls = {name: 0 for name in phases}

            def wrapped(name, original):
                def measure(*args, **kwargs):
                    start = perf_counter()
                    try:
                        return original(*args, **kwargs)
                    finally:
                        phases[name] += (perf_counter() - start) * 1e6
                        calls[name] += 1
                return measure

            torch.cuda.synchronize()
            with ExitStack() as stack:
                for name, owner, method in targets:
                    stack.enter_context(patch.object(owner, method, wrapped(name, getattr(owner, method))))
                start = perf_counter()
                op = prepare(OPTIMUS, implementation)
                submitted = perf_counter()
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) * 1e6
            del op
            samples[variant].append(dict(host_us=(submitted-start)*1e6, ready_us=elapsed,
                                         phase_host_us=phases, calls=calls))
    return samples


def prepare_case(layer, label, budgets, prefixes, *, baseline=None, resident=None, matched=False,
                 measure_optimus_phases=False, full_buckets=False, full_compact=False, include_optimus=False):
    import torch

    from bdlm_serving.runtime.mixedq_backends import GroupedAttention
    from bdlm_serving.runtime.mixedq_optimus import native_page_block_ids

    block, hq, hkv, dim, scale, backends = LAYERS[layer]
    if full_buckets or full_compact:
        backends = ("sglang_triton", "sglang_triton_bucketed")
    if full_compact:
        backends += ("sglang_triton_compact",)
    if include_optimus:
        backends += (OPTIMUS,)
    groups, reads, writes, slots = geometry(budgets, prefixes, block)
    device, dtype = torch.device("cuda"), torch.bfloat16
    if resident is None:
        resident = (torch.randn(sum(groups), hq, dim, device=device, dtype=dtype),
                    *(torch.randn(slots, hkv, dim, device=device, dtype=dtype) for _ in range(2)))
    q, k, v = resident
    if len(q) != sum(groups) or len(k) != slots:
        raise ValueError("matched arms must share the exact Q and resident allocation")
    dst = torch.tensor(writes, device=device)
    if matched:
        kn, vn = k.index_select(0, dst), v.index_select(0, dst)
    else:
        kn, vn = (torch.randn(len(writes), hkv, dim, device=device, dtype=dtype) for _ in range(2))
        k.index_copy_(0, dst, kn)
        v.index_copy_(0, dst, vn)
    expected = attention_reference(q, k, v, groups, reads, scale=scale)
    reverse = layer == "llada21" and len(budgets) > 1
    order = tuple(range(len(writes) - 1, -1, -1)) if reverse else ()
    device_order = torch.tensor(order, device=device) if reverse else None
    request_q = q.index_select(0, device_order) if reverse else q
    if reverse:
        expected = expected.index_select(0, device_order)

    def prepare(backend, metadata=GroupedAttention):
        return metadata(groups, reads, device).prepare(backend, hq, hkv, dim, dtype, scale=scale)

    def path(op=None, backend=None, metadata=GroupedAttention):
        write_slots = dst
        permutation = device_order
        if op is None:
            write_slots = torch.tensor(writes, device=device)
            if reverse:
                permutation = torch.tensor(order, device=device)
            op = prepare(backend, metadata)
        k.index_copy_(0, write_slots, kn)
        v.index_copy_(0, write_slots, vn)
        packed = request_q.index_select(0, permutation) if reverse else request_q
        result = op(packed, k, v)
        return result.index_select(0, permutation) if reverse else result

    arms, calls = {}, {}
    for backend in backends:
        if backend == OPTIMUS:
            try:
                for read in reads:
                    native_page_block_ids(read, 32)
            except ValueError as exc:
                arms[backend] = dict(status="unsupported_layout", error=str(exc))
                continue
        stage = "plan"
        try:
            op = prepare(backend)
            stage = "validation"
            k.index_fill_(0, dst, 0.)
            v.index_fill_(0, dst, 0.)
            actual = path(backend=backend)
            error = relative_error(actual, expected)
            if (not math.isfinite(error) or error > 0.03 or
                    not torch.equal(k.index_select(0, dst), kn) or
                    not torch.equal(v.index_select(0, dst), vn)):
                raise RuntimeError(f"post-write oracle or slot check failed, relative L2={error}")
            arms[backend] = dict(status="measured", max_row_rel_l2=error, writes_exact=True)
            if backend in ("sglang_triton_bucketed", "sglang_triton_compact"):
                unbucketed = path(backend="sglang_triton")
                if not torch.equal(actual, unbucketed):
                    raise RuntimeError(f"{backend} changed the output")
                arms[backend]["baseline_bitwise"] = True
            if baseline is not None:
                baseline_output = path(backend=backend, metadata=baseline)
                if not torch.equal(actual, baseline_output):
                    raise RuntimeError("metadata change altered the same-backend output")
                arms[backend]["baseline_bitwise"] = True
                if backend == OPTIMUS and measure_optimus_phases:
                    phases = optimus_prepare_phases(prepare, baseline)
                    if any(r["calls"]["source_audit"] != 1 or r["calls"]["source_bytes_and_callable"] != 1
                           for r in phases["legacy"]) or any(
                            r["calls"]["source_audit"] or r["calls"]["source_bytes_and_callable"]
                            for r in phases["loaded"]):
                        raise RuntimeError("Optimus source witness disagrees with the selected path")
                    arms[backend]["prepare_phases"] = phases
                calls[backend, "baseline_rebuild"] = lambda backend=backend: path(
                    backend=backend, metadata=baseline)
            calls[backend, "attn"] = lambda op=op: op(q, k, v)
            calls[backend, "reuse"] = lambda op=op: path(op=op)
            calls[backend, "rebuild"] = lambda backend=backend: path(backend=backend)
        except (RuntimeError, ValueError, ImportError) as exc:
            arms[backend] = dict(status=f"failed_{stage}", error=str(exc))
        finally:
            k.index_copy_(0, dst, kn)
            v.index_copy_(0, dst, vn)
    row = dict(layer=layer, shape=label, n=len(budgets), Q=budgets, visible_prefix=prefixes,
               groups=groups, read_intervals=[(r.start, r.stop) for r in reads], write_slots=writes,
               reverse_q=reverse, work=visible_work(groups, reads, hq, hkv, dim), arms=arms)
    if full_compact:
        from sglang.srt.layers.attention.triton_ops.extend_attention import _get_block_sizes_for_extend_attention

        _, _, _, tile, _, _ = _get_block_sizes_for_extend_attention(dim, dim)
        tiles = tuple((q + tile - 1) // tile for q in groups)
        row["q_tiles"] = dict(width=tile, rectangular_per_head=len(tiles)*max(tiles),
                              compact_per_head=sum(tiles), bucket_launches=len(set(tiles)))
    return row, calls, resident


def measure(cases, warm, repeat, rng):
    import torch

    calls = {(name, backend, scope): run for name, (_, runners) in cases.items()
             for (backend, scope), run in runners.items()}
    keys, samples = list(calls), {}
    for _ in range(warm):
        rng.shuffle(keys)
        for key in keys:
            calls[key]()
        torch.cuda.synchronize()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(repeat):
        rng.shuffle(keys)
        for key in keys:
            t = perf_counter()
            start.record()
            calls[key]()
            stop.record()
            stop.synchronize()
            wall = (perf_counter() - t) * 1e6
            samples.setdefault(key, []).append((start.elapsed_time(stop) * 1e3, wall))
    for (name, backend, scope), observations in samples.items():
        gpu, wall = zip(*observations)
        row, _ = cases[name]
        row["arms"][backend][scope] = dict(cuda=stats(gpu), wall=stats(wall), observations_us=observations)
    for row, _ in cases.values():
        row.update(warm=warm, repeat=repeat)


def run_cases(layer, prefix, warm, repeat, rng, baseline, matched, optimus_phases, full_buckets,
              full_compact=False, include_optimus=False):
    groups = ((label, prefixes, {"single": budgets}) for label, budgets, prefixes in fixtures(layer, prefix))
    if matched:
        groups = matched_fixtures(layer, prefix)
    for label, prefixes, budgets_by_arm in groups:
        resident, cases = None, {}
        for shape, budgets in budgets_by_arm.items():
            row, calls, resident = prepare_case(layer, label, budgets, prefixes, baseline=baseline,
                                                resident=resident, matched=matched,
                                                measure_optimus_phases=optimus_phases, full_buckets=full_buckets,
                                                full_compact=full_compact, include_optimus=include_optimus)
            cases[shape] = row, calls
        if matched:
            reference, _ = cases["uniform"]
            for shape, (row, _) in cases.items():
                if row["work"] != reference["work"] or row["read_intervals"] != reference["read_intervals"]:
                    raise ValueError(f"matched shape changed attention work: {layer} {label} {shape}")
                row.update(match="strict", distribution=shape)
        measure(cases, warm, repeat, rng)
        yield from (row for row, _ in cases.values())


def attention_partition(backend, mode):
    """Override only the installed kernel's KV partition policy during test binding."""
    if mode == "default":
        return nullcontext()
    if mode not in ("unsplit", "fixed"):
        raise ValueError(f"unknown KV partition test: {mode}")
    if backend == "flashinfer_fa2":
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper as wrapper

        plan = wrapper.plan
        policy = {"disable_split_kv": True} if mode == "unsplit" else {"fixed_split_size": 128}

        @wraps(plan)
        def fixed_plan(*args, **kwargs):
            return plan(*args, **kwargs, **policy)

        return patch.object(wrapper, "plan", fixed_plan)
    if backend == "sgl_fa3":
        from sgl_kernel import flash_attn

        run = flash_attn.flash_attn_with_kvcache
        splits = 1 if mode == "unsplit" else 2

        @wraps(run)
        def fixed_run(*args, **kwargs):
            return run(*args, **kwargs, num_splits=splits)

        return patch.object(flash_attn, "flash_attn_with_kvcache", fixed_run)
    raise ValueError(f"no partition control for {backend}")


def partition_cases(layer, prefix, warm, repeat, rng):
    """Isolate kernel arithmetic with identical physical Q/KV and a small oracle slice."""
    import torch

    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    block, hq, hkv, dim, scale, _ = LAYERS[layer]
    device, dtype = torch.device("cuda"), torch.bfloat16
    counts = (8, 128, 704) if layer == "llada21" else (8, 24, 48)
    for n in counts:
        for ragged in (False, True):
            width = block//8
            prefixes = ((prefix,)*n if not ragged else
                        tuple(max(1, prefix * (2 + (i % 11)) // 12 + 1) for i in range(n)))
            if layer == "sliding":
                prefixes = tuple(min(k, 1023) for k in prefixes)
            qs, reads, _, slots = geometry((width,)*n, prefixes, block)
            q = torch.randn(sum(qs), hq, dim, device=device, dtype=dtype)
            k, v = (torch.randn(slots, hkv, dim, device=device, dtype=dtype) for _ in range(2))
            sampled = (0, n//2, n-1)
            query = {i: q[i*width:(i+1)*width] for i in sampled}
            oracle = {i: attention_reference(query[i], k, v, (width,), (reads[i],), scale=scale)
                      for i in sampled}
            batch = GroupedAttention(qs, reads, device)
            standalone = {i: GroupedAttention((width,), (reads[i],), device) for i in sampled}
            shape = f"n{n}_q{width}_{'ragged' if ragged else 'uniform'}"
            arms, calls = {}, {}
            for backend in FA:
                for mode in ("default", "unsplit", "fixed"):
                    label = f"{backend}@{mode}"

                    def prepare(layout):
                        with attention_partition(backend, mode):
                            return layout.prepare(backend, hq, hkv, dim, dtype, scale=scale)

                    try:
                        run = prepare(batch)
                    except RuntimeError as exc:
                        if backend != FA[0] or mode != "fixed" or "Buffer overflow" not in str(exc):
                            raise
                        arms[label] = dict(status="workspace_overflow", error=str(exc))
                        continue
                    observed = run(q, k, v)
                    rows = []
                    for i in sampled:
                        solo = prepare(standalone[i])(query[i], k, v)
                        same_q = observed[i*width:(i+1)*width]
                        if not torch.isfinite(solo).all().item() or not torch.isfinite(same_q).all().item():
                            raise RuntimeError(f"nonfinite attention in {shape} {label} {i}")
                        rows.append(dict(index=i, visible=len(reads[i]), bitwise=torch.equal(same_q, solo),
                                         batch_vs_solo_max_row_rel_l2=relative_error(same_q, solo),
                                         batch_vs_oracle_max_row_rel_l2=relative_error(same_q, oracle[i]),
                                         solo_vs_oracle_max_row_rel_l2=relative_error(solo, oracle[i])))
                    arms[label] = dict(status="measured", sampled=rows)
                    calls[label, "attn"] = lambda op=run: op(q, k, v)
            row = dict(layer=layer, shape=shape, prefix=prefix, n=n, S=n*width, distribution="ragged" if ragged else "uniform",
                       mode="kv_partition_invariance", arms=arms)
            measure({shape: (row, calls)}, warm, repeat, rng)
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layer", choices=LAYERS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", type=int, default=512)
    p.add_argument("--warm", type=int, default=6)
    p.add_argument("--repeat", type=int, default=30)
    p.add_argument("--baseline-module", help="import GroupedAttention from an archived source revision")
    p.add_argument("--matched", action="store_true", help="interleave strict uniform, broad and skew shapes")
    p.add_argument("--optimus-phases", action="store_true", help="measure source and metadata preparation separately")
    p.add_argument("--full-buckets", action="store_true", help="pair direct and Q-bucketed SGLang Triton for Gemma full")
    p.add_argument("--full-compact", action="store_true", help="add the single-launch Q tile map to the full Triton comparison")
    p.add_argument("--include-optimus", action="store_true", help="run the pinned Optimus kernel on the same compatible layouts")
    p.add_argument("--kv-partition-invariance", action="store_true", help="compare batch and standalone under fixed KV partition")
    a = p.parse_args()
    if a.prefix < 1 or a.warm < 1 or a.repeat < 1:
        p.error("prefix, warm and repeat must be positive")
    if a.optimus_phases and (a.baseline_module is None or OPTIMUS not in LAYERS[a.layer][-1]):
        p.error("Optimus phase attribution requires an Optimus baseline module")
    if (a.full_buckets or a.full_compact) and (a.layer != "full" or a.baseline_module is not None):
        p.error("Q tile alternatives require the Gemma full layer and direct Triton control")
    if a.include_optimus and not (a.full_compact and a.matched):
        p.error("this Optimus comparison requires matched full compact tile shapes")
    if a.kv_partition_invariance and (a.layer == "full" or a.baseline_module or a.matched):
        p.error("KV partition isolation requires an FA2/FA3 layer with no other experiment mode")

    import torch

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("run via the H800 handoff guard")
    torch.backends.cuda.matmul.allow_tf32 = False
    seed = 20261203
    torch.manual_seed(seed)
    rng = random.Random(seed)
    baseline = importlib.import_module(a.baseline_module).GroupedAttention if a.baseline_module else None
    with torch.inference_mode(), a.out.open("w") as output:
        cases = (partition_cases(a.layer, a.prefix, a.warm, a.repeat, rng) if a.kv_partition_invariance else
                 run_cases(a.layer, a.prefix, a.warm, a.repeat, rng, baseline, a.matched,
                           a.optimus_phases, a.full_buckets, a.full_compact, a.include_optimus))
        for row in cases:
            print(json.dumps(dict(seed=seed, **row), allow_nan=False), file=output, flush=True)
            print(a.layer, row["shape"], row.get("distribution"),
                  {name: arm["status"] for name, arm in row["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
