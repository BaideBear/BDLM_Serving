"""Plan and optionally execute a LLaDA B32 synthetic attention workload grid."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import random
from statistics import median

from bdlm_serving.runtime.mixedq_capacity import TARGET_RATIOS, analyse_mixed_pair, analyse_sweep


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/mixedq/h800-capacity.csv"
ARCHIVE_RUNS = {512: "capacity-high-1796141883", 2048: "uniform-forward-1796141473",
                8192: "capacity-long-1796141757"}
TIERS = (4, 8, 16, 32, 64)
BLOCK, HQ, HKV, DIM = 32, 16, 4, 128
KV_BYTES = 2 * HKV * DIM * 2
LANES = ("head_only", "real_2b_geometry")
BACKENDS = ("sglang_triton", "flashinfer_fa2", "flashinfer_unified", "sgl_fa3", "sgl_fa4",
            "optimus_native_ragged_paged")
SCHEMA = "mixedq-llada-attention-shape-grid-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def archive_anchors(path=ARCHIVE):
    """Read separate forward runs; never join their duplicate n points."""
    points = {prefix: {} for prefix in ARCHIVE_RUNS}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if (row["scope"], row["backend"], row["shape"], row["metric"], row["unit"]) != (
                "T_fwd", "sglang_native_triton", "uniform_B32", "rows_per_sec", "Q_rows/s"
            ):
                continue
            prefix = int(row["prefix"])
            if row["run"] != ARCHIVE_RUNS.get(prefix):
                continue
            n, s, rate = int(row["n"]), int(row["actual_Q"]), float(row["value"])
            require(n > 0 and s == BLOCK * n and math.isfinite(rate) and rate > 0 and
                    n not in points[prefix] and len(row["sha256"]) == 64 and row["gpu_uuid"],
                    "invalid or duplicate archival forward point")
            points[prefix][n] = {"s": s, "rate": rate, "raw": row["raw"],
                                 "sha256": row["sha256"], "device": row["gpu_uuid"]}
    result = {}
    for prefix, by_n in points.items():
        measured = [by_n[n] for n in sorted(by_n)]
        identity = {(p["raw"], p["sha256"], p["device"]) for p in measured}
        require(len(identity) == 1, f"prefix {prefix}: missing or multiple source receipts")
        raw, checksum, device = next(iter(identity))
        peak = max(measured, key=lambda p: p["rate"])
        band = [p for p in measured if p["rate"] >= 0.9 * peak["rate"]]
        # Center the design on an actually measured point, not on an inferred knee.
        ref = band[len(band) // 2]
        result[prefix] = {
            "source_run": ARCHIVE_RUNS[prefix], "raw": raw, "raw_sha256": checksum,
            "device": device, "source_scope": "T_fwd", "observed_peak_s": peak["s"],
            "observed_peak_rate": peak["rate"], "max_observed_s": measured[-1]["s"],
            "observed_high_efficiency_s": [p["s"] for p in band], "ref_s": ref["s"],
            "band_rule": "observed >=90% of this run's measured peak; not capacity s_90",
            "anchor_kind": "exploratory_forward_transfer_not_attention_saturation",
        }
    return result


def histograms(n, q, lane):
    """Enumerate each feasible histogram once, solving the last two counts exactly."""
    require(lane in LANES and type(n) is int and 1 <= n <= 512 and q in TIERS,
            "invalid histogram cell")
    tiers = TIERS[:-1] if lane == "head_only" else TIERS

    def walk(i, left, work, counts):
        a, b = tiers[i:i + 2]
        if i == len(tiers) - 2:
            upper, remainder = divmod(work - left * a, b - a)
            if remainder == 0 and 0 <= upper <= left:
                yield (*counts, left - upper, upper)
            return
        lower = max(0, (left * b - work + (b - a) - 1) // (b - a))
        upper = min(left, (left * tiers[-1] - work) // (tiers[-1] - a))
        for count in range(lower, upper + 1):
            yield from walk(i + 1, left - count, work - count * a, (*counts, count))

    for raw in walk(0, n, n * q, ()):
        counts = raw if lane == "real_2b_geometry" else (*raw, 0)
        if sum(c != 0 for c in counts) > 1 and (lane == "head_only" or counts[-1] > 0):
            yield counts


def describe(counts, n, q):
    active = [i for i, count in enumerate(counts) if count]
    variance = sum(c * (tier - q)**2 for c, tier in zip(counts, TIERS)) / n
    top, remaining = 0, (n + 9) // 10
    for c, tier in reversed(list(zip(counts, TIERS))):
        take = min(remaining, c)
        top += take * tier
        remaining -= take
    stats = {
        "tiers": len(active), "cv": math.sqrt(variance) / q, "top10_share": top / (n * q),
        "entropy": -sum((c / n) * math.log2(c / n) for c in counts if c),
        "large_request_share": sum(counts[3:]) / n,
        "max_tier_fraction": counts[active[-1]] / n,
    }
    categories = {
        "neighbor": len(active) <= 3 and active[-1] - active[0] <= 2,
        "bimodal": bool(sum(counts[:2]) and sum(counts[3:])),
        "extreme_16_to_1": bool(counts[0] and counts[4]),
        "few_large": 0 < sum(counts[3:]) <= max(1, n // 4),
        "large_dominant": 2 * sum(counts[3:]) > n,
        "all_five": len(active) == 5,
    }
    return stats, categories


def select_histograms(n, q, lane, quota, seed):
    candidates = [(h, *describe(h, n, q)) for h in histograms(n, q, lane)]
    labels = ("neighbor", "bimodal", "extreme_16_to_1", "few_large", "large_dominant", "all_five")
    feasible = {label: sum(c[2][label] for c in candidates) for label in labels}
    if not candidates:
        return [], {"feasible_histograms": 0, "category_feasible": feasible, "category_selected": feasible}
    selected = {}

    def pick(label, key, eligible=lambda c: True):
        chosen = max((c for c in candidates if eligible(c)), key=key, default=None)
        if chosen is not None:
            selected.setdefault(chosen[0], []).append(label)

    pick("lowest_cv", lambda c: -c[1]["cv"])
    pick("max_cv", lambda c: c[1]["cv"])
    pick("max_top10_share", lambda c: (c[1]["top10_share"], c[1]["cv"]))
    pick("max_tiers", lambda c: (c[1]["tiers"], c[1]["entropy"]))
    for label in labels:
        pick(label, lambda c: (-c[1]["cv"] if label == "neighbor" else c[1]["entropy"]),
             lambda c: c[2][label])
    # Seeded sampling over histogram strata, not over request permutations.
    rng = random.Random(seed)
    buckets = {}
    for h, metrics, _ in candidates:
        key = tuple(int(metrics[k] * scale) for k, scale in
                    (("cv", 4), ("top10_share", 10), ("entropy", 2), ("max_tier_fraction", 4)))
        buckets.setdefault(key, []).append(h)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    while keys and len(selected) < min(quota, len(candidates)):
        next_keys = []
        for key in keys:
            bucket = buckets[key]
            while bucket and bucket[-1] in selected:
                bucket.pop()
            if bucket:
                selected[bucket.pop()] = ["stratified_sample"]
                if len(selected) == min(quota, len(candidates)):
                    break
                next_keys.append(key)
        keys = next_keys
    names = {h: (m, l) for h, m, l in candidates}
    return [(h, reasons, names[h][0]) for h, reasons in selected.items()], {
        "feasible_histograms": len(candidates),
        "category_feasible": feasible,
        "category_selected": {label: sum(names[h][1][label] for h in selected) for label in labels},
    }


def permutations(counts, seed, interleave):
    ascending = [q for q, c in zip(TIERS, counts) for _ in range(c)]
    options = [("ascending", ascending), ("descending", ascending[::-1])]
    rng = random.Random(seed)
    for _ in range(16):
        shuffled = ascending.copy()
        rng.shuffle(shuffled)
        if all(shuffled != order for _, order in options):
            options.append(("seeded", shuffled))
            break
    if interleave:
        folded = []
        left, right = 0, len(ascending) - 1
        while left <= right:
            folded.append(ascending[right])
            right -= 1
            if left <= right:
                folded.append(ascending[left])
                left += 1
        if all(folded != order for _, order in options):
            options.append(("interleaved", folded))
    return options


def groups(qs, prefix):
    """(request index, selected absolute positions, exclusive read end)."""
    require(type(prefix) is int and prefix >= 0 and prefix % BLOCK == 0 and bool(qs) and
            all(type(q) is int and q in TIERS for q in qs), "invalid B32 workload")
    for i, q in enumerate(qs):
        count = min(q, BLOCK)
        head = tuple(sorted(prefix + (5 * j + 3 + 7 * i) % BLOCK for j in range(count)))
        yield i, head, prefix + BLOCK
        if q == 2 * BLOCK:
            yield i, tuple(range(prefix + BLOCK, prefix + 2 * BLOCK)), prefix + 2 * BLOCK


def work(qs, prefix):
    head_end = prefix + BLOCK
    tail_rows = BLOCK * qs.count(2 * BLOCK)
    head_rows = sum(qs) - tail_rows
    pairs = HQ * (head_end * head_rows + (head_end + BLOCK) * tail_rows)
    return {
        "n": len(qs), "s_phys": sum(qs), "visible_pairs": pairs, "useful_flops": 4 * DIM * pairs,
        "unique_kv_bytes": (len(qs) * head_end + tail_rows) * KV_BYTES,
        "groups": len(qs) + tail_rows // BLOCK,
        "rows_by_visible_k": [[head_end, head_rows]] +
                             ([[head_end + BLOCK, tail_rows]] if tail_rows else []),
    }


def workload(prefix, q, qs, perm, histogram, metrics, reasons):
    uniform = [q] * len(qs)
    lane = "real_2b_geometry" if 64 in qs else "head_only"
    u, m = work(uniform, prefix), work(qs, prefix)
    require(u["s_phys"] == m["s_phys"] and
            (m["visible_pairs"] == u["visible_pairs"]) == (lane == "head_only"),
            "workload is not a same-n, same-S comparison")
    key = [prefix, q, qs]
    return {
        "pair_id": digest(key)[:20], "lane": lane, "prefix": prefix, "n": len(qs),
        "s": sum(qs), "uniform_q": uniform, "mixed_q": qs, "histogram": list(histogram),
        "permutation": perm, "strata": metrics, "selected_for": reasons,
        "uniform_work": u, "mixed_work": m,
        "expected_match": "strict_match" if lane == "head_only" else "semantic_partial_match",
    }


def make_grid(anchors, *, max_n=512, profile="core", seed=4179):
    require(type(max_n) is int and 2 <= max_n <= 512 and profile in ("core", "expanded"),
            "invalid grid profile or max_n")
    targets, cells, cases = [], {}, []
    for prefix, anchor in sorted(anchors.items()):
        ref = anchor["ref_s"]
        for q in (8, 16, 32):
            for ratio in TARGET_RATIOS:
                target = Fraction(ratio) * ref
                n = int(target / q + Fraction(1, 2))
                entry = {"prefix": prefix, "uniform_tier": q, "target_ratio": ratio,
                         "target_s": float(target)}
                if not 2 * q <= target <= max_n * q:
                    entry["status"] = "outside_design_n"
                else:
                    cells.setdefault((prefix, q, n), []).append(ratio)
                    entry.update(status="planned", n=n, s=n * q,
                                 actual_ratio=n * q / ref, rounding_gap_s=float(n * q - target))
                targets.append(entry)
    coverage = []
    ordered = sorted(cells, key=lambda k: (abs(Fraction(k[1] * k[2], anchors[k[0]]["ref_s"]) - 1), k))
    for prefix, q, n in ordered:
        relative = Fraction(q * n, anchors[prefix]["ref_s"])
        region = ("below" if relative < Fraction("0.85") else
                  "above" if relative > Fraction("1.25") else "near")
        for lane in LANES:
            quota = (48 if region == "near" else 24) if profile == "expanded" else 8
            cell_seed = int(digest([seed, prefix, q, n, lane])[:16], 16)
            shapes, audit = select_histograms(n, q, lane, quota, cell_seed)
            num_cases = 0
            for h, reasons, stats in shapes:
                orders = permutations(h, cell_seed ^ int(digest(h)[:16], 16),
                                      interleave="max_cv" in reasons or "max_top10_share" in reasons)
                for order, qs in orders:
                    cases.append(dict(workload(prefix, q, qs, order, h, stats, reasons),
                                      region=region, ref_s=anchors[prefix]["ref_s"],
                                      actual_ratio=float(relative)))
                    num_cases += 1
            coverage.append(dict(audit, prefix=prefix, uniform_tier=q, n=n, s=n * q,
                                 lane=lane, region=region, target_ratios=cells[prefix, q, n],
                                 selected_histograms=len(shapes), emitted_pairs=num_cases,
                                 status="planned" if shapes else "no_feasible_mixed_histogram"))
    return {"schema": SCHEMA, "seed": seed, "max_n": max_n, "profile": profile,
            "anchors": anchors, "targets": targets, "coverage": coverage, "pairs": cases}


def observed_work(qlens, reads):
    require(len(qlens) == len(reads), "group metadata length mismatch")
    by_k = Counter()
    unique = set()
    for q, read in zip(qlens, reads):
        by_k[len(read)] += q
        unique.update(read)
    pairs = HQ * sum(k * q for k, q in by_k.items())
    return {
        "s_phys": sum(qlens), "visible_pairs": pairs, "useful_flops": 4 * DIM * pairs,
        "unique_kv_bytes": len(unique) * KV_BYTES, "groups": len(qlens),
        "rows_by_visible_k": [[k, q] for k, q in sorted(by_k.items())],
    }


def adjudicate(case, uniform, mixed, *, work_evidence):
    """Apply capacity's gate only after checking the planned visibility stratum."""
    validate_case(case)
    for label, arm, qs in (("uniform", uniform, case["uniform_q"]),
                           ("mixed", mixed, case["mixed_q"])):
        expected = case[f"{label}_work"]
        require(arm["pair_id"] == case["pair_id"] and arm["actual_q"] == qs and
                all(arm.get(key) == value for key, value in expected.items()),
                f"{label} receipt shape or visibility differs from plan")
    result = analyse_mixed_pair(uniform, mixed, work_match_evidence=work_evidence)
    require(result["match"] == case["expected_match"],
            "pair did not meet the protocol's expected match classification")
    if case["lane"] == "real_2b_geometry":
        require(result["strict_ratio"] is None, "real Q64 must not enter the strict summary")
    return result


def validate_case(case):
    q, qs = case["uniform_q"], case["mixed_q"]
    require(bool(q) and len(set(q)) == 1 and q[0] in (8, 16, 32) and
            len(set(qs)) > 1, "invalid uniform/mixed arm")
    prefix = case["prefix"]
    require(type(prefix) is int and prefix >= 0 and prefix % BLOCK == 0 and
            all(type(value) is int and value in TIERS for value in qs),
            "invalid B32 workload")
    counts = tuple(qs.count(tier) for tier in TIERS)
    expected = workload(case["prefix"], q[0], qs, case["permutation"], counts, {}, [])
    for key in ("pair_id", "lane", "n", "s", "uniform_q", "histogram", "uniform_work",
                "mixed_work", "expected_match"):
        require(case[key] == expected[key], f"changed manifest field: {key}")


def pair_seeds(case, seed):
    inputs = [case["prefix"], case["uniform_q"], case["histogram"]]
    return seed ^ int(digest(inputs)[:8], 16), seed ^ int(case["pair_id"][:8], 16)


def run_pair(case, stratum, seed, warmup, repeats):
    import torch
    from torch.nn import functional as F
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    validate_case(case)
    prefix, n = case["prefix"], case["n"]
    head_end = prefix + BLOCK
    stride = head_end + (BLOCK if case["lane"] == "real_2b_geometry" else 0)
    # Each request owns disjoint pages; slot 0 stays invalid. Share the very same
    # immutable tensors between arms; the exact read lists enforce visibility.
    base = BLOCK
    input_seed, timing_seed = pair_seeds(case, seed)
    device, dtype = "cuda:0", torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(input_seed)

    def randn(shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    k, v = (randn((base + n * stride, HKV, DIM)) for _ in range(2))
    k[:base] = v[:base] = float("nan")
    # Tail KV exists only for requests in the explicit legal dual-block vector.
    if stride != head_end:
        for i, count in enumerate(case["mixed_q"]):
            if count != 2 * BLOCK:
                start = base + i * stride + head_end
                k[start:start + BLOCK] = v[start:start + BLOCK] = float("nan")
    q_bank = randn((n, stride - prefix, HQ, DIM))
    calls, arms, layouts = {}, {}, {}
    for label, qs in (("uniform", case["uniform_q"]), ("mixed", case["mixed_q"])):
        group_list = list(groups(qs, prefix))
        lengths = [len(pos) for _, pos, _ in group_list]
        reads = [list(range(base + i * stride, base + i * stride + end))
                 for i, _, end in group_list]
        meta = GroupedAttention(lengths, reads, device)
        observed = observed_work(meta.qlens, meta.reads)
        observed["n"] = n
        layouts[label] = [[i, list(pos), end] for i, pos, end in group_list]
        q = torch.cat([q_bank[i, [p - prefix for p in pos]] for i, pos, _ in group_list])
        op = meta.prepare(stratum["backend"], HQ, HKV, DIM, dtype, scale=DIM ** -0.5)

        def call(op=op, q=q):
            return op(q, k, v)

        actual = call()
        require(actual.shape == q.shape and actual.dtype == dtype and torch.isfinite(actual).all().item(),
                f"{label}: invalid native attention output")
        max_abs, min_cos, offset = 0.0, 1.0, 0
        # Independent per-request block mask, including deliberate head-to-tail
        # exclusion. The candidate receives no explicit mask.
        for i, count in enumerate(qs):
            live = head_end + (BLOCK if count == 2 * BLOCK else 0)
            pos = [p for owner, selected, _ in group_list if i == owner for p in selected]
            mask = (torch.arange(live, device=device)[None, :] < head_end) | (
                torch.tensor(pos, device=device)[:, None] >= head_end
            )
            start = base + i * stride
            oracle = F.scaled_dot_product_attention(
                q[offset:offset + count].float().transpose(0, 1),
                k[start:start + live].float().transpose(0, 1).repeat_interleave(HQ // HKV, 0),
                v[start:start + live].float().transpose(0, 1).repeat_interleave(HQ // HKV, 0),
                attn_mask=mask, is_causal=False,
            ).transpose(0, 1)
            trial = actual[offset:offset + count].float()
            require(torch.isfinite(oracle).all().item(), f"{label}: non-finite FP32 oracle")
            max_abs = max(max_abs, (trial - oracle).abs().max().item())
            min_cos = min(min_cos, F.cosine_similarity(trial.flatten(1), oracle.flatten(1)).min().item())
            offset += count
        require(math.isfinite(max_abs) and math.isfinite(min_cos) and max_abs <= .025 and
                min_cos >= .999, f"{label}: FP32 block mask gate failed ({max_abs=}, {min_cos=})")
        calls[label] = call
        arm = {
            **observed, "pair_id": case["pair_id"], "stratum": stratum, "status": "ok",
            "actual_q": list(qs), "nominal_q": list(qs),
            "legality_evidence": f"synthetic owned block ranges sha256:{digest(layouts[label])}",
            "correctness_evidence": "FP32 explicit mask versus native packed operator",
            "correctness": {"max_abs": max_abs, "min_row_cosine": min_cos},
        }
        if 64 in qs:
            arm["dual_block_evidence"] = (
                "synthetic open head/tail state, separate legal read ends and 32+32 real rows"
            )
        arms[label] = arm

    ordered = ["uniform", "mixed"]
    events, orders = {label: [] for label in ordered}, []
    rng = random.Random(timing_seed)
    # Balance which arm runs first over each two rounds.
    for phase, count in (("warmup", warmup), ("measure", repeats)):
        for step in range(count):
            if step % 2 == 0:
                rng.shuffle(ordered)
            else:
                ordered.reverse()
            if phase == "measure":
                orders.append(ordered[:])
            for label in ordered:
                if phase == "warmup":
                    calls[label]()
                else:
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    calls[label]()
                    end.record()
                    events[label].append((start, end))
        torch.cuda.synchronize()
    for label, arm in arms.items():
        raw = [start.elapsed_time(end) for start, end in events[label]]
        arm.update(samples_ms=raw, round_ids=list(range(repeats)), median_ms=median(raw),
                   timing_evidence=f"balanced CUDA event order sha256:{digest(orders)}")

    evidence = None
    if case["lane"] == "head_only":
        require(layouts["uniform"] and layouts["mixed"] and
                [(i, end) for i, _, end in layouts["uniform"]] ==
                [(i, end) for i, _, end in layouts["mixed"]],
                "head-only arms do not share the same request-ordered ranges")
        evidence = f"same resident K/V tensors and per-request ranges sha256:{digest(layouts)}"
    analysis = adjudicate(case, arms["uniform"], arms["mixed"], work_evidence=evidence)
    return {"pair_id": case["pair_id"], "status": "ok", "input_seed": input_seed,
            "timing_seed": timing_seed, "arms": arms,
            "orders": orders, "layouts": layouts, "comparison": analysis}


def execute(grid, args):
    require(grid["schema"] == SCHEMA, "wrong grid schema")
    require(len({c["pair_id"] for c in grid["pairs"]}) == len(grid["pairs"]),
            "duplicate pair ID in grid")
    cases = [c for c in grid["pairs"] if
             (args.prefix is None or c["prefix"] == args.prefix) and
             (args.lane is None or c["lane"] == args.lane) and
             (args.region is None or c["region"] == args.region) and
             (not args.pair_id or c["pair_id"] in args.pair_id)]
    require(cases and bool(args.limit or args.pair_id or args.all),
            "select at least one pair explicitly (--limit, --pair-id or --all)")
    require(set(args.pair_id or ()) <= {c["pair_id"] for c in cases},
            "unknown or filtered-out pair ID")
    require(args.warmup > 0 and args.repeat >= 3 and (args.limit is None or args.limit > 0),
            "invalid timing repetitions or limit")
    selected = cases[:args.limit]
    for case in selected:
        validate_case(case)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    require(visible not in ("", "-1") and "," not in visible,
            "set CUDA_VISIBLE_DEVICES to one authorized device")
    import torch

    require(torch.cuda.device_count() == 1 and "H800" in torch.cuda.get_device_name(0),
            "run this protocol on one explicitly visible H800")
    props = torch.cuda.get_device_properties(0)
    device = str(props.uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    packages = {}
    for name in ("sglang", "sgl-kernel", "triton", "flashinfer-python"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    with args.out.open("x") as output, torch.inference_mode():
        header = {"schema": SCHEMA, "grid_sha256": digest(grid),
                  "backend": args.backend, "device": device, "gpu_name": props.name,
                  "torch": str(torch.__version__), "cuda": torch.version.cuda, "packages": packages,
                  "warmup": args.warmup, "repeat": args.repeat,
                  "selected_pair_ids": [c["pair_id"] for c in selected]}
        print(json.dumps(header, allow_nan=False), file=output, flush=True)
        for case in selected:
            stratum = {
                "model": "llada21", "layer_type": "synthetic_decoder_geometry",
                "kv_tier": f"prefix-{case['prefix']}-{case['lane']}",
                "backend": args.backend, "device": device, "precision": "bf16",
                "graph_mode": "off", "cache_regime": "shared_between_arms_private_resident_warm",
                "workload_id": SCHEMA, "timing_scope": "attn", "timing_source": "cuda_event",
            }
            try:
                result = run_pair(case, stratum, grid["seed"], args.warmup, args.repeat)
            except (ValueError, RuntimeError, ImportError) as exc:
                result = {"pair_id": case["pair_id"],
                          "status": "oom" if isinstance(exc, torch.OutOfMemoryError) else "failed",
                          "error_type": type(exc).__name__, "reason": str(exc)[-4000:]}
                print(json.dumps(result, allow_nan=False), file=output, flush=True)
                if any(text in str(exc).lower() for text in
                       ("illegal memory access", "device-side assert", "misaligned address")):
                    raise
                continue
            print(json.dumps(result, allow_nan=False), file=output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="generate CPU-only planning manifest")
    plan.add_argument("--archive", type=Path, default=ARCHIVE)
    plan.add_argument("--seed", type=int, default=4179)
    plan.add_argument("--max-n", type=int, default=512)
    plan.add_argument("--profile", choices=("core", "expanded"), default="core")
    plan.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("run", help="execute a chosen manifest subset on one H800")
    run.add_argument("manifest", type=Path)
    run.add_argument("--backend", choices=BACKENDS, required=True)
    run.add_argument("--prefix", type=int)
    run.add_argument("--lane", choices=LANES)
    run.add_argument("--region", choices=("below", "near", "above"))
    run.add_argument("--pair-id", action="append")
    run.add_argument("--limit", type=int)
    run.add_argument("--all", action="store_true")
    run.add_argument("--warmup", type=int, default=50)
    run.add_argument("--repeat", type=int, default=200)
    run.add_argument("--out", type=Path, required=True)
    audit = commands.add_parser("audit-sweep", help="apply capacity audit to either model")
    audit.add_argument("manifest", type=Path)
    audit.add_argument("receipts", type=Path)
    audit.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        execute(json.loads(args.manifest.read_text()), args)
        return
    if args.command == "plan":
        result = make_grid(archive_anchors(args.archive), max_n=args.max_n, profile=args.profile,
                           seed=args.seed)
    else:
        manifest = json.loads(args.manifest.read_text())
        with args.receipts.open() as source:
            result = analyse_sweep(manifest, (json.loads(line) for line in source if line.strip()))
    with args.out.open("x") as output:
        json.dump(result, output, allow_nan=False, indent=None if args.command == "plan" else 2)
        output.write("\n")


if __name__ == "__main__":
    main()
