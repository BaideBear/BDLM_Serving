"""Compare uniform and mixed-Q full decoder calls on fixed resident snapshots."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import random
import time
from collections import Counter
from contextlib import nullcontext
from itertools import chain
from pathlib import Path
from statistics import mean, median, pstdev
from types import SimpleNamespace
from unittest.mock import patch

from bdlm_serving.runtime.mixedq_plan import (
    MixedQReceipt, RequestReceipt, ResidentSlot, TailState, WriteSlot, build_plan,
)
from bdlm_serving.runtime.mixedq_timing import capture_host_nvtx


MATCHED_PREFIX_GROUP = 8


def workload(width, suite):
    """A fixed geometry grid. A full successor increases work and stays unpaired."""
    if suite == "seeds":
        yield from seed_workload(width)
        return
    ns = {"short": (4, 16, 32, 64, 128) if width == 32 else (4, 8, 12, 16, 24, 32),
          "near": (384, 512, 576, 640) if width == 32 else (24, 32, 40)}[suite]
    for n in ns:
        un = (width//2,) * n
        broad = (width, width//2, width//4, width//4) * (n//4)
        # Same total Q, a single big row group in a nearly uniform batch.
        skew = (width, width//4, width//4) + (width//2,) * (n-3)
        yield f"n{n}", {"uniform": un, "mixed": broad, "one_big": skew}
    if suite == "short":
        yield "five_tiers", {"mixed_2b": (width//8, width//4, width//2, width, 2*width)}
        yield "dual4", {"uniform_2b": (2*width,) * 4}
    else:
        total = 8 * width if width == 32 else 4 * width
        yield "cross_n", {f"n{total//q}_q{q}": (q,) * (total//q)
                          for q in (width, width//2, width//4, width//8)}
        draws = 80 if width == 32 else 8
        yield "near_five_tiers", {"mixed_2b": (width//8, width//4, width//2, width, 2*width) * draws}


def seed_workload(width):
    """Exact B1/C1 budget vectors from the plan, in units of B/8."""
    unit = width // 8
    rows = (
        (3, 8, ([16, 4, 4],)),
        (4, 4, ([8, 4, 2, 2],)),
        (4, 8, ([16, 8, 4, 4],)),
        (6, 8, ([16, 16, 8, 4, 2, 2],)),
        (8, 2, ([4, 4, 2, 2]+[1]*4, [8, 2]+[1]*6)),
        (8, 4, ([8, 8, 4, 4]+[2]*4, [16, 4, 4, 2, 2, 2, 1, 1])),
        (8, 8, ([16, 16, 8, 8]+[4]*4, [16]+[8]*5+[4]*2)),
        (16, 2, ([4]*4+[2]*4+[1]*8, [8]*2+[2]*2+[1]*12)),
        (16, 4, ([8]*4+[4]*4+[2]*8, [16]*2+[4]*4+[2]*6+[1]*4)),
        (16, 8, ([16]*6+[8]*2+[4]*2+[2]*2+[1]*4,)),
        (32, 2, ([4]*8+[2]*8+[1]*16, [8]*4+[2]*4+[1]*24)),
        (32, 4, ([8]*8+[4]*8+[2]*16, [16]*4+[8]*4+[4]*2+[2]*2+[1]*20)),
        (32, 8, ([16]*12+[8]*4+[4]*4+[2]*4+[1]*8,)),
        (64, 2, ([4]*16+[2]*16+[1]*32, [8]*8+[2]*8+[1]*48)),
        (64, 4, ([8]*16+[4]*16+[2]*32, [16]*8+[8]*8+[4]*4+[2]*4+[1]*40)),
        (64, 8, ([16]*24+[8]*8+[4]*8+[2]*8+[1]*16,)),
    )
    for n, uniform, alternatives in rows:
        arms = {"uniform": (uniform*unit,) * n}
        for index, values in enumerate(alternatives, 1):
            if len(values) != n or sum(values) != n*uniform:
                raise ValueError("B1 seed does not preserve request count and total Q")
            arms[f"mixed_{index}"] = tuple(q*unit for q in values)
        yield f"b1-n{n}-x{uniform}", arms

    arms = {f"uniform_n{32//q}": (q*unit,) * (32//q) for q in (16, 8, 4, 2, 1)}
    arms.update(mixed_n4=(16, 8, 4, 4), mixed_n8=(16, 4, 4, 2, 2, 2, 1, 1),
                mixed_n16=(4,)*4+(2,)*4+(1,)*8)
    for label in ("mixed_n4", "mixed_n8", "mixed_n16"):
        arms[label] = tuple(q*unit for q in arms[label])
    yield "c1-s4b", arms


def uniform_workload(tiers, batch_sizes):
    for n in batch_sizes:
        for q in tiers:
            yield f"uniform-q{q}-n{n}", {"uniform": (q,) * n}


def anchor_workload(width, cells, *, ragged=False):
    """Keep n and S fixed at a measured uniform cell while varying the Q distribution."""
    small, quarter, half = width//8, width//4, width//2
    dual_recipes = {
        quarter: (2*width, width, half, quarter) + (small,) * 22,
        half: (2*width, width, half, quarter, quarter, small, small, small, small),
        width: (2*width, 2*width, 2*width, width, half, quarter, small, small),
    }
    for n, q in cells:
        arms = {"uniform": (q,) * n}
        if ragged:
            one_big = (q, q//2, 2*q, q//2) + (q,) * (n-4)
            triple = (q//2, 2*q, q//2)
            broad = (q,) + triple * ((n-1)//3) + (q,) * ((n-1)%3)
            arms["one_big"] = one_big
            if broad != one_big:
                arms["broad"] = broad
        elif q in (quarter, half):
            motif = (2*q, q, q//2, q//2)
            arms["broad"] = motif * (n//4) + (q,) * (n%4)
            arms["one_big"] = (2*q, q//2, q//2) + (q,) * (n-3)
            if q == quarter and n >= 7:
                arms["mostly_small"] = ((width,) + (small,) * 6) * (n//7) + (q,) * (n%7)
        dual = dual_recipes[q]
        if len(dual) <= n:
            arms["five_tiers"] = dual + (q,) * (n-len(dual))
        if any(len(values) != n or sum(values) != n*q for values in arms.values()):
            raise ValueError("anchor arms must keep the uniform request count and total Q")
        yield f"anchor-n{n}-q{q}", arms


def parse_anchor(value):
    try:
        n, q = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected N:Q") from exc
    return n, q


def dense_anchor_workload(width, cells, quota, seed):
    """Assign distinct head-only histograms to groups of equal observed prefix length."""
    from tools.mixedq_shape_grid import TIERS, describe, histograms

    group = MATCHED_PREFIX_GROUP
    rng = random.Random(seed)
    for n, q in cells:
        groups = n // group
        # Eight groups already vary the histogram without enumerating the full large batch.
        template_size = min(groups, 8)
        normalized_q = q * 32 // width
        uniform = tuple(group if tier == normalized_q else 0 for tier in TIERS)
        motifs = [uniform, *histograms(group, normalized_q, "head_only")]
        templates = {(0,) * len(TIERS): ()}
        for _ in range(template_size):
            templates = {
                tuple(a + b for a, b in zip(total, motif)): (*assignment, motif)
                for total, assignment in templates.items() for motif in motifs
            }
        templates.pop(tuple(c * template_size for c in uniform), None)
        ordered = sorted(templates, key=lambda counts: (
            describe(counts, template_size * group, normalized_q)[0]["cv"], counts))
        if len(ordered) > quota:
            ordered = [ordered[round(i * (len(ordered) - 1) / (quota - 1))] for i in range(quota)]
        for start in range(0, len(ordered), 6):
            arms = {"uniform": (q,) * n}
            for index, counts in enumerate(ordered[start:start + 6], start=start + 1):
                assigned = list(templates[counts]) * (groups // template_size)
                assigned.extend([uniform] * (groups % template_size))
                rng.shuffle(assigned)
                rows = []
                for motif in assigned:
                    block = [tier * width // 32 for tier, c in zip(TIERS, motif) for _ in range(c)]
                    rng.shuffle(block)
                    rows.extend(block)
                rows.extend([q] * (n % group))
                arms[f"mixed_{index:02d}"] = tuple(rows)
            yield f"anchor-n{n}-q{q}-hist-{start // 6 + 1}", arms


def slots_positions(q, width, prefix, request_index):
    positions = sorted(prefix + (5*j+3+7*request_index) % width for j in range(min(q, width)))
    if q == 2*width:
        positions.extend(range(prefix+width, prefix+2*width))
    return tuple(positions)


def plan_for(qs, prefixes, slots, width, *, first=0, max_rows=8192):
    if not len(qs) == len(prefixes) == len(slots):
        raise ValueError("each request must own a prefix and a resident slab")
    gemma = width == 256
    if gemma:
        from bdlm_serving.runtime.mixedq_gemma import (
            GemmaReceipt, GemmaRequestReceipt, build_plan as gemma_plan,
        )

    reqs = []
    for i, (q, prefix, physical) in enumerate(zip(qs, prefixes, slots), first):
        dual = q == 2*width
        stop = prefix+width*(2 if dual else 1)
        pos = slots_positions(q, width, prefix, i)
        reqs.append((GemmaRequestReceipt if gemma else RequestReceipt)(
            request_id=f"grid-{i}", requested_q=q, query_positions=pos, block_start=prefix,
            prefix_end=prefix, head_end=prefix+width, kv_epoch=1,
            tail_state=TailState.OPEN if dual else TailState.CLOSED,
            tail_end=stop if dual else None,
            writes=tuple(WriteSlot(p, physical[p]) for p in pos),
            resident=tuple(ResidentSlot(p, physical[p], 1, read_only=p < prefix) for p in range(stop)),
        ))
    if gemma:
        return gemma_plan(GemmaReceipt(tuple(reqs), max_query_rows=max_rows))
    return build_plan(MixedQReceipt(tuple(reqs), max_query_rows=max_rows))


def geometry(plan, qs, width):
    if width == 32:
        groups = {"decoder": [(g.request_id, g.kind, len(g.query_positions), g.read.slots)
                              for g in plan.groups]}
    else:
        groups = {}
        for name in ("sliding_attention", "full_attention"):
            groups[name] = [(g.request_id, g.kind, len(g.query_positions),
                             next(r.visible_slots for r in g.layer_reads if r.layer_type == name))
                            for g in plan.groups]
    sizes = {name: [(rid, kind, n, len(s)) for rid, kind, n, s in rows] for name, rows in groups.items()}
    expected_rows = dict(zip((req.request_id for req in plan.receipt.requests), qs))
    for rows in sizes.values():
        actual_rows = Counter()
        for rid, _, n, _ in rows:
            actual_rows[rid] += n
        if actual_rows != expected_rows or len(actual_rows) != len(qs):
            raise RuntimeError("physical groups did not reconcile with per-request decoder rows")
    work = {name: dict(qk_pairs_per_head=sum(n*k for _, _, n, k in sizes[name]),
                       unique_slots=len(set(chain.from_iterable(s for _, _, _, s in rows))))
            for name, rows in groups.items()}
    layout = {name: [(rid, kind, s) for rid, kind, _, s in rows] for name, rows in groups.items()}
    record = dict(n=len(qs), actual_q=qs, S=sum(qs), work=work, groups=sizes)
    return record, layout


def observed_profiles(trace, width, *, turns=None):
    """Keep visible length, effective work and open-tail evidence from one service run."""
    raw = trace.read_bytes()
    validated = trace.with_suffix(".profile.json")
    receipt = json.loads((validated if validated.exists() else trace.with_suffix(".json")).read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if (receipt.get("status") not in ("pass", "timing_validated") or receipt.get("trace_sha256") != digest
            or (turns is None and not receipt.get("timed_iterations"))
            or receipt.get("family") != ("gemma" if width == 256 else "llada21")):
        raise ValueError("expected a sealed service trace of the requested model (timed for random draws)")
    tiers = (width//8, width//4, width//2, width, 2*width)
    result = {q: [] for q in tiers}
    selected = dict.fromkeys(turns or ())
    if turns is not None and (not selected or len(selected) != len(turns)):
        raise ValueError("exact replay requires distinct recorded decoder turns")
    rejected = 0
    waves = 0
    for line in raw.splitlines():
        event = json.loads(line)
        if event["kind"] != "decoder":
            continue
        waves += 1
        turn = event["turn"]
        if turns is not None and turn not in selected:
            continue
        active = []
        for req in event["groups"]:
            groups = sorted(req["parts"], key=lambda p: p["kind"])
            kinds = [p["kind"] for p in groups]
            if kinds not in (["head"], ["head", "tail"]):
                if turns is not None:
                    raise ValueError(f"turn {turn} contains a tail-only group outside the replay geometry")
                rejected += 1
                continue
            prefix = groups[0]["prefix"] if width == 256 else req["prefix"]
            q = tuple(g["q"] for g in groups)
            k = tuple(g["k"] for g in groups)
            canvas = (k[0]-prefix,) if len(k) == 1 else (k[0]-prefix, k[1]-k[0])
            if not all(0 < a <= b <= width for a, b in zip(q, canvas)):
                raise ValueError("observed block visibility cannot be reconstructed")
            if (req["offer"] not in tiers or not sum(q) == req["q"] <= req["offer"]
                    or (len(q) == 2 and req["offer"] != 2*width)):
                raise ValueError("observed Q does not reconcile with the budget and tail permission")
            sliding = tuple(g["sliding_k"] for g in groups) if width == 256 else None
            state = dict(prefix=prefix, q=q, k=k, canvas=canvas, sliding=sliding,
                         offer=req["offer"], turn=turn, rid=req["rid"])
            if turns is None:
                result[req["offer"]].append(state)
            else:
                active.append(state)
        if turns is not None:
            if selected[turn] is not None or not active or len({r["rid"] for r in active}) != len(active):
                raise ValueError(f"ambiguous request membership in decoder turn {turn}")
            selected[turn] = active
    if waves != receipt["stats"]["waves"]:
        raise ValueError("missing source waves")
    source = dict(source_path=f"{trace.parent.name}/{trace.name}", trace_sha256=digest,
                  source_status=receipt["status"], waves=waves)
    if turns is not None:
        missing = [turn for turn in turns if selected[turn] is None]
        if missing:
            raise ValueError(f"source trace has no decoder turns {missing}")
        return [selected[turn] for turn in turns], dict(source, selected_turns=turns)
    if not all(result.values()):
        raise ValueError("missing registered tiers")
    dual = [row for row in result[2*width] if len(row["q"]) == 2]
    if not dual:
        raise ValueError("there is no observed open two-block state")
    # This tier samples witnessed two-block states only. One-block fallback
    # observed at the same offer is counted but cannot witness opening.
    omitted_head_only = len(result[2*width])-len(dual)
    result[2*width] = dual
    return result, dict(source, rejected_tail_only=rejected, q2b_head_only_omitted=omitted_head_only,
                        states={q: len(v) for q,v in result.items()})


def optimus_forward_profiles(path):
    raw = path.read_bytes()
    frames = json.loads(raw)
    if not frames or len({frame["round"] for frame in frames}) != len(frames):
        raise ValueError("expected native Optimus forward shapes with distinct rounds")
    profiles, references = [], []
    for frame in frames:
        active = []
        for request in frame["requests"]:
            prefix, k = request["history"], request["visible_k"]
            positions = request["positions"]
            q = len(positions)
            if (request["width"] != 32 or prefix < 0 or prefix % 32 or not q
                    or positions != sorted(set(positions)) or not 0 <= positions[0] <= positions[-1] < 32
                    or k != prefix+positions[-1]+1 or len(request["query_ids"]) != q):
                raise ValueError("native Optimus shape is outside the aligned one-block replay contract")
            active.append(dict(prefix=prefix, q=(q,), k=(k,), canvas=(k-prefix,), offer=32,
                               sliding=None, turn=frame["round"], positions=positions, query_ids=request["query_ids"]))
        if len(active) != frame["n"] or sum(r["q"][0] for r in active) != frame["actual_q"]:
            raise ValueError("Optimus physical rows do not reconcile")
        profiles.append(active)
        references.append(dict(round=frame["round"], n=frame["n"], q=frame["actual_q"],
                               native_forward_wall_ms=frame["forward_wall_ms"]))
    return profiles, dict(shape_sha256=hashlib.sha256(raw).hexdigest(), references=references)


def sample_profiles(observations, n, seed):
    """Mix independent witnessed requests and keep their internal Q/K correlation."""
    rng = random.Random(seed)
    tiers = tuple(observations)
    schedule = list(tiers)
    rng.shuffle(schedule)
    # Draw every tier at least once in a five-request prefix of the stress
    # list; use random, balanced offers across the remaining requests.
    schedule.extend(rng.choices(tiers, k=max(0, n-len(schedule))))
    states = []
    for tier in schedule[:n]:
        choices = observations[tier]
        # Short contexts are primary: remove the longest 10% by head K within
        # each tier, without substituting an equal-length synthetic prefix.
        cut = sorted(s["k"][0] for s in choices)[math.ceil(.90*len(choices))-1]
        states.append(rng.choice([s for s in choices if s["k"][0] <= cut]))
    return states


def cross_concurrency_profiles(observations, width, cells, max_rows):
    """Vary n at fixed total Q and QK work using the same four prefix proportions."""
    tiers = (width//8, width//4, width//2, width)
    if any(n < 4 or n % 4 or q not in tiers or n*q > max_rows for n, q in cells):
        raise ValueError("cross-n needs four-way balanced batches with single-block tiers within the row limit")
    strata = Counter(n*q for n, q in set(cells))
    if any(count < 2 for count in strata.values()):
        raise ValueError("each cross-n total Q needs at least two distinct request counts")
    fully_visible = {s["prefix"]: s for rows in observations.values() for s in rows
                     if s["canvas"] == (width,) and s["sliding"] in (None, s["k"])}
    prefixes = sorted(fully_visible)
    short = prefixes[:math.ceil(len(prefixes)*.9)]
    if len(short) < 4:
        raise ValueError("need four distinct observed short prefixes with full head visibility")
    motif = [fully_visible[short[(len(short)-1)*i//3]] for i in range(4)]
    draws = [[dict(s, q=(q,), offer=q) for s in motif] * (n//4) for n, q in cells]
    return draws, [s["prefix"] for s in motif]


def anchor_prefix_cohort(observations, width, count, seed, *, equal_prefix_groups=False):
    """Condition short trace prefixes on exact visible-work matches."""
    rng = random.Random(seed)
    head = [row for states in observations.values() for row in states
            if row["canvas"] == (width,) and row["sliding"] in (None, row["k"])]
    tail = [row for row in observations[2*width] if row["canvas"] == (width, width)]
    if not head or not tail:
        raise ValueError("trace needs full head and witnessed dual-block physical ranges")

    def short(rows):
        cut = sorted(row["k"][0] for row in rows)[math.ceil(.90*len(rows))-1]
        return [row for row in rows if row["k"][0] <= cut], cut

    head, head_cut = short(head)
    tail, tail_cut = short(tail)
    source_by_prefix = {}
    for row in head:
        source_by_prefix.setdefault(row["prefix"], []).append(row)
    prefix_values = sorted(source_by_prefix)
    if equal_prefix_groups:
        if len(prefix_values) < 2:
            raise ValueError("dense matching requires distinct observed prefix lengths")
        distinct = rng.sample(prefix_values, min(count // MATCHED_PREFIX_GROUP, len(prefix_values)))
        source = []
        for i in range(count // MATCHED_PREFIX_GROUP):
            pool = source_by_prefix[distinct[i % len(distinct)]]
            source.extend(rng.choices(pool, k=MATCHED_PREFIX_GROUP))
        source.extend(rng.choices(head, k=count-len(source)))
        return source, dict(head_p90_k=head_cut, head_prefix_support=len(prefix_values),
                            equal_prefix_group=MATCHED_PREFIX_GROUP)
    triples = [(lo, (lo+hi)//2, hi) for i, lo in enumerate(prefix_values)
               for hi in prefix_values[i+1:] if (lo+hi)%2 == 0 and (lo+hi)//2 in source_by_prefix]
    if not triples:
        raise ValueError("short trace has no distinct arithmetic progression of fully visible prefixes")

    # Only the first request can receive 2B in the registered ragged anchors.
    source = [rng.choice(tail)]
    for _ in range((count-1)//3):
        source.extend(rng.choice(source_by_prefix[prefix]) for prefix in rng.choice(triples))
    source.extend(rng.choices(head, k=count-len(source)))
    return source, dict(head_p90_k=head_cut, tail_p90_head_k=tail_cut,
                        head_prefix_support=len(prefix_values), matched_triple_support=len(triples))


def reconstruct(profiles, slots, width, *, seed, max_rows):
    gemma = width == 256
    if gemma:
        from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, GemmaRequestReceipt

    rng = random.Random(seed)
    requests = []
    if len(profiles) != len(slots):
        raise ValueError("each observed request needs one private slot span")
    for i, (row, physical) in enumerate(zip(profiles, slots)):
        prefix = row["prefix"]
        dual = len(row["q"]) == 2
        selected, visible = [], list(range(prefix))
        if len(row["q"]) != len(row["canvas"]):
            raise ValueError("each query group needs its observed canvas extent")
        for block, (q, k) in enumerate(zip(row["q"], row["canvas"])):
            start = prefix+block*width
            if "positions" in row:
                keys = range(start, start+k)
                selected.extend(start+p for p in row["positions"])
            else:
                keys = rng.sample(range(start, start+width), k)
                selected.extend(sorted(rng.sample(keys, q)))
            visible.extend(sorted(keys))
        requests.append((GemmaRequestReceipt if gemma else RequestReceipt)(
            f"grid-{i}", min(row["offer"], 2*width if dual else width), tuple(selected),
            prefix, prefix+width, prefix, 1,
            tuple(WriteSlot(p, physical[p]) for p in selected),
            tuple(ResidentSlot(p, physical[p], 1, read_only=p < prefix) for p in visible),
            tail_state=TailState.OPEN if dual else TailState.CLOSED,
            tail_end=prefix+2*width if dual else None,
        ))
    return (GemmaReceipt if gemma else MixedQReceipt)(tuple(requests), max_query_rows=max_rows)


def logit_difference(candidate, reference):
    import torch

    relative_l2, max_abs = [], []
    for actual, expected in zip(candidate.split(16), reference.split(16), strict=True):
        baseline = expected.float()
        delta = actual.float() - baseline
        relative_l2.append((delta.norm(dim=-1) / baseline.norm(dim=-1).clamp_min(1e-12)).cpu())
        max_abs.append(delta.abs().amax().item())
    errors = torch.cat(relative_l2)
    return dict(row_relative_l2_p50=errors.median().item(),
                row_relative_l2_p95=torch.quantile(errors, .95).item(),
                logit_max_abs=max(max_abs))


def compare_gemma_expert_layers(fixture, forward):
    """Use HF's actual hidden rows and routing values for isolated expert checks."""
    from integrations.sglang.gemma_expert_groups import _fused_tanh

    captures = {}
    layers = fixture.model.model.decoder.layers
    hooks = []
    try:
        for i in (0, len(layers)//2, len(layers)-1):
            module = layers[i].experts

            def capture(mod, args, output, *, layer=i):
                captures[layer] = (mod, args, output)

            hooks.append(module.register_forward_hook(capture))
        forward()
    finally:
        for hook in hooks:
            hook.remove()
    if len(captures) != len(hooks):
        raise RuntimeError("expected expert inputs and reference outputs at all selected decoder layers")
    return {i: logit_difference(_fused_tanh(module, *args), ref)
            for i, (module, args, ref) in captures.items()}


def full_logits_digest(logits):
    import torch

    digest = hashlib.sha256()
    for chunk in logits.split(128):
        if not torch.isfinite(chunk).all().item():
            raise RuntimeError("nonfinite reconstructed replay")
        raw = chunk.contiguous().view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def replay_gemma_head(capture, decoder_rows, output):
    """Re-run the full head on actual captured hidden rows after releasing decoder KV."""
    import torch

    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaPackedDecoder

    (cell,) = decoder_rows
    (expected,) = (arm["logits_sha256"] for route, arm in cell["arms"].items()
                   if route.endswith("~shared/uniform") and arm["status"] == "measured")
    decoder = GemmaPackedDecoder.__new__(GemmaPackedDecoder)
    decoder.model = SimpleNamespace(lm_head=capture["head"])
    decoder.softcap = capture["softcap"]
    hidden = capture["hidden"].to(decoder.model.lm_head.weight.device)
    if hidden.shape[0] != cell["S"]:
        raise ValueError("captured head rows differ from the complete decoder")

    variants = {}
    with torch.inference_mode():
        for policy in ("baseline", "shared"):
            decoder.logit_storage = policy
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            logits = decoder._project_logits(hidden)
            end.record()
            end.synchronize()
            peak = torch.cuda.max_memory_allocated()
            digest = full_logits_digest(logits)
            variants[policy] = dict(logits_sha256=digest, matches_full_shared_decoder=(digest == expected),
                                    start_allocated_bytes=before, peak_allocated_bytes=peak,
                                    cuda_ms=start.elapsed_time(end))
            del logits
    with output.open("x") as out:
        json.dump(dict(schema="gemma-head-storage-replay-v1", gpu_uuid=cell["gpu_uuid"],
                       prefix=cell["prefix"], n=cell["n"], q=cell["nominal_q"], hidden_shape=list(hidden.shape),
                       full_shared_decoder_logits_sha256=expected, variants=variants), out, indent=2)
    if not all(arm["matches_full_shared_decoder"] for arm in variants.values()):
        raise RuntimeError("isolated Gemma head differs from the complete shared-storage decoder")


def metadata_replay(fixture, width, routes, args, rebuild_plan, plan, qs, restore, clock, rng):
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    owner = importlib.import_module("bdlm_serving.runtime." +
                                   ("mixedq_gemma_packed" if width == 256 else "mixedq_srt"))
    legacy = args.metadata_baseline.GroupedAttention
    variants = {"legacy": legacy, "backend_owned": GroupedAttention}
    check_slots = width == 256 and args.match_at
    digests, calls, writes, samples = {}, {}, {}, {}
    pointers = tuple(t.data_ptr() for layer in fixture.bank._slabs for t in layer) if check_slots else ()
    for route in routes:
        digests[route] = {}
        calls[route] = {}
        writes[route] = {}
        for name, implementation in variants.items():
            calls[route][name] = 0

            def witnessed(*inputs):
                calls[route][name] += 1
                return implementation(*inputs)

            restore()
            with patch.object(owner, "GroupedAttention", witnessed):
                forward = fixture.bind_plan(plan, qs, route)
                logits = forward(return_logits=True)
                digests[route][name] = full_logits_digest(logits)
            del forward, logits
            if check_slots:
                writes[route][name] = fixture.write_digest(plan)
        if len(set(calls[route].values())) != 1 or not calls[route]["legacy"]:
            raise RuntimeError(f"metadata arms disagree about preparing attention on {route}: {calls[route]}")
        if len(set(digests[route].values())) != 1:
            raise RuntimeError(f"building backend-owned metadata changed full logits on {route}")
        if check_slots and len(set(writes[route].values())) != 1:
            raise RuntimeError(f"metadata preparation changed the selected KV writes on {route}")
        samples[route] = {name: [] for name in variants}
    order = [(route, name) for route in routes for name in variants]
    for rep in range(args.warmup + args.repeats * args.rounds):
        rng.shuffle(order)
        for slot, (route, name) in enumerate(order):
            restore()
            clock.stream.synchronize()
            with patch.object(owner, "GroupedAttention", variants[name]):
                clock.begin()
                selected = rebuild_plan()
                plan_done = time.perf_counter_ns()
                forward = fixture.bind_plan(selected, qs, route)
                bind_done = time.perf_counter_ns()
                clock.call(forward)
                sample = clock.finish()
            del forward
            if rep >= args.warmup:
                samples[route][name].append(dict(
                    sample, repeat=rep-args.warmup, order=slot,
                    plan_wall_ms=(plan_done-clock.start_ns)/1e6,
                    bind_wall_ms=(bind_done-plan_done)/1e6))
    result = dict(metadata_samples=samples, metadata_logit_sha256=digests, metadata_prepare_calls=calls)
    if check_slots:
        if tuple(t.data_ptr() for layer in fixture.bank._slabs for t in layer) != pointers:
            raise RuntimeError("paired metadata benchmark changed the resident slab addresses")
        result.update(metadata_writes_sha256=writes, same_kv_backing=True)
    return result


def fixed_address_graph_replay(fixture, plan, qs, route, restore, config, args, rng):
    """Compare one already-bound launch; KV reset and graph capture are not timed."""
    import torch

    eager = fixture.bind_plan(plan, qs, route)
    ids = eager.graph_input_ids
    run = with_llada_moe_config(eager, config) if config else eager
    stream = torch.cuda.current_stream(fixture.runner.device)
    side = torch.cuda.Stream(device=fixture.runner.device)
    graph = torch.cuda.CUDAGraph()
    start = time.perf_counter_ns()
    side.wait_stream(stream)
    with torch.cuda.stream(side):
        for _ in range(max(args.warmup, 3)):
            restore()
            run()
    side.synchronize()
    with torch.cuda.graph(graph, stream=side):
        output = run(return_logits=True)
    stream.wait_stream(side)
    capture_wall_ms = (time.perf_counter_ns() - start) / 1e6

    writes = ids.new_tensor(plan.writes.slots)
    # Check both the original token IDs and different IDs written into the same input address.
    original = ids.clone()
    changed = (original + 1).remainder(fixture.vocab)
    audits = []
    for values in (original, changed):
        ids.copy_(values)
        restore()
        reference = run(return_logits=True)
        written = [buf.index_select(0, writes) for buf in fixture.buffers]
        restore()
        graph.replay()
        top1_matches = torch.equal(output.argmax(dim=-1), reference.argmax(dim=-1))
        kv_matches = all(torch.equal(buf.index_select(0, writes), expected)
                         for buf, expected in zip(fixture.buffers, written, strict=True))
        if not top1_matches or not kv_matches or not torch.equal(output, reference):
            difference = logit_difference(output, reference)
            raise RuntimeError(f"fixed-address replay differs: logits={difference}, "
                               f"top1_matches={top1_matches}, kv_matches={kv_matches}")
        audits.append(dict(bitwise_logits=True, bitwise_written_kv=True, top1_matches=True))
        del reference, written
    ids.copy_(original)
    samples = {label: [] for label in ("bound_eager", "graph_replay")}
    for repeat in range(args.repeats * args.rounds):
        order = [("bound_eager", run), ("graph_replay", graph.replay)]
        rng.shuffle(order)
        for label, launch in order:
            restore()
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            stream.synchronize()
            start = time.perf_counter_ns()
            events[0].record(stream)
            launch()
            events[1].record(stream)
            submit = time.perf_counter_ns()
            events[1].synchronize()
            samples[label].append(dict(repeat=repeat, cuda_ms=events[0].elapsed_time(events[1]),
                                       submit_ms=(submit-start)/1e6,
                                       synchronized_wall_ms=(time.perf_counter_ns()-start)/1e6))
    return dict(graph_audits=audits, samples=samples, capture_wall_ms=capture_wall_ms,
                attention_route=route, padded_rows=0)


def replay_bench(fixture, profiles, width, routes, args, report, out, *, moe_configs=None,
                 reference_moe_configs=None):
    import torch

    from bdlm_serving.runtime.mixedq_timing import WaveTiming

    if width == 256:
        from bdlm_serving.runtime.mixedq_gemma import build_plan as planner
    else:
        planner = build_plan
    bench_clock = WaveTiming(fixture.runner.device)
    stream = torch.cuda.current_stream(fixture.runner.device)
    rng = random.Random(args.seed)
    full_draw = args.trace_turns is not None or args.profile_cross_n is not None or args.optimus_shapes is not None
    batch_sizes = [len(profiles)] if full_draw else args.batch_sizes
    for n in batch_sizes:
        active = profiles[:n]
        qs = [sum(s["q"]) for s in active]
        receipt = reconstruct(active, fixture.slots[:n], width, seed=args.seed, max_rows=args.max_rows)
        row = dict(report, n=n, S=sum(qs), actual_q=qs, source_states=active)
        if args.trace_turns is not None or args.optimus_shapes:
            row["source_turn"] = active[0]["turn"]
        if row["S"] > args.max_rows:
            print(json.dumps(dict(row, status="planner_limit")), file=out, flush=True)
            continue
        plan = planner(receipt)
        work, layout = geometry(plan, qs, width)
        for layer, seen in work["groups"].items():
            expected = [(f"grid-{i}", ("head","tail")[j], q,
                         (s["sliding"] if layer == "sliding_attention" else s["k"])[j])
                        for i, s in enumerate(active) for j, q in enumerate(s["q"])]
            if expected != seen:
                raise RuntimeError(f"reconstructed {layer} lengths differ from real shape anchors")
        layout_digest = hashlib.sha256(json.dumps(dict(layout=layout, writes=plan.writes.slots,
                                                       positions=plan.writes.positions)).encode()).hexdigest()
        restore = fixture.snapshot(plan)
        if args.compare_attention_metadata:
            try:
                row.update(metadata_replay(fixture, width, routes, args, lambda: planner(receipt), plan,
                                           qs, restore, bench_clock, rng))
                row["status"] = "measured"
            except torch.OutOfMemoryError as exc:
                row.update(status="oom", error=str(exc))
                torch.cuda.empty_cache()
            row.update(scope="reconstructed plan, bind, model and device completion",
                       layout_sha256=layout_digest, work=work["work"],
                       peak_allocated_bytes=torch.cuda.max_memory_allocated())
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
            print("metadata profile", n, row["S"], row["status"], flush=True)
            continue
        selected_configs = {}
        for label, configs in (("native_config", moe_configs), ("native_default", reference_moe_configs)):
            if configs:
                anchor = min(configs, key=lambda q: abs(q - row["S"]))
                selected_configs[label] = configs[anchor]
                field = "llada_moe_config" if label == "native_config" else "llada_moe_reference_config"
                row[field] = dict(anchor_q=anchor, config=configs[anchor])

        if args.compare_fixed_address_graph:
            configs = moe_configs or {}
            config = configs[min(configs, key=lambda q: abs(q-row["S"]))] if configs else None
            row.update(scope="already-bound decoder only; fixed addresses and attention metadata",
                       graph="fixed_address_pair", layout_sha256=layout_digest, work=work["work"])
            try:
                row.update(fixed_address_graph_replay(fixture, plan, qs, args.compare_fixed_address_graph,
                                                       restore, config, args, rng), status="measured")
            except RuntimeError as exc:
                row.update(status="graph_failed", error=str(exc))
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
                raise
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
            continue

        def bind(selected_plan, route):
            if not selected_configs:
                return fixture.bind_plan(selected_plan, qs, route)
            attention, moe = route.split("@", 1)
            forward = fixture.bind_plan(selected_plan, qs, attention)
            return with_llada_moe_config(forward, selected_configs[moe]) if moe in selected_configs else forward

        arms = {route: [] for route in routes}
        reuse = {route: [] for route in routes} if args.compare_plan_reuse else None
        if reuse is not None:
            rebuilt = planner(receipt)
            if rebuilt != plan:
                raise RuntimeError("identical receipt produced a different physical query or KV plan")
        checks, comparisons, reference = {}, {}, None
        status = "measured"
        try:
            for route in routes:
                restore()
                logits = bind(plan, route)(return_logits=True)
                if not all(torch.isfinite(x).all().item() for x in logits.split(32)):
                    raise RuntimeError("nonfinite reconstructed replay")
                checks[route] = logits.argmax(dim=-1).tolist()
                if args.compare_gemma_moe or moe_configs:
                    if reference is None:
                        reference = logits
                    else:
                        comparisons[route] = dict(logit_difference(logits, reference),
                            top1_different=sum(a != b for a, b in zip(checks[routes[0]], checks[route], strict=True)))
                del logits
                if reuse is not None:
                    restore()
                    logits = fixture.bind_plan(rebuilt, qs, route)(return_logits=True)
                    if (not all(torch.isfinite(x).all().item() for x in logits.split(32))
                            or logits.argmax(dim=-1).tolist() != checks[route]):
                        raise RuntimeError("same-backend rebuild and reuse disagree on replay top-1")
                    del logits
            del reference
            for rep in range(args.warmup+args.repeats*args.rounds):
                order = [(route, cached) for route in routes for cached in ((False, True) if reuse is not None else (False,))]
                rng.shuffle(order)
                for slot, (route, cached) in enumerate(order):
                    restore()
                    stream.synchronize()
                    bench_clock.begin()
                    selected = plan if cached else planner(receipt)
                    if reuse is not None:
                        plan_done = time.perf_counter_ns()
                    run = bind(selected, route)
                    if reuse is not None:
                        bind_done = time.perf_counter_ns()
                    if args.optimus_shapes:
                        stream.synchronize()
                        forward_start = time.perf_counter_ns()
                    bench_clock.call(run)
                    if args.optimus_shapes:
                        stream.synchronize()
                        synchronized_forward_ms = (time.perf_counter_ns()-forward_start)/1e6
                    if reuse is not None:
                        submit_done = time.perf_counter_ns()
                    sample = bench_clock.finish()
                    if rep >= args.warmup:
                        if args.optimus_shapes:
                            sample["synchronized_forward_wall_ms"] = synchronized_forward_ms
                        if reuse is not None:
                            sample.update(plan_wall_ms=(plan_done-bench_clock.start_ns)/1e6,
                                          bind_wall_ms=(bind_done-plan_done)/1e6,
                                          forward_submit_wall_ms=(submit_done-bind_done)/1e6,
                                          forward_wait_wall_ms=sample["iteration_wall_ms"]
                                          -(submit_done-bench_clock.start_ns)/1e6)
                        (reuse if cached else arms)[route].append(dict(sample, repeat=rep-args.warmup, order=slot))
        except torch.OutOfMemoryError as exc:
            status = "oom"
            row["error"] = str(exc)
            torch.cuda.empty_cache()
        row.update(status=status, scope="reconstructed plan, bind, model and device completion",
                   layout_sha256=layout_digest, work=work["work"], samples=arms,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if reuse is not None:
            row["plan_reuse_samples"] = reuse
        if status == "measured" and args.compare_gemma_moe:
            row["logit_comparisons"] = comparisons
            group_count = sum(len(s["q"]) for s in active)
            row["decoder_expert_dispatch_calls"] = {
                route: (30 * group_count if route.endswith("@hf_grouped") else 30) for route in routes
            }
        elif status == "measured" and moe_configs:
            row["logit_comparisons"] = comparisons
            row["llada_moe_profiles"] = {}
            for route in routes:
                restore()
                row["llada_moe_profiles"][route] = profile_llada_moe(fixture.runner, bind(plan, route))
        elif status == "measured":
            a, b = routes
            row["top1_different"] = sum(i != j for i,j in zip(checks[a], checks[b], strict=True))
        if status == "measured" and args.profile_llada_moe:
            restore()
            row["llada_moe_profile"] = profile_llada_moe(fixture.runner, fixture.bind_plan(plan, qs, routes[0]))
        if status == "measured" and args.gemma_moe_layer_check:
            restore()
            row["same_input_expert_layer_error"] = compare_gemma_expert_layers(
                fixture, fixture.bind_plan(plan, qs, routes[0]))
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
        print("profile", n, row["S"], status, {r: round(median(s["iteration_wall_ms"] for s in v), 2)
                                             for r,v in arms.items() if v}, flush=True)


def profile_llada_moe(runner, forward):
    """Separately instrument one repeated forward for decoder MoE attribution."""
    import torch

    from sglang.srt.models.llada2 import LLaDA2MoeSparseMoeBlock

    layers = [layer.mlp for layer in runner.model.model.layers if isinstance(layer.mlp, LLaDA2MoeSparseMoeBlock)]
    if not layers:
        raise RuntimeError("no SGLang LLaDA MoE layers to attribute")
    stream = torch.cuda.current_stream(runner.device)
    clock = lambda: torch.cuda.Event(enable_timing=True)
    layer_clocks = [(clock(), clock()) for _ in layers]
    full_begin, full_end = clock(), clock()
    for begin, end in (*layer_clocks, (full_begin, full_end)):
        begin.record(stream)
        end.record(stream)
    stream.synchronize()
    hooks = []
    try:
        for layer, (begin, end) in zip(layers, layer_clocks, strict=True):
            hooks.append(layer.register_forward_pre_hook(lambda _m, _x, ev=begin: ev.record(stream)))
            hooks.append(layer.register_forward_hook(lambda _m, _x, _y, ev=end: ev.record(stream)))
        full_begin.record(stream)
        forward()
        full_end.record(stream)
        full_end.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
    return dict(full_forward_ms=full_begin.elapsed_time(full_end),
                sparse_moe_layer_ms=[begin.elapsed_time(end) for begin, end in layer_clocks],
                expert_implementations=sorted({type(layer.experts).__name__ for layer in layers}))


def with_llada_moe_config(forward, config):
    """Change only SGLang's native MoE tiles, within this single-threaded probe."""
    from sglang.srt.layers.moe.fused_moe_triton import override_config

    def run(**kwargs):
        override = override_config(config)
        override.__enter__()
        try:
            return forward(**kwargs)
        finally:
            # The pinned context manager does not restore after an injected exception.
            override.__exit__(None, None, None)

    return run


def require_match(work, *, cross_n=False):
    if cross_n:
        rows = [rec for rec, _ in work.values()]
        q_work = {(r["S"], tuple(w["qk_pairs_per_head"] for w in r["work"].values())) for r in rows}
        if len(q_work) != 1 or len({r["n"] for r in rows}) != len(rows):
            raise ValueError("cross-n comparison needs one fixed total Q and visible QK work")
        return "cross_n"
    if "uniform" not in work:
        return "unmatched"
    base, layout = work["uniform"]
    for shape, (record, observed) in work.items():
        for key in ("n", "S", "work"):
            if record[key] != base[key] or observed != layout:
                raise ValueError(f"{shape} is not matched by actual Q and physical visible KV")
    return "strict"


def match_seeds(work):
    if "uniform" not in work:
        if len({row[0]["S"] for row in work.values()}) != 1 or len({row[0]["n"] for row in work.values()}) < 2:
            raise ValueError("C1 requires one total Q with distinct request counts")
        return {kind: "cross_n" for kind in work}
    base, addresses = work["uniform"]
    classes = {}
    for kind, (record, layout) in work.items():
        if any(record[key] != base[key] for key in ("n", "S")):
            raise ValueError("B1 requires fixed request count and actual total Q")
        strict = record["work"] == base["work"] and layout == addresses
        classes[kind] = "strict" if strict else "semantic_partial"
    return classes


def metrics(samples):
    return dict(median_ms=median(samples), p95_ms=sorted(samples)[math.ceil(.95*len(samples))-1],
                mean_ms=mean(samples), std_ms=pstdev(samples))


class TimedCellOOM(RuntimeError):
    def __init__(self, arm, phase, error):
        super().__init__(error)
        self.arm = arm
        self.phase = phase


def time_cell(arms, *, rounds, warmup, repeats, seed, nvtx_label=None):
    import torch

    rng = random.Random(seed)
    stream = torch.cuda.current_stream()
    samples = {a: [] for a in arms}
    for _ in range(rounds):
        order = list(arms)
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(len(arms)*repeats)]
        for begin, end in events:
            begin.record(stream)
            end.record(stream)
        stream.synchronize()
        seen = []
        for rep in range(warmup+repeats):
            rng.shuffle(order)
            for arm in order:
                restore, invoke = arms[arm]
                phase = "restore"
                try:
                    restore()
                    phase = "warmup" if rep < warmup else "timed_forward"
                    if rep < warmup:
                        invoke()
                    else:
                        begin, end = events[len(seen)]
                        region = (torch.cuda.nvtx.range(f"mixedq-forward|{nvtx_label}|{rep-warmup}|{'|'.join(arm)}")
                                  if nvtx_label else nullcontext())
                        with region:
                            begin.record(stream)
                            with capture_host_nvtx() if nvtx_label else nullcontext():
                                invoke()
                            end.record(stream)
                        seen.append((arm, begin, end))
                except torch.OutOfMemoryError as exc:
                    raise TimedCellOOM(arm, phase, str(exc)) from None
        stream.synchronize()
        for arm, begin, end in seen:
            elapsed = begin.elapsed_time(end)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("invalid full decoder event duration")
            samples[arm].append(elapsed)
    return samples


def matched_metadata_bench(fixture, width, routes, args, report, out, name, shapes, plans, work):
    import torch
    from bdlm_serving.runtime.mixedq_timing import WaveTiming

    clock = WaveTiming(fixture.runner.device)
    rng = random.Random(args.seed)
    for kind, qs in shapes.items():
        plan = plans[kind]
        geometry_row, layout = work[kind]
        row = dict(report, case=name, distribution=kind, n=len(qs), S=sum(qs),
                   match=match_seeds(work)[kind], prefix_min=args.prefix, prefix_max=args.prefix,
                   tail_requests=sum(q == 2*width for q in qs), work=geometry_row["work"],
                   layout_sha256=hashlib.sha256(json.dumps(
                       dict(layout=layout, writes=plan.writes.slots, positions=plan.writes.positions)).encode()).hexdigest())
        try:
            def rebuild():
                return plan_for(qs, fixture.prefixes[:len(qs)], fixture.slots[:len(qs)], width,
                                max_rows=args.max_rows)

            row.update(metadata_replay(fixture, width, routes, args, rebuild, plan, qs,
                                       fixture.snapshot(plan), clock, rng))
            row["status"] = "measured"
        except torch.OutOfMemoryError as exc:
            row.update(status="oom", error=str(exc))
            torch.cuda.empty_cache()
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
        print("metadata anchor", name, kind, row["S"], row["status"], flush=True)


def check_llada_layer_batch_invariance(fixture, n, q, batched, solo, restore):
    """Locate the first numerical divergence on the last request, outside timing."""
    import torch

    def capture(forward, rows):
        tensors, hooks = {}, []

        def keep(layer, stage, value):
            tensors[layer, stage] = value[rows].detach().clone()

        def watch(layer, stage, module, select):
            def hook(_module, inputs, output):
                for label, value in select(inputs, output).items():
                    keep(layer, f"{stage}.{label}", value)
            hooks.append(module.register_forward_hook(hook))

        model = fixture.runner.model.model
        watch(-1, "embed", model.word_embeddings, lambda x, y: {"ids": x[0], "hidden": y})
        try:
            for layer, block in enumerate(model.layers):
                watch(layer, "attention", block.attention.attn, lambda x, y: {
                    "q": x[0], "k": x[1], "v": x[2], "context": y})
                if layer == 0 and hasattr(block.mlp, "gate_up_proj"):
                    watch(layer, "dense.gate_up", block.mlp.gate_up_proj,
                          lambda x, y: {"input": x[0], "output": y[0]})
                    watch(layer, "dense.activation", block.mlp.act_fn, lambda x, y: {"output": y})
                    watch(layer, "dense.down", block.mlp.down_proj,
                          lambda x, y: {"input": x[0], "output": y[0]})
                if hasattr(block.mlp, "gate"):
                    watch(layer, "router", block.mlp.gate, lambda x, y: {"input": x[0], "scores": y})
                    watch(layer, "routes", block.mlp.topk,
                          lambda x, y: {"ids": y.topk_ids, "weights": y.topk_weights})
                    watch(layer, "experts", block.mlp.experts, lambda x, y: {"output": y})
                watch(layer, "mlp", block.mlp, lambda x, y: {"input": x[0], "output": y})
                watch(layer, "block", block, lambda x, y: {"output": y[0], "residual": y[1]})
            restore()
            logits = forward(return_logits=True)
            keep(len(model.layers), "logits", logits)
        finally:
            for hook in hooks:
                hook.remove()
        return tensors

    left = capture(batched, slice((n-1)*q, n*q))
    right = capture(solo, slice(q))
    if left.keys() != right.keys() or not left:
        raise RuntimeError("batch and standalone did not visit the same SGLang layer stages")
    stages = []
    for (layer, stage), a in left.items():
        b = right[layer, stage]
        if a.shape != b.shape or a.shape[0] != q:
            raise RuntimeError(f"wrong selected query rows at {layer}/{stage}")
        row = dict(layer=layer, stage=stage, bitwise=torch.equal(a, b),
                   different_rows=(a != b).reshape(q, -1).any(dim=1).sum().item())
        if a.is_floating_point() and not row["bitwise"]:
            row.update(logit_difference(a.reshape(q, -1), b.reshape(q, -1)))
        stages.append(row)
    restore()
    return stages


def check_serial_requests(fixture, width, qs, route, sampled_logits, restore, *, layered=None):
    """Rebuild selected requests as standalone batches at the exact same slots."""
    import torch

    results = []
    for i, batched_cpu in sampled_logits.items():
        q = qs[i]
        solo = plan_for((q,), (fixture.prefixes[i],), (fixture.slots[i],), width, first=i)
        restore()
        if width == 32:
            forward = fixture.bind_plan(solo, (q,), route, first=i)
        else:
            forward = fixture.bind_plan(solo, (q,), route)
        expected = forward(return_logits=True)
        if not torch.isfinite(expected).all().item():
            raise RuntimeError("standalone request produced nonfinite logits")
        batched = batched_cpu.to(expected.device)
        results.append(dict(request_index=i, Q=q, bitwise=torch.equal(batched, expected),
                            top1_different=(batched.argmax(dim=-1) != expected.argmax(dim=-1)).sum().item(),
                            **logit_difference(batched, expected)))
        if layered is not None and i == len(qs)-1:
            results[-1]["layer_stages"] = check_llada_layer_batch_invariance(
                fixture, len(qs), q, layered, forward, restore)
        del forward, expected, batched
    restore()
    return results


def bench(fixture, width, routes, args, report, out):
    import torch

    compare_host = (args.compare_gemma_plan_validation or args.compare_gemma_encoder_requirements
                    or args.compare_gemma_combined_host)
    if args.uniform_q:
        cases = uniform_workload(args.uniform_q, args.batch_sizes)
    elif args.anchor_histograms:
        cases = dense_anchor_workload(width, args.match_at, args.anchor_histograms, args.seed)
    elif args.match_at:
        cases = anchor_workload(width, args.match_at, ragged=bool(args.anchor_prefix_trace))
    else:
        cases = workload(width, args.suite)
    for name, shapes in cases:
        if args.only and name not in args.only:
            continue
        plans = {kind: plan_for(qs, fixture.prefixes[:len(qs)], fixture.slots[:len(qs)], width,
                                max_rows=args.max_rows)
                 for kind, qs in shapes.items()}
        work = {kind: geometry(plans[kind], qs, width) for kind, qs in shapes.items()}
        if args.compare_attention_metadata:
            matched_metadata_bench(fixture, width, routes, args, report, out, name, shapes, plans, work)
            continue
        if args.uniform_q:
            status = "uniform_only"
            shape_matches = {kind: status for kind in shapes}
        elif args.suite == "seeds" or args.match_at:
            shape_matches = match_seeds(work)
            if args.anchor_prefix_trace and any(shape_matches[k] != "strict" for k in shapes if k != "five_tiers"):
                raise RuntimeError("trace-derived head arms changed actual QK work or physical visibility")
            kinds = set(shape_matches.values())
            status = next(iter(kinds)) if len(kinds) == 1 else "multiple_match_classes"
        else:
            status = require_match(work, cross_n=name == "cross_n")
            shape_matches = {kind: status for kind in shapes}
        records, arms, fingerprints, full_digests = {}, {}, {}, {}
        for route in routes:
            for kind, qs in shapes.items():
                label = (route, kind)
                key = "/".join(label)
                record = records[key] = {}
                start = time.perf_counter()
                logits = None
                restore = None
                try:
                    record["phase"] = "prepare"
                    restore, forward = fixture.prepare(plans[kind], qs, route)
                    torch.cuda.synchronize()
                    record["prepare_wall_ms"] = (time.perf_counter()-start)*1000
                    restore()
                    record["phase"] = "decoder"
                    if args.gemma_logit_storage:
                        torch.cuda.reset_peak_memory_stats()
                        record["forward_start_allocated_bytes"] = torch.cuda.memory_allocated()
                    logits = forward(return_logits=True)
                    torch.cuda.synchronize()
                    if args.gemma_logit_storage:
                        record["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    record["phase"] = "validate_output"
                    if logits.shape != (sum(qs), fixture.vocab) or not all(
                            torch.isfinite(x).all().item() for x in logits.split(64)):
                        raise RuntimeError("incomplete or nonfinite decoder output")
                    best = logits.argmax(dim=-1).cpu()
                    if args.gemma_full_buckets or args.gemma_full_compact or compare_host:
                        evidence = full_logits_digest(logits), fixture.write_digest(plans[kind])
                        digest_key = (route.partition("#")[0], kind) if compare_host else kind
                        if evidence != full_digests.setdefault(digest_key, evidence):
                            raise RuntimeError("Gemma matched implementation changed logits or written KV")
                        record["logits_sha256"], record["selected_kv_sha256"] = evidence
                    if args.gemma_logit_storage:
                        evidence = full_logits_digest(logits), fixture.write_digest(plans[kind])
                        pair = route.partition("~")[0], kind
                        if route.endswith("~shared"):
                            baseline = full_digests.get(pair)
                            record["baseline_logits_bitwise"] = evidence[0] == baseline[0] if baseline else None
                            record["baseline_kv_bitwise"] = evidence[1] == baseline[1] if baseline else None
                        else:
                            full_digests[pair] = evidence
                        record["logits_sha256"], record["selected_kv_sha256"] = evidence
                    sampled = {}
                    if args.uniform_serial_audit:
                        # Uniform arms can slice a request without GPU indexing the full logits.
                        for i in sorted({0, len(qs)//2, len(qs)-1}):
                            sampled[i] = logits[i*qs[0]:(i+1)*qs[0]].cpu()
                    logits = None
                    if sampled:
                        record["phase"] = "standalone_request_reference"
                        record["serial_reference"] = check_serial_requests(fixture, width, qs, route,
                                                                            sampled, restore,
                                                                            layered=forward if args.serial_layer_audit else None)
                    first = fingerprints.setdefault(kind, best)
                    record.update(status="eligible", actual_logit_rows=best.numel(),
                                  top1_different_from_first_route=(first != best).sum().item())
                    arms[label] = (restore, forward)
                except torch.OutOfMemoryError as exc:
                    record.update(status="oom", error=str(exc))
                    if args.gemma_logit_storage:
                        record["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    del logits
                    torch.cuda.empty_cache()
                    if restore is not None:
                        restore()
                except ValueError as exc:
                    record.update(status="unsupported", error=str(exc))
        if arms:
            try:
                capture = torch.cuda.profiler.profile() if args.nvtx_forward else nullcontext()
                with capture:
                    samples = time_cell(arms, rounds=args.rounds, warmup=args.warmup, repeats=args.repeats,
                                        seed=args.seed, nvtx_label=name if args.nvtx_forward else None)
            except TimedCellOOM as exc:
                samples = {}
                for route, kind in arms:
                    record = records[f"{route}/{kind}"]
                    if (route, kind) == exc.arm:
                        record.update(status="oom", phase=exc.phase, error=str(exc))
                    else:
                        record.update(status="not_run", phase="comparison_interrupted",
                                      error="paired timings were not sealed after a different arm ran out of memory")
                torch.cuda.empty_cache()
                arms[exc.arm][0]()
            if not samples:
                arms.clear()
                del restore, forward
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            for (route, kind), ms in samples.items():
                record = records[f"{route}/{kind}"]
                record.update(status="measured", phase="complete", samples_ms=ms, **metrics(ms))
                uniform = samples.get((route, "uniform"))
                if uniform is not None and shape_matches[kind] == "strict" and kind != "uniform":
                    record["paired_median_mixed_over_uniform"] = median(m/u for m, u in zip(ms, uniform))
            anchors = [median(ms) for (_, kind), ms in samples.items() if kind == "uniform"]
            if anchors and shape_matches["uniform"] == "strict":
                best_uniform = min(anchors)
                for (route, kind), ms in samples.items():
                    if shape_matches[kind] == "strict":
                        records[f"{route}/{kind}"]["over_fastest_uniform"] = median(ms) / best_uniform
        row = dict(report, case=name, match=status, geometry={k: v[0] for k, v in work.items()}, arms=records,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if args.uniform_q:
            row.update(n=len(qs), nominal_q=qs[0], S=sum(qs),
                       fixture_canvas_depth=fixture.canvas_rows,
                       snapshots_enabled=fixture.seed is not None)
        elif args.suite == "seeds" or args.match_at:
            row["shape_matches"] = shape_matches
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
        print(name, {k: round(v["median_ms"], 3) for k, v in records.items() if v["status"] == "measured"},
              flush=True)


def token(i, p, vocab):
    return 257 + (7919*i + 104729*p) % (vocab - 512)


def no_restore():
    pass


def fixture_options(args, width):
    if not args.uniform_q:
        return {}
    return dict(canvas_rows=2*width if 2*width in args.uniform_q else width,
                capture_kv=any(q < width for q in args.uniform_q))


class LLaDAFixture:
    def __init__(self, runner, config, bind, prefix, count, *, canvas_rows=64, capture_kv=True,
                 align_optimus_pages=False, query_ids=None):
        import torch

        from tools.mixedq_llada_runner import make_batch

        self.runner, self.bind, self.make_batch = runner, bind, make_batch
        self.canvas_rows = canvas_rows
        self.query_ids = query_ids
        self.vocab = config["vocab_size"]
        self.prefixes = (prefix,) * count if isinstance(prefix, int) else tuple(prefix)
        if len(self.prefixes) != count or any(p < 0 or p % 32 for p in self.prefixes):
            raise ValueError("LLaDA fixture prefixes must follow physical block alignment")
        lengths = [p+canvas_rows for p in self.prefixes]
        self.requests = runner.req_to_token_pool.alloc(count)
        if self.requests is None:
            raise RuntimeError(f"SGLang request pool cannot lease {count} private request records")
        # The first SGLang slot is a dummy. Reserve slots 1–31 before forming
        # whole 32-row pages for the unmodified Optimus kernel.
        leading = 31 if align_optimus_pages else 0
        allocator = runner.token_to_kv_pool_allocator
        required = sum(lengths) + leading
        available = allocator.available_size()
        self.resident_slot_budget = dict(required=required, available=available, alignment_slots=leading)
        self.physical = allocator.alloc(required)
        if self.physical is None:
            runner.req_to_token_pool.free(self.requests)
            raise RuntimeError(f"resident KV needs {required} slots with {available} available")
        spans = self.physical[leading:].split(lengths)
        self.slots = [s.tolist() for s in spans]
        if align_optimus_pages:
            from bdlm_serving.runtime.mixedq_optimus import native_page_block_ids

            for slots in self.slots:
                native_page_block_ids(slots, 32)
        self.buffers = [t for l in range(config["num_hidden_layers"]) for t in runner.token_to_kv_pool.get_kv_buffer(l)]
        for r, slots in zip(self.requests, spans, strict=True):
            runner.req_to_token_pool.write((r, slice(0, slots.numel())), slots.int())
        for start in range(0, max(lengths), 32):
            eligible = [i for i, length in enumerate(lengths) if start < length]
            for i in range(0, len(eligible), 32):
                owners = eligible[i:i+32]
                n = len(owners)
                pos = tuple(range(start, start+32))
                batch = make_batch(runner, [self.requests[j] for j in owners],
                                   [token(j,p,self.vocab) for j in owners for p in pos],
                                   pos*n, [self.slots[j][p] for j in owners for p in pos], [32]*n,
                                   seq_lens=[start+32]*n, prefix_lens=[start]*n)
                result, graph = runner.forward(batch)
                if graph or result.full_logits.shape[0] != n*32:
                    raise RuntimeError("native fixture did not seed each absolute block")
                del result
            if start % 256 == 0:
                print("seed block", start+32, "of", max(lengths), flush=True)
        self.seed = None
        if capture_kv:
            suffix = torch.cat([s[-canvas_rows:] for s in spans])
            self.seed = tuple(t.index_select(0, suffix) for t in self.buffers)
        torch.cuda.synchronize()

    def snapshot(self, plan):
        import torch

        if self.seed is None:
            written = set(plan.writes.slots)
            request_starts = {r.request_id: r.block_start for r in plan.receipt.requests}
            if any(pos >= request_starts[g.request_id] and slot not in written
                   for g in plan.groups for pos, slot in zip(g.read.positions, g.read.slots)):
                raise RuntimeError("no-restore uniform forward reads resident writable canvas rows")
            return no_restore
        requests = {r.request_id: (i, r.block_start) for i, r in enumerate(plan.receipt.requests)}
        rows = {}
        for group in plan.groups:
            i, start = requests[group.request_id]
            for pos, slot in zip(group.read.positions, group.read.slots):
                if pos >= start:
                    rows[slot] = i*self.canvas_rows + pos-start
        indices = torch.tensor(list(rows.values()), device=self.runner.device, dtype=torch.long)
        slots = torch.tensor(list(rows), device=self.runner.device, dtype=torch.long)

        def restore():
            for buf, seed in zip(self.buffers, self.seed):
                buf.index_copy_(0, slots, seed.index_select(0, indices))

        return restore

    def bind_plan(self, plan, qs, route, *, first=0):
        runner = self.runner
        ends = [r.tail_end or r.head_end for r in plan.receipt.requests]
        ids = ([token(i,x,self.vocab) for i,r in enumerate(plan.receipt.requests, first) for x in r.query_positions]
               if self.query_ids is None else
               [tid for req in self.query_ids[first:first+len(qs)] for tid in req])
        batch = self.make_batch(runner, self.requests[first:first+len(qs)],
                                ids,
                                plan.request_order_positions, plan.restore_request_order(plan.writes.slots), qs,
                                seq_lens=ends, prefix_lens=[end-q for end, q in zip(ends, qs, strict=True)])
        backend, _, mode = route.partition("@")
        if mode:
            from tools.mixedq_attention_path import attention_partition

            with attention_partition(backend, mode):
                self.bind(batch, plan, backend)
        else:
            self.bind(batch, plan, backend)

        def forward(return_logits=False):
            value, graph = runner.forward(batch)
            if graph or value.full_logits.shape[0] != sum(qs):
                raise RuntimeError("LLaDA did not produce exactly the physical Q rows")
            if return_logits:
                return value.full_logits

        forward.graph_input_ids = batch.input_ids
        return forward

    def prepare(self, plan, qs, route):
        return self.snapshot(plan), self.bind_plan(plan, qs, route)

    def close(self):
        self.runner.token_to_kv_pool_allocator.free(self.physical)
        self.runner.req_to_token_pool.free(self.requests)


def run_llada(args, count, report, out):
    from tools.mixedq_llada_runner import ROOT, check_checkpoint, check_checkout, run

    routes = ("flashinfer_fa2","sgl_fa3")
    def load_moe_configs(path, label):
        if path is None:
            return None
        raw = path.read_bytes()
        configs = {int(q): config for q, config in json.loads(raw).items()}
        if not configs or min(configs) < 1 or not all(configs.values()):
            raise ValueError("expected a nonempty SGLang MoE configuration map keyed by actual Q")
        report[f"moe_{label}_sha256"] = hashlib.sha256(raw).hexdigest()
        report[f"moe_{label}_file"] = path.name
        return configs

    moe_configs = load_moe_configs(args.llada_moe_config, "config")
    reference_moe_configs = load_moe_configs(args.llada_moe_reference_config, "reference_config")
    if moe_configs:
        routes = ("flashinfer_fa2@native_default", "flashinfer_fa2@native_config")
        report.update(comparison="llada_native_moe_tiles")
    if args.compare_llada_optimus:
        routes += ("optimus_native_ragged_paged",)
    if args.uniform_backend:
        routes = (args.uniform_backend,)
    if args.compare_kv_partition:
        routes = tuple(variant for route in routes for variant in (route, f"{route}@unsplit"))
        report["comparison"] = "llada_kv_partition_invariance"
    options = fixture_options(args, 32)
    if args.compare_llada_optimus:
        options["align_optimus_pages"] = True
        report.update(comparison="llada_aligned_native_optimus", unused_leading_slots=31)
    def exercise(runner, config, receipt, bind):
        for index, profiles in enumerate(args.profile_draws or [None]):
            source_states = profiles or args.anchor_prefixes
            prefix = [row["prefix"] for row in source_states] if source_states else args.prefix
            receipt["phase"] = "resident_fixture"
            query_ids = [r["query_ids"] for r in profiles] if args.optimus_shapes else None
            fixture = LLaDAFixture(runner, config, bind, prefix, len(profiles) if profiles else count,
                                   query_ids=query_ids, **options)
            receipt["resident_slot_budget"] = fixture.resident_slot_budget
            try:
                receipt["phase"] = "decoder_grid"
                if profiles:
                    replay_bench(fixture, profiles, 32, routes, args, dict(receipt, draw=index), out,
                                 moe_configs=moe_configs, reference_moe_configs=reference_moe_configs)
                else:
                    bench(fixture, 32, routes, args, receipt, out)
            finally:
                fixture.close()

    config, checkpoint = check_checkpoint(args.checkpoint, ROOT / "benchmarks/checkpoints/llada21.json")
    report.update(checkpoint)
    args.benchmark = False
    args.sglang_checkout = args.checkout
    capacity = (max(sum(r["prefix"]+64 for r in batch) for batch in args.profile_draws)
                if args.profile_draws else count*(args.prefix+options.get("canvas_rows", 64)))
    if args.compare_llada_optimus:
        capacity += 31
    run(args, config, report, check_checkout(args.checkout), exercise_loaded=exercise,
        max_tokens=capacity+32, max_requests=count)


class GemmaFixture:
    def __init__(self, runner, prefix, count, *, canvas_rows=512, capture_kv=True):
        import torch

        from integrations.sglang.gemma_expert_groups import install_expert_groups
        from integrations.sglang.gemma_runner import GemmaForwardPayload, make_forward_batch

        self.runner = runner
        self.head_capture = None
        self.canvas_rows = canvas_rows
        self.model = runner.model.hf_model
        self.bank = runner.model._packed_decoder
        self.vocab = self.model.config.text_config.vocab_size
        self.prefixes = (prefix,) * count if isinstance(prefix, int) else tuple(prefix)
        if len(self.prefixes) != count or any(p < 1 for p in self.prefixes):
            raise ValueError("Gemma fixture requires a nonempty prefix per request")
        self.slots = []
        slot = 0
        for p in self.prefixes:
            self.slots.append(range(slot, slot+p+canvas_rows))
            slot += p+canvas_rows
        self.bank._reserve(slot)
        install_expert_groups(self.model)
        for start in range(0, count, 2):
            end = min(start+2, count)
            qs = (canvas_rows,) * (end-start)
            plan = plan_for(qs, self.prefixes[start:end], self.slots[start:end], 256, first=start)
            caches = {}
            for i in range(start, end):
                ids = torch.tensor([[self.token(i, p) for p in range(self.prefixes[i])]], device=self.model.device)
                caches[f"grid-{i}"] = runner.model.encode_text(ids)
            self.call(make_forward_batch(GemmaForwardPayload(plan, caches), self.inputs(plan)), qs)
            if start % 8 == 0:
                print("seed requests", end, "of", count, flush=True)
        self.buffers = tuple(t for pair in self.bank._slabs for t in pair)
        self.seed = None
        if capture_kv:
            suffix = torch.tensor([s for slab in self.slots for s in slab[-canvas_rows:]], device=self.model.device)
            self.seed = tuple(t.index_select(0, suffix) for t in self.buffers)
            self.canvas_seed = dict(self.bank._canvas)
        torch.cuda.synchronize()

    @staticmethod
    def token(i, p):
        return 1024 + (7919*i + 104729*p) % 3072

    def inputs(self, plan):
        import torch

        return torch.tensor([self.token(int(rid.removeprefix("grid-")), p)
                             for rid, p in zip(plan.flat_request_ids, plan.flat_positions, strict=True)],
                            device=self.model.device)

    def call(self, batch, qs, *, return_logits=False, expert_backend="hf_grouped"):
        from integrations.sglang.gemma_expert_groups import expert_groups

        sizes = tuple((256, 256) if q == 512 else (q,) for q in qs)
        with expert_groups(self.model, sizes, backend=expert_backend):
            result, graph = self.runner.forward(batch, skip_attn_backend_init=True)
        if graph or result.full_logits.shape != (sum(qs), self.vocab):
            raise RuntimeError("Gemma did not produce exactly the physical Q rows")
        if return_logits:
            return result.full_logits

    def snapshot(self, plan):
        import torch

        if self.seed is None:
            if any(read.resident_slots for group in plan.groups for read in group.layer_reads):
                raise RuntimeError("no-restore uniform forward reads resident writable canvas rows")
            return no_restore
        positions = dict(zip(plan.writes.slots, zip(plan.writes.request_ids, plan.writes.positions)))
        for group in plan.groups:
            # Resident canvas addresses are identical for every layer.
            read = group.layer_reads[0]
            positions.update((slot, (group.request_id, pos))
                             for slot, pos in zip(read.resident_slots, read.resident_positions))
        dst = torch.tensor(list(positions), device=self.model.device)
        rows = [(int(rid.removeprefix("grid-")), pos) for rid, pos in positions.values()]
        src = torch.tensor([i*self.canvas_rows + pos-self.prefixes[i] for i, pos in rows], device=self.model.device)
        ownership = {slot: self.canvas_seed[slot] for slot in positions}

        def restore():
            for buf, seed in zip(self.buffers, self.seed):
                buf.index_copy_(0, dst, seed.index_select(0, src))
            # A failed full forward invalidates its writes, even after all layers wrote KV.
            self.bank._canvas.update(ownership)

        return restore

    def write_digest(self, plan):
        import torch

        digest = hashlib.sha256()
        indices = torch.tensor(plan.writes.slots, device=self.model.device)
        for slab in self.bank._slabs:
            for value in slab:
                for subset in indices.split(256):
                    raw = value.index_select(0, subset).view(torch.uint8).cpu().numpy()
                    digest.update(memoryview(raw))
        return digest.hexdigest()

    def bind_plan(self, plan, qs, route):
        from bdlm_serving.runtime.mixedq_gemma import is_canonical_plan
        from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
        from integrations.sglang.gemma_runner import GemmaForwardPayload, make_forward_batch

        route, _, logits_storage = route.partition("~")
        route, _, plan_policy = route.partition("#")
        reuse = plan_policy in ("reuse-canonical", "reuse-and-share")
        share = plan_policy in ("share-encoder", "reuse-and-share")
        if reuse and not is_canonical_plan(plan):
            raise ValueError("canonical plan A/B did not reach the intended fast path")
        attention, _, expert_backend = route.partition("@")
        selected = GemmaAttentionRoute(*attention.split("+"))
        batch = make_forward_batch(GemmaForwardPayload(plan, {}), self.inputs(plan))

        def apply_shared_storage(hidden):
            logits = self.bank._project_logits_shared_storage(hidden)
            if self.head_capture is not None and not self.head_capture:
                self.head_capture.update(hidden=hidden.cpu(), head=self.model.lm_head, softcap=self.bank.softcap)
            return logits

        def forward(return_logits=False):
            self.bank.route = selected
            projection = (patch.object(self.bank, "_project_logits", apply_shared_storage)
                          if logits_storage == "shared" else nullcontext())
            validation = patch.object(self.bank, "reuse_canonical_plan", True) if reuse else nullcontext()
            ownership = patch.object(self.bank, "share_encoder_requirements", True) if share else nullcontext()
            with projection, validation, ownership:
                return self.call(batch, qs, return_logits=return_logits, expert_backend=expert_backend or "hf_grouped")

        return forward

    def prepare(self, plan, qs, route):
        return self.snapshot(plan), self.bind_plan(plan, qs, route)

    def close(self):
        for i, slots in enumerate(self.slots):
            self.bank.release_request(f"grid-{i}", slots.start, slots.stop)


def gemma_resident_memory_floor(runner, prefix, canvas_rows, tiers, *, capture_kv=False):
    """Count simultaneous weight, packed KV and full FP32 output bytes for this fixture."""
    import torch

    bank = runner.model._packed_decoder
    storages = {}
    for parameter in runner.model.hf_model.parameters():
        if parameter.device != bank.device:
            raise ValueError("Gemma capacity bound expects all weights on the tested device")
        if parameter.numel():
            storage = parameter.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    weights = sum(storages.values())
    kv_per_slot = 2 * bank.decoder.embed_tokens.weight.element_size() * sum(
        layer.num_kv_heads * layer.head_dim for layer in bank.layers)
    kv_per_request = (prefix + canvas_rows) * kv_per_slot
    vocab = runner.model.hf_model.config.text_config.vocab_size
    max_device = torch.cuda.get_device_properties(bank.device).total_memory
    snapshot = canvas_rows * kv_per_slot if capture_kv else 0
    conditions = {}
    for q in tiers:
        logits = 4 * q * vocab
        request_bytes = kv_per_request + logits
        conditions[q] = dict(kv_per_request_bytes=kv_per_request, logits_per_request_bytes=logits,
                             first_impossible_n=(max_device-weights)//request_bytes+1,
                             snapshot_per_request_bytes=snapshot,
                             first_impossible_n_with_snapshot=(max_device-weights)//(request_bytes+snapshot)+1)
    return dict(device_total_bytes=max_device, resident_weight_storage_bytes=weights, weight_storages=len(storages),
                kv_slot_bytes=kv_per_slot, canvas_rows=canvas_rows, full_vocab=vocab, tiers=conditions)


def run_gemma(args, count, report, out):
    import torch

    from integrations.sglang.gemma_entry import HF_VERSION, SRT_PIN
    from integrations.sglang.gemma_runner import open_gemma_runner
    from integrations.sglang.gemma_runner_probe import check_environment
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute

    check_environment(args.checkpoint, args.checkout)
    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("select one authorized H800")
    report.update(sglang_sha=SRT_PIN, torch=str(torch.__version__), transformers=HF_VERSION,
                  gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                  checkpoint_config_sha256=hashlib.sha256((args.checkpoint/"config.json").read_bytes()).hexdigest())
    routes = tuple(f"{a}+{b}" for a in ("flashinfer_fa2", "sgl_fa3")
                   for b in ("sglang_triton", "optimus_native_ragged_paged"))
    replay_routes = (routes[0], routes[2])
    if args.uniform_backend:
        replay_routes = (f"{args.uniform_backend}+sglang_triton",)
    if args.compare_gemma_moe:
        from integrations.sglang.gemma_expert_groups import EXPERT_BACKENDS

        replay_routes = tuple(f"{args.moe_sliding_backend}+sglang_triton@{route}" for route in EXPERT_BACKENDS)
        report.update(comparison="gemma_decoder_experts", attention_route=replay_routes[0].partition("@")[0])
    elif args.profile_gemma_experts:
        replay_routes = tuple(f"{route}@{args.profile_gemma_experts}" for route in replay_routes)
        report["expert_backend"] = args.profile_gemma_experts
    if args.profile_gemma_combined_host:
        report["gemma_host_path"] = "reuse_and_share"
    if (args.compare_attention_metadata and args.match_at) or args.gemma_full_buckets or args.gemma_full_compact:
        suffix = f"@{args.profile_gemma_experts}" if args.profile_gemma_experts else ""
        if args.gemma_full_compact:
            full_routes = ("sglang_triton", "sglang_triton_bucketed", "sglang_triton_compact")
            report.update(comparison="gemma_full_triton_compact_q_tiles", expert_backend=args.profile_gemma_experts)
        elif args.gemma_full_buckets:
            full_routes = ("sglang_triton", "sglang_triton_bucketed")
            report.update(comparison="gemma_full_triton_q_buckets", expert_backend=args.profile_gemma_experts)
        else:
            full_routes = ("sglang_triton", "optimus_native_ragged_paged")
        routes = tuple(f"{args.moe_sliding_backend}+{backend}{suffix}" for backend in full_routes)
    elif args.match_at and args.profile_gemma_experts:
        routes = replay_routes
        report["comparison"] = "gemma_sliding_attention_with_fixed_experts"
    if args.profile_gemma_combined_host:
        routes = tuple(f"{route}#reuse-and-share" for route in routes)
        replay_routes = tuple(f"{route}#reuse-and-share" for route in replay_routes)
    if args.compare_gemma_plan_validation:
        routes = tuple(candidate for route in routes for candidate in (route, f"{route}#reuse-canonical"))
        report["comparison"] = "gemma_canonical_plan_validation"
    if args.compare_gemma_encoder_requirements:
        routes = tuple(candidate for route in routes for candidate in (route, f"{route}#share-encoder"))
        report["comparison"] = "gemma_encoder_requirements"
    if args.compare_gemma_combined_host:
        routes = tuple(candidate for route in routes for candidate in (route, f"{route}#reuse-and-share"))
        report["comparison"] = "gemma_combined_host"
    if args.gemma_logit_storage:
        if args.gemma_logit_storage == "shared":
            replay_routes = tuple(f"{route}~shared" for route in replay_routes)
        else:
            replay_routes = tuple(arm for route in replay_routes for arm in (route, f"{route}~shared"))
        report.update(comparison="gemma_shared_logit_storage", logit_storage_policy=args.gemma_logit_storage,
                      torch_allocator_config=os.environ.get("PYTORCH_ALLOC_CONF") or
                      os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    with open_gemma_runner(args.checkpoint, route=GemmaAttentionRoute("flashinfer_fa2")) as runner:
        with torch.inference_mode():
            if args.profile_draws:
                canvas_rows = 256 if args.profile_cross_n else 512
                runner.model._packed_decoder._reserve(max(
                    sum(r["prefix"]+canvas_rows for r in rows) for rows in args.profile_draws))
                for index, profiles in enumerate(args.profile_draws):
                    fixture = GemmaFixture(runner, [r["prefix"] for r in profiles], len(profiles),
                                           canvas_rows=canvas_rows)
                    try:
                        replay_bench(fixture, profiles, 256, replay_routes, args, dict(report, draw=index), out)
                    finally:
                        fixture.close()
                    del fixture
            else:
                report["phase"] = "resident_fixture"
                options = fixture_options(args, 256)
                if args.gemma_logit_storage:
                    report["resident_memory_floor"] = gemma_resident_memory_floor(
                        runner, args.prefix, options["canvas_rows"], args.uniform_q, capture_kv=options["capture_kv"])
                prefixes = [row["prefix"] for row in args.anchor_prefixes] if args.anchor_prefixes else args.prefix
                fixture = GemmaFixture(runner, prefixes, count, **options)
                if args.gemma_head_replay:
                    fixture.head_capture = {}
                try:
                    report["phase"] = "decoder_grid"
                    bench(fixture, 256, replay_routes if args.uniform_q else routes, args, report, out)
                finally:
                    fixture.close()
    if args.gemma_head_replay:
        capture = fixture.head_capture
        del fixture, runner
        gc.collect()
        torch.cuda.empty_cache()
        replay_gemma_head(capture, map(json.loads, args.out.read_text().splitlines()), args.out.with_suffix(".head.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("llada21", "gemma"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", type=int, default=512)
    p.add_argument("--suite", choices=("short", "near", "seeds"), default="short")
    p.add_argument("--only", nargs="+")
    p.add_argument("--max-rows", type=int, default=8192, help="explicit planner validation limit for this benchmark")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261202)
    p.add_argument("--profile-trace", type=Path, help="sealed server wave trace used for ragged physical shape draws")
    p.add_argument("--optimus-shapes", type=Path, help="replay native Optimus timed decoder geometry and query IDs")
    p.add_argument("--compare-fixed-address-graph", choices=("flashinfer_fa2", "sgl_fa3"),
                   help="compare a prebound LLaDA forward with fixed-address CUDA Graph replay")
    trace_selection = p.add_mutually_exclusive_group()
    trace_selection.add_argument("--trace-turns", nargs="+", type=int,
                                 help="replay complete decoder waves by turn")
    trace_selection.add_argument("--profile-cross-n", nargs="+", type=parse_anchor,
                                 help="use N:Q head-only cells with matched total Q and visible pair counts")
    p.add_argument("--compare-attention-metadata", metavar="MODULE",
                   help="pair current and archived GroupedAttention in the same full trace replay")
    p.add_argument("--gemma-full-buckets", action="store_true",
                   help="compare direct and Q-bucketed SGLang Triton on matched Gemma anchors")
    p.add_argument("--gemma-full-compact", action="store_true",
                   help="add single-launch Q tile mapping to the matched full Triton comparison")
    p.add_argument("--batch-sizes", nargs="+", type=int)
    p.add_argument("--uniform-q", nargs="+", type=int,
                   help="fixed full-decoder Q tiers with independently resident requests")
    p.add_argument("--match-at", nargs="+", type=parse_anchor,
                   help="measure strict and legal dual-block mixes at registered uniform N:Q cells")
    p.add_argument("--anchor-prefix-trace", type=Path,
                   help="derive short unequal resident lengths for B/4 and B/2 matched cells from a timed service trace")
    p.add_argument("--anchor-histograms", type=int,
                   help="measure up to this many distinct strict head-only histograms in groups of equal prefix length")
    p.add_argument("--nvtx-forward", action="store_true",
                   help="capture one matched anchor's interleaved forward calls under Nsight Systems")
    host_variants = p.add_mutually_exclusive_group()
    host_variants.add_argument("--compare-gemma-plan-validation", action="store_true",
                               help="compare canonical plan revalidation and reuse with bitwise logits and KV")
    host_variants.add_argument("--compare-gemma-encoder-requirements", action="store_true",
                               help="compare independent and shared encoder requirements with bitwise logits and KV")
    host_variants.add_argument("--compare-gemma-combined-host", action="store_true",
                               help="compare the combined Gemma host candidate with bitwise logits and KV")
    host_variants.add_argument("--profile-gemma-combined-host", action="store_true",
                               help="enable both Gemma host optimizations on every timed Gemma arm")
    p.add_argument("--uniform-backend", choices=("flashinfer_fa2", "sgl_fa3"),
                   help="isolate one attention backend for a fresh-process capacity probe")
    p.add_argument("--uniform-serial-audit", action="store_true",
                   help="compare first, middle and last requests with independent solo forwards before timing")
    p.add_argument("--serial-layer-audit", action="store_true",
                   help="trace selected LLaDA rows inside each layer during the standalone audit")
    p.add_argument("--compare-kv-partition", action="store_true",
                   help="pair default and unsplit KV partition in the LLaDA decoder")
    p.add_argument("--gemma-logit-storage", nargs="?", choices=("compare", "shared"), const="compare",
                   help="pair both Gemma storage policies or run only the shared storage path")
    p.add_argument("--gemma-head-replay", action="store_true",
                   help="replay one real hidden tensor with both logits policies after releasing the decoder")
    p.add_argument("--shape-draws", type=int, default=3)
    p.add_argument("--compare-plan-reuse", action="store_true",
                   help="time rebuild versus reuse of the identical CPU plan in a fixed trace replay")
    p.add_argument("--compare-gemma-moe", action="store_true",
                   help="pair grouped HF, packed HF and fused SGLang experts on identical Gemma decoder inputs")
    p.add_argument("--profile-gemma-experts", choices=("hf_grouped", "hf_packed", "sglang_fused_tanh"),
                   help="pin one Gemma expert backend on both attention replay arms")
    p.add_argument("--moe-sliding-backend", default="flashinfer_fa2", choices=("flashinfer_fa2", "sgl_fa3"))
    p.add_argument("--gemma-moe-layer-check", action="store_true",
                   help="compare selected expert layers in isolation using actual hidden states and routing")
    p.add_argument("--profile-llada-moe", action="store_true",
                   help="attribute one separately instrumented LLaDA forward to the native sparse MoE blocks")
    p.add_argument("--llada-moe-config", type=Path,
                   help="paired LLaDA trace replay with a native SGLang MoE tile map and fixed attention")
    p.add_argument("--llada-moe-reference-config", type=Path,
                   help="use the active SGLang tile map instead of untuned defaults as the reference")
    p.add_argument("--compare-llada-optimus", action="store_true",
                   help="compare the native Optimus callable on 32-slot-aligned LLaDA snapshots")
    args = p.parse_args()
    if args.compare_fixed_address_graph and (args.model != "llada21"
            or not (args.optimus_shapes or args.trace_turns) or args.compare_plan_reuse
            or args.compare_attention_metadata):
        p.error("fixed-address graph replay requires LLaDA and selected observed waves")
    if args.optimus_shapes and (args.model != "llada21" or args.profile_trace or args.batch_sizes
                                or args.uniform_q or args.only or args.match_at or args.compare_llada_optimus):
        p.error("Optimus replay uses its own captured LLaDA shapes")
    if (args.trace_turns or args.profile_cross_n) and (not args.profile_trace or args.batch_sizes or args.only
                                                      or args.uniform_q or args.match_at):
        p.error("registered trace selections require --profile-trace without a second grid or batch-size selector")
    if args.prefix < 32 or args.prefix % 32 or min(args.rounds,args.warmup,args.repeats,args.max_rows) < 1:
        p.error("aligned positive prefix and positive timing repetitions required")
    aligned_metadata = args.compare_attention_metadata and args.match_at and args.model == "gemma"
    if args.compare_attention_metadata and (not (args.profile_trace or aligned_metadata) or args.compare_plan_reuse
            or args.compare_gemma_moe or args.profile_llada_moe or args.llada_moe_config):
        p.error("metadata comparison requires trace replay or matched Gemma pages with fixed MoE")
    if (args.gemma_full_buckets or args.gemma_full_compact) and (
            not args.match_at or args.model != "gemma" or args.compare_attention_metadata):
        p.error("Gemma full Q tile alternatives require their own matched Gemma anchors")
    if args.compare_plan_reuse and (not args.profile_trace or args.model != "llada21"):
        p.error("plan reuse comparison requires LLaDA trace replay")
    if args.compare_gemma_moe and (not args.profile_trace or args.model != "gemma"):
        p.error("Gemma expert backend comparison requires a Gemma trace")
    if args.profile_gemma_experts and (not (args.profile_trace or args.match_at or args.gemma_logit_storage)
                                       or args.model != "gemma" or args.compare_gemma_moe):
        p.error("pinned Gemma experts require a Gemma attention comparison")
    if args.profile_gemma_combined_host and (args.model != "gemma" or not (
            args.profile_trace or args.match_at or args.gemma_logit_storage == "shared")
            or not args.profile_gemma_experts or args.compare_attention_metadata or args.compare_gemma_moe):
        p.error("combined Gemma host profiling requires a trace, matched anchors or a shared-storage sweep, with one expert backend")
    if args.gemma_moe_layer_check and not args.compare_gemma_moe:
        p.error("the isolated layer check requires Gemma expert backend comparison")
    if args.profile_llada_moe and (not args.profile_trace or args.model != "llada21" or args.compare_plan_reuse):
        p.error("LLaDA MoE instrumentation requires a LLaDA trace and no plan reuse comparison")
    if args.llada_moe_config and (not (args.profile_trace or args.optimus_shapes) or args.model != "llada21"
                                  or args.compare_plan_reuse or args.profile_llada_moe
                                  or args.compare_llada_optimus or args.compare_attention_metadata):
        p.error("MoE tiles require standalone LLaDA trace replay")
    if args.llada_moe_reference_config and not args.llada_moe_config:
        p.error("the MoE reference tile map requires a candidate tile map")
    if args.compare_llada_optimus and (args.model != "llada21" or args.profile_trace or args.uniform_backend):
        p.error("the native Optimus comparison requires an aligned static LLaDA snapshot")
    width = 32 if args.model == "llada21" else 256
    if args.uniform_backend and not args.uniform_q:
        p.error("the uniform backend selector requires --uniform-q")
    if args.uniform_serial_audit and not args.uniform_q:
        p.error("standalone reference audit requires the uniform decoder grid")
    if args.serial_layer_audit and (args.model != "llada21" or not args.uniform_serial_audit):
        p.error("standalone layer attribution requires the LLaDA serial audit")
    if args.compare_kv_partition and (not args.serial_layer_audit or args.compare_llada_optimus):
        p.error("KV partition comparison requires a standalone LLaDA layer audit with FA2/FA3")
    if args.gemma_logit_storage and (args.model != "gemma" or not (
            args.uniform_q or args.gemma_logit_storage == "shared" and args.profile_trace)):
        p.error("Gemma storage requires the uniform grid or the shared policy in a trace replay")
    if args.gemma_head_replay and (args.gemma_logit_storage != "compare" or not args.uniform_backend
                                   or len(args.uniform_q or ()) != 1 or len(args.batch_sizes or ()) != 1):
        p.error("Gemma head replay requires one storage cell and one attention backend")
    if args.match_at:
        if args.uniform_q or args.profile_trace or args.batch_sizes:
            p.error("--match-at selects its own geometry")
        for n, q in args.match_at:
            if q not in (width//4, width//2, width) or n < (8 if q == width else 4) or n*q > args.max_rows:
                p.error("--match-at requires a legal B/4, B/2 or B anchor and sufficient rows")
        args.match_at = list(dict.fromkeys(args.match_at))
        valid_cases = {f"anchor-n{n}-q{q}" for n, q in args.match_at}
        if args.only and set(args.only) - valid_cases:
            p.error("unknown matched anchor case")
    if args.nvtx_forward and (not args.match_at or len(args.only or ()) != 1 or args.rounds != 1):
        p.error("Nsight diagnostics require one explicit --only matched anchor and one round")
    if (args.compare_gemma_plan_validation or args.compare_gemma_encoder_requirements
            or args.compare_gemma_combined_host) and (
            args.model != "gemma" or not args.match_at or not args.profile_gemma_experts
            or args.compare_attention_metadata or args.gemma_full_buckets or args.gemma_full_compact):
        p.error("Gemma host A/B requires matched anchors and one fixed expert backend")
    if args.anchor_prefix_trace and (not args.match_at or any(q == width for _, q in args.match_at)):
        p.error("--anchor-prefix-trace requires B/4 or B/2 matched anchors")
    if args.anchor_histograms is not None and (
            not 2 <= args.anchor_histograms <= 48 or not args.anchor_prefix_trace or args.only
            or min(n for n, _ in args.match_at) < 2 * MATCHED_PREFIX_GROUP
            or args.compare_attention_metadata or args.gemma_full_buckets or args.gemma_full_compact
            or args.compare_gemma_plan_validation or args.compare_gemma_encoder_requirements
            or args.compare_gemma_combined_host):
        p.error("--anchor-histograms requires ragged matched anchors with n >= 16, quota 2–48 and ordinary timing")
    if args.uniform_q:
        tiers = (width//8, width//4, width//2, width, 2*width)
        if (args.profile_trace or args.only or not args.batch_sizes or min(args.batch_sizes) < 1
                or set(args.uniform_q) - set(tiers)):
            p.error("uniform-Q needs legal tiers, positive batch sizes and no shape filter or trace")
        args.uniform_q = list(dict.fromkeys(args.uniform_q))
        args.batch_sizes = sorted(set(args.batch_sizes))
        if max(args.uniform_q) * max(args.batch_sizes) > args.max_rows:
            p.error("uniform grid exceeds the explicit physical row limit")
    report = dict(model=args.model, B=width, prefix=args.prefix, graph="eager", scope="full_decoder",
                  suite=args.suite, warmup=args.warmup, rounds=args.rounds, repeats=args.repeats,
                  seed=args.seed, max_rows=args.max_rows)
    args.profile_draws = []
    args.anchor_prefixes = []
    if args.uniform_q:
        count = max(args.batch_sizes)
        report.update(suite="uniform_full_decoder", uniform_q=args.uniform_q, requested_n=args.batch_sizes)
    elif args.match_at:
        count = max(n for n, _ in args.match_at)
        report.update(suite="registered_decoder_anchors", anchor_cells=args.match_at)
        if args.nvtx_forward:
            report["timing_instrumentation"] = "nsys_diagnostic"
        if args.anchor_prefix_trace:
            observed, source = observed_profiles(args.anchor_prefix_trace, width)
            args.anchor_prefixes, support = anchor_prefix_cohort(
                observed, width, count, args.seed, equal_prefix_groups=bool(args.anchor_histograms))
            report.update(prefix="ragged", source=source, trace_prefix_support=support,
                          trace_prefix_states=args.anchor_prefixes)
            if args.anchor_histograms:
                report.update(anchor_histogram_quota=args.anchor_histograms, histogram_template_group_limit=8)
    elif args.optimus_shapes:
        args.profile_draws, source = optimus_forward_profiles(args.optimus_shapes)
        count = max(map(len, args.profile_draws))
        report.update(prefix="ragged", suite="optimus_forward_replay", source=source,
                      split="native query rows and ids, same visible lengths, synthetic private KV")
    elif args.trace_turns is not None:
        args.profile_draws, source = observed_profiles(args.profile_trace, width, turns=args.trace_turns)
        count = max(map(len, args.profile_draws))
        report.update(prefix="ragged", suite="exact_trace_wave_geometry", source=source,
                      split="complete observed waves; original token contents, slot addresses and KV reconstructed")
    elif args.profile_cross_n is not None:
        observed, source = observed_profiles(args.profile_trace, width)
        cells = list(dict.fromkeys(args.profile_cross_n))
        args.profile_draws, motif = cross_concurrency_profiles(observed, width, cells, args.max_rows)
        count = max(map(len, args.profile_draws))
        report.update(prefix="ragged", suite="trace_conditioned_cross_n", source=source,
                      cross_n_cells=cells, common_prefix_motif=motif)
    elif args.profile_trace:
        if not args.batch_sizes or args.only or args.shape_draws < 1 or min(args.batch_sizes) < 1:
            p.error("profile trace needs positive batch sizes/draws and no fixed grid selector")
        args.batch_sizes = sorted(set(args.batch_sizes))
        count = max(args.batch_sizes)
        observed, source = observed_profiles(args.profile_trace, width)
        args.profile_draws = [sample_profiles(observed, count, args.seed+i) for i in range(args.shape_draws)]
        report.update(prefix="ragged", suite="trace_geometry_profiling", source=source,
                      split="hold out complete geometry draws; original prompt and KV tensors reconstructed")
    else:
        cases = dict(workload(width, args.suite))
        if args.only and set(args.only) - cases.keys():
            p.error("unregistered case name")
        count = max(len(qs) for key, shapes in cases.items() if not args.only or key in args.only for qs in shapes.values())
    if args.compare_attention_metadata:
        args.metadata_baseline = importlib.import_module(args.compare_attention_metadata)
        report.update(comparison="backend_owned_attention_metadata", metadata_legacy_sha256=
                      hashlib.sha256(Path(args.metadata_baseline.__file__).read_bytes()).hexdigest())
    with args.out.open("x") as out:
        report["phase"] = "model_startup"
        try:
            if args.model == "llada21":
                run_llada(args, count, report, out)
            else:
                run_gemma(args, count, report, out)
        except Exception as exc:
            print(json.dumps(dict(report, status="failed", error_type=type(exc).__name__, error=str(exc))),
                  file=out, flush=True)
            raise


if __name__ == "__main__":
    main()
