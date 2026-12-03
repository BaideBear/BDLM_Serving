"""Replay registered requests at deterministic offered arrival times."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
from random import Random
import time

from tools.mixedq_workload import MODELS, envelope, require


@dataclass(frozen=True)
class Arrival:
    index: int
    dataset: str
    offset_ms: int
    budget: int
    cap: int

    @property
    def rid(self):
        return f"workload-{self.index:03d}"


# These are offered-load scenarios. No production arrival logs are available.
PROFILES = {
    "quiet": (1, 500, (2, 2, 2, 2, 1)),
    "steady": (1, 65, (3, 4, 4, 4, 1)),
    "burst": (12, 500, (3, 4, 4, 4, 1)),
    "skew": (24, 500, (10, 3, 1, 1, 1)),
}


def registered_tasks(frozen, extension):
    from bdlm_serving.evaluation.response_extension import load_tasks

    return load_tasks(frozen, "frozen90") | load_tasks(extension, "extension90")


def make_arrivals(tasks, model, profile, *, seed=20261202, limit=None, interval_ms=None, start=0):
    if not 0 <= start < len(tasks) or (limit is not None and not 0 < limit <= len(tasks)-start):
        raise ValueError("limit exceeds the registered workload")
    rng = Random(seed)
    order = sorted(tasks)
    rng.shuffle(order)
    width = MODELS[model]
    cap = {"llada21": 512, "gemma": 1024}[model]
    burst, interval, tickets = PROFILES[profile]
    if interval_ms is not None and interval_ms < 2:
        raise ValueError("arrival interval must be at least 2 ms")
    tier_cycle = [q for q, n in zip((width//8, width//4, width//2, width, 2*width), tickets)
                  for _ in range(n)]
    t = 0
    arrivals = []
    stop = None if limit is None else start+limit
    for i, index in enumerate(order[start:stop]):
        if i % len(tier_cycle) == 0:
            rng.shuffle(tier_cycle)
        if i and i % burst == 0:
            gap = rng.randint(interval * 3 // 4, interval * 5 // 4)
            t += gap if interval_ms is None else round(gap * interval_ms / interval)
        arrivals.append(Arrival(index, tasks[index]["dataset"], t, tier_cycle[i % len(tier_cycle)], cap))
    return arrivals


def arrival_digest(arrivals):
    return hashlib.sha256(json.dumps([asdict(a) for a in arrivals], sort_keys=True).encode()).hexdigest()


def run_http(base, call, arrivals, prompt_ids, *, capture_output=False, seeds=None, timeout=300):
    """Open-loop arrival. A slow server can queue without slowing the offered arrivals."""
    def send(item, origin):
        sent = time.monotonic_ns()
        ids = prompt_ids[item.index]
        controls = {"bdlm_q_budget": item.budget}
        if seeds is not None:
            controls["bdlm_seed"] = seeds[item.index]
        status, reply = call(base, "/generate", dict(rid=item.rid, input_ids=ids, stream=False,
                             sampling_params=dict(temperature=0, max_new_tokens=item.cap,
                                                  custom_params=controls)), timeout=timeout)
        elapsed = (time.monotonic_ns() - sent)/1e6
        row = dict(rid=item.rid, status=status, sent_ns=sent, sent_ms=(sent-origin)/1e6, latency_ms=elapsed)
        if status == 200:
            meta = reply["meta_info"]
            row.update(prompt=meta["prompt_tokens"], output=meta["completion_tokens"], finish=meta["finish_reason"])
            if row["prompt"] != len(ids):
                raise RuntimeError("SGLang altered the formatted prompt length")
            if capture_output:
                row["output_ids"] = reply["output_ids"]
        return row

    futures = []
    # Enough independent clients for every scheduled request. The SRT queue,
    # not a client thread limit, applies backpressure.
    with ThreadPoolExecutor(max_workers=len(arrivals)) as pool:
        origin = time.monotonic_ns()
        for item in arrivals:
            delay = origin + item.offset_ms*1_000_000 - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay/1e9)
            futures.append(pool.submit(send, item, origin))
        return [f.result() for f in futures]


def summarize(arrivals, responses, trace):
    """Reconcile server-owned waves with the offered requests and HTTP completions."""
    expected = {a.rid: a for a in arrivals}
    received = {r["rid"]: r for r in responses}
    if len(received) != len(responses) or received.keys() != expected.keys() or any(
            r["status"] != 200 for r in responses):
        raise RuntimeError("live workload did not return one successful response per registered request")
    prefills, first, finished, waves = {}, {}, set(), []
    output = defaultdict(lambda: [0, 0])
    for row in trace:
        if row["kind"] == "prefill":
            for req in row["requests"]:
                rid, q = req["rid"], req["q"]
                if rid in prefills or rid not in expected or q != received[rid]["prompt"]:
                    raise RuntimeError(f"prefill receipt disagrees with ingress for {rid}")
                prefills[rid] = q
            continue
        if row["kind"] != "decoder":
            raise RuntimeError("unexpected live workload event")
        groups = row["groups"]
        active = {g["rid"] for g in groups}
        if len(active) != len(groups) or not active <= prefills.keys() - finished:
            raise RuntimeError("decoder requested a missing or retired owner")
        if set(row["finished"]) - active:
            raise RuntimeError("decoder retired a request outside the batch")
        for g in groups:
            rid = g["rid"]
            if g["offer"] != expected[rid].budget or sum(p["q"] for p in g["parts"]) != g["q"]:
                raise RuntimeError("decoder did not reconcile physical rows with the fixed grant")
            first.setdefault(rid, row["monotonic_ns"])
            output[rid][0] += 1
            output[rid][1] += g["q"]
        finished.update(row["finished"])
        waves.append(groups)
    if finished != expected.keys() or prefills.keys() != expected.keys():
        raise RuntimeError("live workload missing prefill or EOS/cap accounting")
    work = [g for wave in waves for g in wave]
    return dict(requests=len(arrivals), manifest_sha256=arrival_digest(arrivals),
                by_budget=dict(Counter(a.budget for a in arrivals)),
                by_dataset=dict(Counter(a.dataset for a in arrivals)),
                prompt_q=envelope(prefills.values()), prompt_total_q=sum(prefills.values()),
                finished=dict(Counter(r["finish"]["type"] for r in responses)),
                output_q=envelope(r["output"] for r in responses),
                active=envelope(map(len, waves)), waves=len(waves),
                actual_q_per_wave=envelope(sum(g["q"] for g in wave) for wave in waves),
                group_visible_k=envelope(p["k"] for g in work for p in g["parts"]),
                visible_qk_pairs=sum(p["q"] * p["k"] for g in work for p in g["parts"]),
                dual_group_requests=sum(len(g["parts"]) == 2 for g in work),
                mixed_q_and_k_waves=sum(len({g["q"] for g in wave}) > 1 and
                    len({p["k"] for g in wave for p in g["parts"] if p["kind"] == "head"}) > 1 for wave in waves),
                total_decoder_q=sum(g["q"] for g in work), request_forwards=len(work),
                request_f=envelope(v[0] for v in output.values()), request_q=envelope(v[1] for v in output.values()),
                output_tokens=sum(r["output"] for r in responses),
                dispatch_delay_ms=envelope(received[a.rid]["sent_ms"]-a.offset_ms for a in arrivals),
                first_decoder_receipt_ms=envelope((first[rid]-r["sent_ns"])/1e6 for rid, r in received.items()),
                latency_ms=envelope(r["latency_ms"] for r in responses),
                wall_ms=max(r["sent_ms"]+r["latency_ms"] for r in responses))


def physical_shape(groups, width):
    """Canonicalize executed rows and context, independent of request order and grants."""
    descriptors, counts = [], Counter()
    allowed = {width // 8, width // 4, width // 2, width, 2 * width}
    for group in groups:
        paid = group["q"]
        offer = group["offer"]
        parts = group["parts"]
        kinds = tuple(sorted(part["kind"] for part in parts))
        require(kinds in (("head",), ("tail",), ("head", "tail")), "invalid physical block groups")
        require(offer in allowed and 0 < paid <= 2 * width and sum(p["q"] for p in parts) == paid,
                "physical request rows did not reconcile")
        spans = []
        for part in parts:
            q, k = part["q"], part["k"]
            sliding = part.get("sliding_k", -1) if width == 256 else k
            prefix = part.get("prefix", group.get("prefix", -1))
            require(0 < q <= width and k > 0 and (sliding == -1 or 0 < sliding <= k) and prefix >= -1,
                    "invalid row or recorded visible range in physical group")
            counts["unrecorded_sliding_parts"] += sliding == -1
            counts["unrecorded_prefix_parts"] += prefix == -1
            spans.append((part["kind"], q, k, sliding, prefix))
        if "tail" in kinds:
            require(offer == 2 * width, "physical tail executed under an ineligible offer")
        phase = group.get("phase", group.get("route", "unrecorded"))
        require(isinstance(phase, str), "invalid decoder phase")
        # Gemma's sampling route labels can change with the grant alone.
        if width == 256 and phase in ("s_full_sample", "dense_single", "sparse"):
            phase = "sample"
        descriptors.append((paid, phase, tuple(sorted(spans))))
        counts["dual_requests"] += kinds == ("head", "tail")
        counts["tail_only_requests"] += kinds == ("tail",)
        counts["full_2b_requests"] += kinds == ("head", "tail") and paid == 2 * width
        counts["partial_2b_requests"] += kinds == ("head", "tail") and paid < 2 * width
        counts["head_only_2b_offers"] += offer == 2 * width and kinds == ("head",)
        counts["offers_2b"] += offer == 2 * width
        counts["above_offer_requests"] += paid > offer
        counts["unrecorded_phase_requests"] += phase == "unrecorded"
    return tuple(sorted(descriptors)), counts


def distinct_histograms(waves):
    return len({tuple(sorted(Counter(req[0] for req in w["shape"]).items())) for w in waves})


def distinct_shapes(waves):
    return dict(distinct_shapes=len({w["common_shape"] for w in waves}),
                distinct_context_phase_shapes=len({w["shape"] for w in waves if w["context_recorded"]}),
                distinct_paid_histograms=distinct_histograms(waves))


def gemma_admission_coverage(decoder_waves):
    """Reconcile FIFO admission and retirement with the observed decoder bounds."""
    from bdlm_serving.runtime.mixedq_gemma import GEMMA_MAX_QUERY_ROWS

    live, witness = {}, None
    peak, mixed_sizes = 0, Counter()
    for row in decoder_waves:
        groups = row["groups"]
        reserved = {g["rid"]: g["query_upper_bound"] for g in groups}
        finished = set(row["finished"])
        paid = sum(g["q"] for g in groups)
        total = sum(reserved.values())
        require(len(reserved) == len(groups)
                and set(row["admitted"]) == reserved.keys() - live.keys()
                and all(reserved.get(rid) == bound for rid, bound in live.items())
                and finished <= reserved.keys(), "Gemma admission or retirement ledger changed")
        live = {rid: bound for rid, bound in reserved.items() if rid not in finished}
        require(row["query_capacity"] == GEMMA_MAX_QUERY_ROWS
                and row["reserved_query_rows"] == total
                and row["remaining_reserved_query_rows"] == sum(live.values())
                and 0 < paid <= total <= GEMMA_MAX_QUERY_ROWS
                and all(0 < g["q"] <= g["offer"] <= g["query_upper_bound"] for g in groups),
                "Gemma service did not reconcile its decoder row bound")
        peak = max(peak, total)
        histogram = Counter(g["q"] for g in groups)
        head_k = {p["k"] for g in groups for p in g["parts"] if p["kind"] == "head"}
        if len(histogram) > 1 and len(head_k) > 1:
            n = len(groups)
            mixed_sizes[n] += 1
            if witness is None or (n, paid) > (witness["active"], witness["actual_q"]):
                witness = dict(turn=row["turn"], physical_forward=row["physical_f"], active=n, actual_q=paid,
                               reserved_q=total, paid_histogram=sorted(histogram.items()),
                               offered_histogram=sorted(Counter(g["offer"] for g in groups).items()),
                               visible_head_k=[min(head_k), max(head_k)],
                               dual_requests=sum(len(g["parts"]) == 2 for g in groups))
    require(not live, "Gemma requests were still reserved after the final wave")
    return dict(peak_reserved_query_rows=peak, mixed_active_counts=dict(sorted(mixed_sizes.items())),
                largest_mixed_wave=witness)


def coverage_summary(waves):
    """Report physical shape coverage independently of timing eligibility."""
    counts = Counter()
    kernels, iterations = [], []
    for wave in waves:
        counts.update(wave["counts"])
        if wave["clock_scope"] == "steady":
            forward, wall = wave["timing"]
            kernels.append(forward)
            iterations.append(wall)
    clock_scopes = Counter(w["clock_scope"] for w in waves)
    observed = [w["timing"] for w in waves if w["timing"] is not None]
    return dict(waves=len(waves), **distinct_shapes(waves),
                active=envelope(len(w["shape"]) for w in waves),
                actual_total_q=envelope(w["total_q"] for w in waves),
                dual_waves=sum(w["counts"]["dual_requests"] > 0 for w in waves),
                tail_only_waves=sum(w["counts"]["tail_only_requests"] > 0 for w in waves),
                max_dual_requests=max((w["counts"]["dual_requests"] for w in waves), default=0),
                five_paid_tier_waves=sum(w["five_paid_tiers"] for w in waves),
                five_offer_tier_waves=sum(w["five_offer_tiers"] for w in waves),
                **counts, timing_eligibility=dict(clock_scopes),
                all_measured_forward_cuda_ms=envelope(forward for forward, _ in observed),
                all_measured_iteration_wall_ms=envelope(wall for _, wall in observed),
                forward_cuda_ms=envelope(kernels), iteration_wall_ms=envelope(iterations))


def audit_http_coverage(receipts, *, witness_path=None):
    """Audit distinct completed HTTP shapes across sealed runs. Keep identities on the benchmark host."""
    outputs, by_model, by_manifest = [], defaultdict(list), defaultdict(list)
    seen_source = set()
    witnesses = {}
    for path in receipts:
        raw_receipt = path.read_bytes()
        receipt = json.loads(raw_receipt)
        raw_trace = path.with_suffix(".jsonl").read_bytes()
        digest = hashlib.sha256(raw_trace).hexdigest()
        require(receipt["status"] == "pass" and receipt["mode"] == "registered-arrivals"
                and digest == receipt["trace_sha256"], f"unsealed registered HTTP trace: {path}")
        require(digest not in seen_source, f"duplicate HTTP source: {path}")
        seen_source.add(digest)
        stats = receipt["stats"]
        family = receipt.get("family")
        if family is None:
            offered = {int(q) for q in stats["by_budget"]}
            family, = (model for model, b in MODELS.items() if offered == {b//8, b//4, b//2, b, 2*b})
        width = MODELS[family]
        tiers = {width // 8, width // 4, width // 2, width, 2 * width}
        records = list(map(json.loads, raw_trace.splitlines()))
        http_raw = path.with_suffix(".http.json").read_bytes()
        http = json.loads(http_raw)
        arrivals = [Arrival(**item) for item in http["arrivals"]]
        http_check = summarize(arrivals, http["responses"], records)
        require(all(http_check[key] == stats[key] for key in ("requests", "manifest_sha256", "waves",
                    "total_decoder_q", "finished", "dual_group_requests", "output_tokens")),
                f"registered HTTP inputs and responses did not reconcile: {path}")
        waves, retired, routes, experts = [], [], set(), set()
        for record in records:
            if record["kind"] != "decoder":
                continue
            groups = record["groups"]
            require(0 < len(groups) <= receipt["max_active"] and len({g["rid"] for g in groups}) == len(groups),
                    "invalid batch size or repeated wave owner")
            shape, counts = physical_shape(groups, width)
            common_geometry = tuple(sorted((q, tuple(part[:3] for part in parts)) for q, _, parts in shape))
            if witness_path is not None and (family, common_geometry) not in witnesses:
                witnesses[family, common_geometry] = dict(
                    model=family, trace=f"{path.parent.name}/{path.with_suffix('.jsonl').name}",
                    trace_sha256=digest, turn=record["turn"], active=len(shape),
                    total_q=sum(request[0] for request in shape),
                    shape_sha256=hashlib.sha256(json.dumps((family, common_geometry),
                                                          separators=(",", ":")).encode()).hexdigest())
            context_recorded = not any(counts[k] for k in ("unrecorded_prefix_parts", "unrecorded_sliding_parts",
                                                            "unrecorded_phase_requests"))
            retired.extend(record["finished"])
            routes.add(record["backend"])
            experts.add(record.get("expert_backend") or "not_recorded")
            timing = record.get("timing")
            times = None
            scope = "untimed"
            if timing:
                forward, wall = timing["forward_cuda_ms"], timing["iteration_wall_ms"]
                require(timing["sample"] == len(waves) + 1 and 0 < forward <= wall < math.inf,
                        "invalid physical wall or CUDA timing")
                times = (forward, wall)
                if "phase_device_ms" in timing:
                    scope = "detailed"
                elif len(waves) < 8:
                    scope = "startup"
                else:
                    scope = "admission" if record["admitted"] else "steady"
            elif receipt.get("timed_iterations"):
                raise ValueError(f"missing declared timing: {path}")
            waves.append(dict(shape=shape, counts=counts, total_q=sum(s[0] for s in shape),
                              five_paid_tiers=tiers <= {s[0] for s in shape},
                              five_offer_tiers=tiers <= {g["offer"] for g in groups},
                              timing=times, clock_scope=scope, common_shape=common_geometry,
                              context_recorded=context_recorded))
        require(len(waves) == stats["waves"] and sum(w["total_q"] for w in waves) == stats["total_decoder_q"]
                and len(retired) == len(set(retired)) == stats["requests"]
                and len(routes) == len(experts) == 1, f"incomplete wave or retirement receipt: {path}")
        bands = ((1, 6), (7, 7), (8, 16), (17, 23), (24, 64), (65, 95), (96, math.inf))
        by_active = {str(lo) if lo == hi else f"{lo}-{hi}" if math.isfinite(hi) else f"{lo}+": coverage_summary(chunk)
                     for lo, hi in bands
                     if (chunk := [w for w in waves if lo <= len(w["shape"]) <= hi])}
        info = dict(model=family, source=f"{path.parent.name}/{path.name}", trace_sha256=digest,
                            receipt_sha256=hashlib.sha256(raw_receipt).hexdigest(),
                            http_sha256=hashlib.sha256(http_raw).hexdigest(), raw_routes=sorted(routes),
                            expert_backend=next(iter(experts)), gpu_uuid=(path.parent / "gpu.uuid").read_text().strip(),
                            max_active=receipt["max_active"], kv_slots=receipt["kv_slots"],
                            requests=stats["requests"], manifest_sha256=stats["manifest_sha256"],
                            ended=stats["finished"], http_wall_ms=stats["wall_ms"], http_latency_ms=stats["latency_ms"],
                            output_tokens=stats["output_tokens"], total_decoder_q=stats["total_decoder_q"],
                            group_visible_k=stats["group_visible_k"], first_decoder_receipt_ms=stats["first_decoder_receipt_ms"],
                            encoder_f=stats.get("generation_encoder_f"), encoder_q=stats.get("generation_encoder_q"),
                            **coverage_summary(waves), by_active=by_active)
        decoder = [row for row in records if row["kind"] == "decoder"]
        if family == "gemma" and any("query_capacity" in row for row in decoder):
            info["decoder_admission"] = gemma_admission_coverage(decoder)
        outputs.append(info)
        key = tuple(info[k] for k in ("model", "gpu_uuid", "manifest_sha256", "max_active", "kv_slots", "expert_backend"))
        by_manifest[key].append((info["source"], {w["common_shape"] for w in waves}))
        by_model[family].extend(waves)
    overlaps = [
        dict(sources=[left, right], distinct_by_source=[len(a), len(b)],
             shared_shapes=len(a & b))
        for group in by_manifest.values()
        for (left, a), (right, b) in combinations(group, 2)
    ]
    summary = dict(schema="mixedq-http-shape-coverage-v1", sources=outputs, common_geometry=overlaps, models={
        family: dict(waves=len(waves), **distinct_shapes(waves),
                     distinct_dual_shapes=len({w["common_shape"] for w in waves if w["counts"]["dual_requests"]}))
        for family, waves in sorted(by_model.items())})
    if witness_path is not None:
        payload = "".join(json.dumps(w, separators=(",", ":")) + "\n" for w in witnesses.values()).encode()
        with witness_path.open("xb") as out:
            out.write(payload)
        summary["witness_index"] = dict(file=witness_path.name, entries=len(witnesses),
                                        sha256=hashlib.sha256(payload).hexdigest())
    return summary


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Audit distinct physical shapes in sealed SGLang HTTP runs.")
    parser.add_argument("receipts", type=Path, nargs="+")
    parser.add_argument("--witnesses", type=Path, help="write one sealed trace locator per distinct model shape")
    args = parser.parse_args()
    print(json.dumps(audit_http_coverage(args.receipts, witness_path=args.witnesses), indent=2, allow_nan=False))
