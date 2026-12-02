"""Replay registered requests at deterministic offered arrival times."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from random import Random
import time

from tools.mixedq_workload import MODELS, envelope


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
