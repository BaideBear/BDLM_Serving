"""Replay sealed per-request work without turning budget probes into serving traffic."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

PATHS = ("native", "uniform", "flow_w2")
MODELS = {"llada21": 32, "gemma": 256}


@dataclass(frozen=True)
class Step:
    decoder_f: int
    decoder_q: int
    encoder_f: int
    encoder_q: int
    offer: int | None
    phase: str
    encoder_prefix_before: int | None = None
    active_blocks_before: int | None = None


@dataclass(frozen=True)
class Request:
    index: int
    path: str
    dataset: str
    prompt_q: int
    output_q: int
    cap: int
    reason: str
    sha256: str
    steps: tuple[Step, ...]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _bill(mapping, keys):
    values = tuple(mapping[k] for k in keys)
    require(all(type(v) is int and v >= 0 for v in values), f"invalid forward bill: {values}")
    return values


def trace_request(model, source, records):
    width = MODELS[model]
    gemma = model == "gemma"
    header, tail = records[0], records[-1]
    task = header["task"] if gemma else header
    require((task["index"], task["seed"], task["task_id"], task["dataset"]) ==
            tuple(source[k] for k in ("index", "seed", "task_id", "dataset")), "source identity mismatch")
    require(tail["kind"] == ("terminal" if gemma else "end"), "trace is not sealed")
    decisions = [r for r in records[1:-1] if r["kind"] == "decision"]
    require(len(decisions) == tail["decisions"], "trace has missing decision records")
    keys = ("decoder_f", "decoder_q", "encoder_f", "encoder_q")
    target = _bill(tail["mother_bill"], keys) if gemma else (*_bill(tail, ("F", "Q")), 0, 0)
    prompt = header.get("prompt_rows")
    if gemma:
        prefix, prompt = None, None
        # A recorded cache_epoch is the native encoder length *after* a
        # decision. Back out generation encoder rows before the first witness.
        encoded = 0
        for row in decisions:
            encoded += _bill(row["mother_bill"], keys)[3]
            if "cache_epoch" in (row.get("state") or {}):
                prompt = row["state"]["cache_epoch"] - encoded
                break
        prefix = prompt
    require(type(prompt) is int and prompt > 0, "missing verified prompt geometry")
    steps = []
    booked = [0] * 4
    for row in decisions:
        bill = row["mother_bill"] if gemma else row["mother"]
        amounts = _bill(bill, keys) if gemma else (*_bill(bill, ("F", "Q")), 0, 0)
        offer = row.get("mother_offer" if gemma else "offer")
        if source["path"] == "native":
            offer = width
        if offer is not None:
            require(type(offer) is int and offer in (width//8, width//4, width//2, width, 2*width),
                    f"invalid historical budget: {offer}")
        phase = bill.get("phase") or ("terminal" if row.get("terminal") else
                                     "encoder_transition" if amounts[2] else "decoder")
        steps.append(Step(*amounts, offer, phase, prefix if gemma else None,
                          bill.get("active_blocks_before") if not gemma else None))
        for i, value in enumerate(amounts):
            booked[i] += value
        if gemma:
            prefix += amounts[3]
            observed = (row.get("state") or {}).get("cache_epoch")
            require(observed is None or observed == prefix, "Gemma encoder cache growth disagrees with bill")
    remaining = tuple(a - b for a, b in zip(target, booked))
    require(min(remaining) >= 0, "mother work exceeds terminal bill")
    if any(remaining):
        require(gemma, "LLaDA terminal work was not captured")
        steps.append(Step(*remaining, None, "terminal_unresolved", prefix))
    require(bool(steps), "empty request")
    output_q = tail.get("gen_len", len(tail.get("output_ids", ())))
    return Request(source["index"], source["path"], source["dataset"], prompt, output_q, header["cap"],
                   source["reason"], source["sha256"], tuple(steps))


def load_index(index):
    raw = index.read_bytes()
    data = json.loads(raw)
    require(data["schema"] == "response-extension-index-v1" and data["model"] in MODELS, "wrong index schema")
    require(data["question_count"] == 180, "expected the complete registered 180-question index")
    expected = {(i, path) for i in range(data["question_count"]) for path in PATHS}
    rows = data["rows"]
    require(len(rows) == len(expected) == data["path_count"] and
            {(r["index"], r["path"]) for r in rows} == expected, "index has missing or duplicate paths")
    traces = {}
    for source in rows:
        pipe = Path(source["file"]).read_bytes()
        require(hashlib.sha256(pipe).hexdigest() == source["sha256"], "trace digest mismatch")
        try:
            trace = trace_request(data["model"], source, [json.loads(line) for line in pipe.splitlines()])
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError(f'{source["index"]}/{source["path"]}: {exc}') from exc
        traces[trace.index, trace.path] = trace
    for i in range(data["question_count"]):
        require(len({traces[i, p].prompt_q for p in PATHS}) == 1, f"prompt geometry differs across paths: {i}")
    return data["model"], hashlib.sha256(raw).hexdigest(), traces


def envelope(values):
    ordered = sorted(values)
    return {name: ordered[max(0, math.ceil(p * len(ordered)) - 1)] for name, p in
            (("p50", .5), ("p90", .9), ("p95", .95), ("max", 1.))} if ordered else {}


def simulate(traces, *, lane, max_active, burst, interval, seed):
    """FIFO admission in logical ticks. Atomic multi-forward bills stay unresolved."""
    require(min(max_active, burst, interval) > 0, "admission values must be positive")
    require(lane in (*PATHS, "mixed_paths"), f"unknown replay lane: {lane}")
    order = list(sorted({i for i, _ in traces}))
    random.Random(seed).shuffle(order)
    incoming = [(i // burst * interval, traces[index, PATHS[i % len(PATHS)] if lane == "mixed_paths" else lane])
                for i, index in enumerate(order)]
    incoming = deque(incoming)
    ready = deque()
    active = {}
    records = dict(waves=[], arrivals=[], completions=[])
    tick = 0
    while incoming or ready or active:
        if not ready and not active and incoming:
            tick = max(tick, incoming[0][0])
        while incoming and incoming[0][0] <= tick:
            ready.append(incoming.popleft())
        prefill = []
        while ready and len(active) < max_active:
            arrival, req = ready.popleft()
            active[req.index] = (req, 0)
            records["arrivals"].append(dict(index=req.index, path=req.path, arrival=arrival, admitted=tick,
                                            prompt_q=req.prompt_q, output_q=req.output_q, digest=req.sha256))
            prefill.append(req.index)
        if prefill:
            # There is no observed ordering/cost for co-launching model
            # prefill and decode, so they get distinct execution records.
            records["waves"].append(dict(tick=tick, kind="prefill", requests=prefill,
                                         q=[active[i][0].prompt_q for i in prefill]))
        if active:
            ids = list(active)
            entries = []
            for index in ids:
                req, position = active[index]
                step = req.steps[position]
                entries.append(dict(index=index, path=req.path, prompt_q=req.prompt_q,
                                    step=position, **vars(step)))
                if position + 1 == len(req.steps):
                    del active[index]
                    records["completions"].append(dict(index=index, tick=tick, reason=req.reason))
                else:
                    active[index] = (req, position + 1)
            records["waves"].append(dict(tick=tick, kind="decision", requests=entries))
        tick += 1
    return records


def describe(traces, replay):
    waves = [w["requests"] for w in replay["waves"] if w["kind"] == "decision"]
    steps = [step for wave in waves for step in wave]
    singles = [wave for wave in waves if all(s["decoder_f"] == 1 and s["encoder_f"] == 0 for s in wave)]
    ends = replay["completions"]
    by_index = {a["index"]: a for a in replay["arrivals"]}
    actual = {field: sum(s[field] for s in steps)
              for field in ("decoder_f", "decoder_q", "encoder_f", "encoder_q")}
    selected = [traces[a["index"], a["path"]] for a in replay["arrivals"]]
    require(len(ends) == len(by_index) == len(selected) and
            {e["index"] for e in ends} == set(by_index), "incomplete replay")
    for k, count in actual.items():
        require(count == sum(getattr(s, k) for req in selected for s in req.steps), "work was lost or duplicated")
    return dict(requests=len(ends), work=actual, decision_waves=len(waves),
                single_decoder_waves=len(singles),
                mixed_q_single_decoder_waves=sum(len({r["decoder_q"] for r in w}) > 1 for w in singles),
                unequal_prompt_waves=sum(len({r["prompt_q"] for r in w}) > 1 for w in waves),
                mixed_q_and_unequal_prompt_waves=sum(len({r["decoder_q"] for r in w}) > 1 and
                    len({r["prompt_q"] for r in w}) > 1 for w in singles),
                active_requests=envelope([len(w) for w in waves]),
                physical_total_q_single_decoder=envelope([sum(r["decoder_q"] for r in w) for w in singles]),
                encoder_prefix_observations=sum(r["encoder_prefix_before"] is not None for r in steps),
                encoder_prefix_q=envelope([r["encoder_prefix_before"] for r in steps
                                           if r["encoder_prefix_before"] is not None]),
                requests_by_path=dict(Counter(r.path for r in selected)),
                head_tail_observations=sum(r["active_blocks_before"] == 2 for r in steps),
                offer_steps=dict(Counter(str(r["offer"]) if r["offer"] is not None else "unrecorded" for r in steps)),
                physical_visible_k_observations=0,
                pending_ticks=envelope([a["admitted"]-a["arrival"] for a in by_index.values()]),
                sojourn_ticks=envelope([e["tick"]-by_index[e["index"]]["arrival"]+1 for e in ends]),
                terminal=dict(Counter(e["reason"] for e in ends)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--replay", type=Path, help="optionally store all wave records on the archive host")
    args = parser.parse_args()
    model, digest, traces = load_index(args.index)
    output = dict(schema="mixedq-trace-workload-v1", model=model, index_sha256=digest, paths=len(traces),
                  questions=len(traces)//len(PATHS), seed=args.seed, time_unit="logical tick",
                  by_dataset={}, scenarios={})
    output["prompt_q"] = envelope([r.prompt_q for r in traces.values() if r.path == "uniform"])
    for dataset in sorted({r.dataset for r in traces.values()}):
        prompts = [r.prompt_q for r in traces.values() if r.dataset == dataset and r.path == "uniform"]
        output["by_dataset"][dataset] = dict(n=len(prompts), prompt_q=envelope(prompts))
    replays = {}
    for lane in (*PATHS, "mixed_paths"):
        for label, max_active, burst, interval in (("low", 4, 1, 4), ("steady", 16, 2, 1),
                                                  ("burst", 32, 32, 8)):
            key = f"{lane}/{label}"
            config = dict(lane=lane, max_active=max_active, burst=burst, interval=interval, seed=args.seed)
            replay = simulate(traces, **config)
            output["scenarios"][key] = dict(config=config, **describe(traces, replay))
            if args.replay:
                replays[key] = replay
    if args.replay:
        with args.replay.open("x") as fp:
            json.dump(dict(model=model, index_sha256=digest, scenarios=replays), fp, separators=(",", ":"))
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
