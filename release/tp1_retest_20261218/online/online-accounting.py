"""Freeze arrivals and audit one short open-loop serving run without a GPU."""

import argparse
import hashlib
from itertools import cycle
import json
import math
import random
from pathlib import Path


NS = 1_000_000_000
WARM_END = 15 * NS
LOAD_END = 75 * NS
DRAIN_END = 105 * NS
WINDOW_S = (LOAD_END - WARM_END) / NS
STATUSES = {"ok", "rejected", "timeout", "error"}


def arrival_trace(ids, rate, seed, *, repeat_roster=False):
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("request rate must be positive and finite")
    if not ids or not all(isinstance(rid, str) and rid for rid in ids) or len(ids) != len(set(ids)):
        raise ValueError("the frozen request list must contain unique nonempty string IDs")
    rng = random.Random(seed)
    at = rng.expovariate(rate)
    rows = []
    for ordinal, sample_id in enumerate(cycle(ids) if repeat_roster else ids):
        arrival_ns = int(at * NS)
        if arrival_ns >= LOAD_END:
            break
        rows.append({"rid": f"online-{ordinal:06d}", "sample_id": sample_id, "arrival_ns": arrival_ns})
        at += rng.expovariate(rate)
    if at * NS < LOAD_END:
        raise ValueError("the frozen request list is too short for this arrival trace")
    if not any(r["arrival_ns"] >= WARM_END for r in rows):
        raise ValueError("the scheduled measurement window is empty")
    return {"schema": 1, "rate_req_s": rate, "seed": seed, "requests": rows}


def percentile90(values):
    if not values:
        return None
    values = sorted(values)
    index = 0.9 * (len(values) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    return values[lower] + (index - lower) * (values[upper] - values[lower])


def ns(value):
    if type(value) is not int or not 0 <= value <= DRAIN_END:
        raise ValueError(f"invalid timestamp: {value!r}")
    return value


def validate_request(row, arrival):
    submitted, admitted = (row.get(k) for k in ("submitted_ns", "admitted_ns"))
    end = ns(row["finished_ns"])
    status = row["status"]
    if end < arrival or status not in STATUSES:
        raise ValueError(f"invalid terminal record for {row['rid']}")
    if submitted is not None and not arrival <= ns(submitted) <= end:
        raise ValueError(f"invalid submission time for {row['rid']}")
    if admitted is not None and (submitted is None or not submitted <= ns(admitted) <= end):
        raise ValueError(f"invalid admission time for {row['rid']}")
    if status == "ok" and admitted is None:
        raise ValueError(f"no admission event for {row['rid']}")
    chunks = row["chunks"]
    previous = admitted
    output_tokens = 0
    for chunk in chunks:
        at, tokens = ns(chunk["at_ns"]), chunk["tokens"]
        if previous is None or not previous <= at <= end or type(tokens) is not int or tokens < 1:
            raise ValueError(f"invalid committed output stream for {row['rid']}")
        previous = at
        output_tokens += tokens
    if type(row["output_tokens"]) is not int or output_tokens != row["output_tokens"] or output_tokens > 512:
        raise ValueError(f"output count differs from the committed events for {row['rid']}")
    return submitted, admitted, end, chunks


def activity(intervals, cap):
    changes = {WARM_END: 0, LOAD_END: 0}
    for start, end in intervals:
        start, end = max(start, WARM_END), min(end, LOAD_END)
        if start < end:
            changes[start] = changes.get(start, 0) + 1
            changes[end] = changes.get(end, 0) - 1
    active = peak = longest = at_cap = 0
    time_by_batch = {}
    times = sorted(changes)
    for start, end in zip(times, times[1:]):
        active += changes[start]
        peak = max(peak, active)
        time_by_batch[active] = time_by_batch.get(active, 0) + end - start
        at_cap = at_cap + end - start if active >= cap else 0
        longest = max(longest, at_cap)
    return peak, longest, {batch: elapsed / NS for batch, elapsed in sorted(time_by_batch.items())}


def summarize(trace, records, cap, slo_ms):
    if type(cap) is not int or cap < 1 or not math.isfinite(slo_ms) or slo_ms <= 0:
        raise ValueError("invalid active request cap or TPOT SLO")
    if trace["schema"] != 1 or not math.isfinite(trace["rate_req_s"]) or trace["rate_req_s"] <= 0:
        raise ValueError("invalid arrival trace schema or rate")
    arrivals = {row["rid"]: ns(row["arrival_ns"]) for row in trace["requests"]}
    actual = {row["rid"]: row for row in records}
    if (len(arrivals) != len(trace["requests"]) or len(actual) != len(records)
            or actual.keys() != arrivals.keys() or any(at >= LOAD_END for at in arrivals.values())):
        raise ValueError("result must include one terminal record per planned arrival")
    inflight_start = inflight_end = submitted_window = finished_window = output_window = 0
    measured = short = single_chunk = 0
    by_status = dict.fromkeys(sorted(STATUSES), 0)
    ttft, e2e, tpot, intervals = [], [], [], []
    output_lengths, first_chunks, send_lag, admission_wait = [], [], [], []
    for rid, at in arrivals.items():
        row = actual[rid]
        submitted, admitted, end, chunks = validate_request(row, at)
        inflight_start += at < WARM_END <= end
        inflight_end += at < LOAD_END <= end
        submitted_window += submitted is not None and WARM_END <= submitted < LOAD_END
        finished_window += row["status"] == "ok" and WARM_END <= end < LOAD_END
        output_window += sum(chunk["tokens"] for chunk in chunks if WARM_END <= chunk["at_ns"] < LOAD_END)
        if admitted is not None:
            intervals.append((admitted, end))
        if at < WARM_END:
            continue
        measured += 1
        by_status[row["status"]] += 1
        if submitted is not None:
            send_lag.append((submitted - at) / 1e6)
        if admitted is not None:
            admission_wait.append((admitted - submitted) / 1e6)
        if row["status"] != "ok":
            continue
        count = row["output_tokens"]
        output_lengths.append(count)
        e2e.append((end - at) / 1e6)
        short += count < 2
        single_chunk += len(chunks) == 1
        if chunks:
            first_chunks.append(chunks[0]["tokens"])
            first, last = chunks[0]["at_ns"], chunks[-1]["at_ns"]
            ttft.append((first - at) / 1e6)
            if count > 1:
                tpot.append((last - first) / (count - 1) / 1e6)
    if not measured:
        raise ValueError("the scheduled measurement window is empty")
    peak, longest, time_by_batch = activity(intervals, cap)
    failed = measured - by_status["ok"]
    stable = (failed == 0 and peak <= cap and longest < 10 * NS
              and finished_window >= 0.95 * measured
              and inflight_end - inflight_start <= max(2, 0.05 * measured))
    p90 = percentile90(tpot)
    return {
        "offered_rate_req_s": trace["rate_req_s"], "poisson_seed": trace["seed"],
        "scheduled_req_s": measured / WINDOW_S, "submitted_req_s": submitted_window / WINDOW_S,
        "completed_req_s": finished_window / WINDOW_S, "output_tok_s": output_window / WINDOW_S,
        "measurement_arrivals": measured, "measurement_failed": failed,
        "measurement_fail_rate": failed / measured, "measurement_status_counts": by_status,
        "p90_tpot_ms": p90, "p90_ttft_ms": percentile90(ttft), "p90_e2e_ms": percentile90(e2e),
        "tpot_samples": len(tpot), "outputs_under_two_tokens": short, "single_chunk_outputs": single_chunk,
        "p90_first_chunk_tokens": percentile90(first_chunks), "p90_send_lag_ms": percentile90(send_lag),
        "p90_admission_wait_ms": percentile90(admission_wait),
        "mean_completed_output_tokens": sum(output_lengths) / len(output_lengths) if output_lengths else None,
        "backlog_at_window_start": inflight_start, "backlog_at_window_end": inflight_end,
        "peak_active": peak, "longest_at_cap_s": longest / NS, "active_batch_seconds": time_by_batch,
        "stable": stable, "slo_ms": slo_ms,
        "observed_slo_pass": stable and p90 is not None and p90 <= slo_ms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("trace")
    make.add_argument("roster", type=Path, help="JSON array of frozen request IDs")
    make.add_argument("--rate", type=float, required=True)
    make.add_argument("--seed", type=int, required=True)
    make.add_argument("--repeat-roster", action="store_true")
    score = modes.add_parser("summarize")
    score.add_argument("trace", type=Path)
    score.add_argument("receipt", type=Path)
    score.add_argument("--cap", type=int, default=256)
    score.add_argument("--slo-ms", type=float, choices=(50, 100), required=True)
    args = parser.parse_args()
    if args.mode == "trace":
        result = arrival_trace(json.loads(args.roster.read_bytes()), args.rate, args.seed,
                               repeat_roster=args.repeat_roster)
    else:
        raw = args.trace.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        receipt = json.loads(args.receipt.read_bytes())
        if receipt["trace_sha256"] != digest:
            raise ValueError("receipt does not match the published arrival trace")
        result = summarize(json.loads(raw), receipt["requests"], args.cap, args.slo_ms)
        result["trace_sha256"] = digest
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
