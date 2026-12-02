"""Evaluate blind total-Q interpolation on measured full decoder shapes."""
from __future__ import annotations

import argparse
from ast import literal_eval
from bisect import bisect_left
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def interpolate(points, x):
    """Interpolate within measured support only."""
    j = bisect_left(points, (x, -math.inf))
    if j < len(points) and points[j][0] == x:
        return points[j][1]
    if not 0 < j < len(points):
        return None
    (lo, y0), (hi, y1) = points[j-1:j+1]
    return y0 + (y1-y0) * (x-lo)/(hi-lo)


def envelope(rows, key):
    errors = sorted(abs(r[key]/r["ms"]-1) for r in rows if r.get(key) is not None)
    if not errors:
        return {"count": 0}
    return dict(count=len(errors), median=median(errors), p95=errors[math.ceil(.95*len(errors))-1],
                worst=errors[-1])


def evaluate(rows):
    # Held-out total Q removes every timing at that S, including repetitions and both prefixes.
    # Only uniform head-only medians anchor the curve. Other measured arms are evaluation data.
    anchors = defaultdict(list)
    for r in rows:
        if (r["match"], r["arm"]) == ("strict", "uniform"):
            anchors[r["prefix"], r["S"]].append(r["ms"])
    prefixes = sorted({p for p, _ in anchors})
    observed = []
    for r in rows:
        if (r["match"] == "strict" and r["arm"] in ("mixed", "one_big")) or r["match"] == "cross_n":
            pooled = defaultdict(list)
            native = []
            for (p, s), times in anchors.items():
                if s != r["S"]:
                    pooled[s].extend(times)
                    if p == r["prefix"]:
                        native.append((s, median(times)))
            q_only = interpolate(sorted((s, median(ts)) for s, ts in pooled.items()), r["S"])
            q_prefix = interpolate(sorted(native), r["S"])
            observed.append(dict(r, q_only=q_only, q_prefix=q_prefix))
    strict = [r for r in observed if r["match"] == "strict"]
    cross = [r for r in observed if r["match"] == "cross_n"]
    overlap = [r for r in strict if r["q_only"] is not None and r["q_prefix"] is not None]
    by_prefix = {p: envelope([r for r in strict if r["prefix"] == p], "q_prefix") for p in prefixes}
    return dict(strict_shapes=len(strict), cross_n_shapes=len(cross), prefixes=prefixes,
                pooled_q=envelope(strict, "q_only"), stratified_q=envelope(strict, "q_prefix"),
                common_support=dict(pooled_q=envelope(overlap, "q_only"),
                                    stratified_q=envelope(overlap, "q_prefix")),
                by_prefix=by_prefix, cross_n=dict(pooled_q=envelope(cross, "q_only"),
                                                  stratified_q=envelope(cross, "q_prefix")),
                observations=observed)


def fit_table(table):
    data = defaultdict(list)
    with table.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["status"] != "measured" or r["match"] not in {"strict", "cross_n"}:
                continue
            work = literal_eval(r["work"])
            key = f'{r["model"]}/{r["route"]}'
            data[key].append(dict(run=r["run"], sha256=r["sha256"], shape=r["case"], arm=r["arm"],
                                  match=r["match"], prefix=int(r["prefix"]), n=int(r["n"]),
                                  S=int(r["S"]), ms=float(r["median_ms"]),
                                  visible_work=work))
    return dict(schema="total-q-controlled-holdout-v1", source_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
                holdout="all anchors with the target total Q removed; no extrapolation",
                arms={key: evaluate(rows) for key, rows in sorted(data.items())})


def runtime_rows(trace):
    valid, rejected = [], 0
    previous = None
    for line in trace.read_text().splitlines():
        row = json.loads(line)
        if row["kind"] != "decoder":
            previous = None
            continue
        if (previous is not None and row["turn"] == previous["turn"] + 1
                and not (row["admitted"] or row["finished"] or previous["finished"])):
            ms = (row["monotonic_ns"]-previous["monotonic_ns"])/1e6
            if not ms > 0 or row["backend"] != previous["backend"]:
                raise ValueError("inconsistent runtime clock or backend")
            work = row["groups"]
            valid.append(dict(ms=ms, S=sum(g["q"] for g in work), n=len(work),
                              paired_qk=sum(p["q"] * p["k"] for g in work for p in g["parts"]),
                              route=row["backend"]))
        else:
            rejected += 1
        previous = row
    return valid, rejected


def fit_runtime(train_trace, test_trace):
    import numpy as np

    if train_trace.resolve() == test_trace.resolve():
        raise ValueError("hold out a different registered workload")
    train, skipped_train = runtime_rows(train_trace)
    test, skipped_test = runtime_rows(test_trace)
    routes = {r["route"] for r in train + test}
    if min(len(train), len(test)) < 10 or len(routes) != 1:
        raise ValueError("need two nonempty workload traces for the same backend")
    lo, hi = min(r["S"] for r in train), max(r["S"] for r in train)
    supported = [r for r in test if lo <= r["S"] <= hi]
    if not supported:
        raise ValueError("runtime traces do not share any supported total Q")
    out = {}
    for features in (("S",), ("S", "n")):
        def design(rows):
            return np.array([[1]+[r[k] for k in features] for r in rows])
        x = design(train)
        scale = np.maximum(abs(x).max(axis=0), 1)
        coeffs, _, rank, _ = np.linalg.lstsq(x/scale, [r["ms"] for r in train], rcond=None)
        if rank != len(coeffs):
            raise ValueError("rank-deficient calibration")
        predictions = design(supported) @ (coeffs/scale)
        per_wave = [dict(r, predicted_ms=float(p)) for r, p in zip(supported, predictions)]
        out["+".join(features)] = dict(errors=envelope(per_wave, "predicted_ms"),
                                      coefficients_ms=(coeffs/scale).tolist(),
                                      nonpositive=int(sum(predictions <= 0)))
    return dict(schema="llada-queue-heldout-cost-v1", route=next(iter(routes)),
                scope="wall time between consecutive decoder records, excluding prefill and completion boundaries",
                train=dict(source=train_trace.parent.name, rows=len(train), skipped=skipped_train,
                           sha256=hashlib.sha256(train_trace.read_bytes()).hexdigest()),
                test=dict(source=test_trace.parent.name, rows=len(test), supported=len(supported),
                          skipped=skipped_test, sha256=hashlib.sha256(test_trace.read_bytes()).hexdigest()),
                train_S=[lo, hi], model=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--runtime-test", type=Path, help="fit using a queue trace and hold out this second trace")
    args = p.parse_args()
    result = fit_runtime(args.table, args.runtime_test) if args.runtime_test else fit_table(args.table)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
