"""Evaluate blind total-Q interpolation on measured full decoder shapes."""
from __future__ import annotations

import argparse
from ast import literal_eval
from bisect import bisect_left
from collections import Counter, defaultdict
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


class NoPositiveTimingFit(ValueError):
    """Every candidate predicts a nonpositive time within the training range."""


def fit_segments(x, y):
    """Select one to three continuous affine segments using training data only."""
    from itertools import combinations

    import numpy as np

    if len(x) != len(y):
        raise ValueError("need one measured time for each actual total Q")
    grouped = defaultdict(list)
    for q, ms in zip(x, y):
        grouped[q].append(ms)
    unique = sorted(grouped)
    if len(unique) < 5:
        raise ValueError("need at least five distinct training totals")
    values = np.array(unique, dtype=float)
    times = np.array([median(grouped[k]) for k in unique])
    scale = float(values[-1])
    candidates = (unique[3:-3] if len(unique) <= 30 else
                  sorted({unique[round(i*(len(unique)-1)/18)] for i in range(1,18)}))
    best = None
    for n in (0, 1, 2):
        for knots in combinations(candidates, n):
            bins = np.searchsorted(values, knots)
            if min(np.diff([0,*bins,len(unique)])) < 3:
                continue
            matrix = np.stack([np.ones_like(values), values/scale,
                               *[np.maximum(0, values-k)/scale for k in knots]], axis=-1)
            coeff, _, rank, _ = np.linalg.lstsq(matrix, times, rcond=None)
            if rank != matrix.shape[1]:
                continue
            prediction = matrix @ coeff
            if any(prediction <= 0):
                continue
            sse = float(((prediction-times)**2).sum())
            # Count estimated knot locations as parameters too.
            bic = len(unique)*math.log(max(sse/len(unique), 1e-12))+(2+2*n)*math.log(len(unique))
            if best is None or bic < best[0]:
                best = bic, knots, coeff
    if best is None:
        raise NoPositiveTimingFit("no strictly positive fit on the training support")
    bic, knots, coeff = best
    slopes = [float(sum(coeff[1:i+2])/scale) for i in range(len(knots)+1)]
    return dict(support=[unique[0],unique[-1]], breakpoints=list(knots), intercept_ms=float(coeff[0]),
                slopes_ms_per_q=slopes, train_distinct_S=len(unique), bic=bic)


def predict_segments(model, q):
    lo, hi = model["support"]
    if not lo <= q <= hi:
        return None
    slopes = model["slopes_ms_per_q"]
    return (model["intercept_ms"] + slopes[0]*q + sum((b-a)*max(0, q-k)
            for k, a, b in zip(model["breakpoints"], slopes, slopes[1:])))


def fit_attention_path(table):
    """Fit wall time with whole n and the tested total Q withheld from uniform training."""
    data = defaultdict(list)
    with table.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if r["match"] == "strict" and r["scope"] in ("reuse", "rebuild") and r["status"] == "measured":
                key = r["run"], r["sha256"], r["layer"], r["backend"], r["scope"]
                data[key].append(dict(n=int(r["n"]), S=int(r["actual_S"]), shape=r["shape"],
                                      distribution=r["distribution"], ms=float(r["wall_p50_us"])/1000))
    if not data:
        raise ValueError("no strict attention path data")
    reports = []
    for (run, sha, layer, backend, scope), rows in sorted(data.items()):
        uniform = [r for r in rows if r["distribution"] == "uniform"]
        checks = []
        for r in rows:
            if r["distribution"] == "uniform":
                continue
            anchors = [u for u in uniform if u["n"] != r["n"] and u["S"] != r["S"]]
            prediction = None
            if len({u["S"] for u in anchors}) >= 5:
                fit = fit_segments([u["S"] for u in anchors], [u["ms"] for u in anchors])
                prediction = predict_segments(fit, r["S"])
            checks.append(dict(r, prediction=prediction))
        by_distribution = {family: envelope([r for r in checks if r["distribution"] == family], "prediction")
                           for family in ("broad", "skew")}
        reference_fit = None
        if len({r["S"] for r in uniform}) >= 5:
            reference_fit = fit_segments([r["S"] for r in uniform], [r["ms"] for r in uniform])
        reports.append(dict(run=run, sha256=sha, layer=layer, route=backend, scope=scope, tested=len(checks),
                            uniform_fit=reference_fit,
                            heldout=envelope(checks, "prediction"), by_distribution=by_distribution,
                            observations=checks))
    return dict(schema="mixedq-attention-path-heldout-v1",
                source_sha256=hashlib.sha256(table.read_bytes()).hexdigest(), arms=reports)


TIMING_FIELDS = "iteration_wall_ms", "forward_cuda_ms"
LLADA_PLAN_PHASES = ("selection_and_reserve", "receipt_and_validation_plan", "native_plan_and_prepare",
                    "worker_and_bind", "model_submit", "logit_checks_and_kv_ledger", "sample_and_commit",
                    "final_bookkeeping", "stream_wait")


def summarize_profile(train, test):
    fits = {}
    for field in TIMING_FIELDS:
        if len({r["S"] for r in train}) < 5:
            fits[field] = {"status":"insufficient_training_totals"}
            continue
        try:
            model = fit_segments([r["S"] for r in train], [r[field] for r in train])
        except NoPositiveTimingFit:
            fits[field] = {"status": "no_positive_fit"}
            continue
        limits = [dict(r, ms=r[field], prediction=predict_segments(model, r["S"])) for r in test]
        buckets = defaultdict(list)
        for row in limits:
            if row["prediction"] is not None and "n" in row:
                buckets[row["n"]].append(row)
        by_active = {n:dict(envelope(rows,"prediction"),
                           median_measured_over_predicted=median(r["ms"]/r["prediction"] for r in rows))
                     for n,rows in sorted(buckets.items())}
        fits[field] = dict(model, heldout=envelope(limits, "prediction"), heldout_by_active=by_active)
    return dict(train=len(train), test=len(test), fits=fits)


def timing_mix(points):
    shares = [r["forward_cuda_ms"]/r["iteration_wall_ms"] for r in points]
    return dict(wall_median_ms=median(r["iteration_wall_ms"] for r in points),
                forward_median_ms=median(r["forward_cuda_ms"] for r in points),
                median_forward_share=median(shares),
                median_wall_minus_forward_ms=median(r["iteration_wall_ms"]-r["forward_cuda_ms"] for r in points))


def read_service_profile(trace):
    raw = trace.read_bytes()
    sidecar = trace.with_suffix(".profile.json")
    sealed = json.loads((sidecar if sidecar.exists() else trace.with_suffix(".json")).read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if sealed["status"] not in ("timing_validated", "pass") or sealed["trace_sha256"] != digest:
        raise ValueError("unverified service trace")
    waves = [json.loads(line) for line in raw.splitlines()]
    waves = [w for w in waves if w["kind"] == "decoder"]
    if any("phase_device_ms" in w["timing"] for w in waves):
        raise ValueError("detailed CUDA event traces are for phase diagnosis, not runtime fitting")
    expert_paths = {w.get("expert_backend") for w in waves}
    physical_paths = {w.get("backend") for w in waves}
    if len(expert_paths) != 1 or len(physical_paths) != 1:
        raise ValueError("missing service waves or mixed attention/expert backends")
    if [w["timing"]["sample"] for w in waves] != list(range(1,sealed["stats"]["waves"]+1)):
        raise ValueError("missing physical service samples")
    points = []
    for w in waves[8:]:
        if w["admitted"]:
            continue  # An async prompt prefill immediately before the wall window can drain inside it.
        groups = w["groups"]
        sample = w["timing"]
        if not 0 < sample["forward_cuda_ms"] <= sample["iteration_wall_ms"]:
            raise ValueError("invalid direct service timing")
        if any(sum(p["q"] for p in g["parts"]) != g["q"] for g in groups):
            raise ValueError("physical service Q did not reconcile")
        visible_pairs = sum(p["q"] * p["k"] for g in groups for p in g["parts"])
        points.append(dict(S=sum(g["q"] for g in groups), n=len(groups), P=visible_pairs, rids={g["rid"] for g in groups},
                           encoder_q=sum(g.get("encoder_q",0) for g in groups),
                           **{f:sample[f] for f in TIMING_FIELDS}))
    summary = dict(model=sealed["family"], route=sealed["backend"], expert_backend=next(iter(expert_paths)),
                  physical_route=next(iter(physical_paths)),
                  trace=f"{trace.parent.name}/{trace.name}", trace_sha256=digest,
                  gpu_uuid=(trace.parent/"gpu.uuid").read_text().strip(),
                  throughput=sealed["stats"], status=sealed["status"], service_postcheck=sealed.get("service_postcheck"),
                  excluded=len(waves)-len(points),
                  physical_S=[min(r["S"] for r in points),max(r["S"] for r in points)],
                  timed_encoder_commit_waves=sum(r["encoder_q"] > 0 for r in points),
                  timing_mix=timing_mix(points))
    return summary, points


def compare_service_plans(dual, comparison, *, comparison_mode="single"):
    """Compare phase timing within one backend, using only shared ordered wave shapes."""
    def load(trace, mode):
        raw = trace.read_bytes()
        receipt_raw = trace.with_suffix(".json").read_bytes()
        receipt = json.loads(receipt_raw)
        digest = hashlib.sha256(raw).hexdigest()
        if (receipt["status"], receipt["family"], receipt["llada_plan"], receipt["trace_sha256"]) != (
                "pass", "llada21", mode, digest):
            raise ValueError("expected a sealed LLaDA HTTP plan arm")
        http_raw = trace.with_suffix(".http.json").read_bytes()
        http = json.loads(http_raw)
        responses = {r["rid"]: (r["output_ids"], r["finish"]) for r in http["responses"]}
        stats = receipt["stats"]
        if (len(responses) != len(http["arrivals"]) or len(responses) != len(http["responses"])
                or len(responses) != stats["requests"] or any(r["status"] != 200 for r in http["responses"])):
            raise ValueError("incomplete HTTP responses")
        waves = [r for r in map(json.loads, raw.splitlines()) if r["kind"] == "decoder"]
        if len(waves) != stats["waves"]:
            raise ValueError("incomplete wave trace")
        groups = defaultdict(list)
        for wave in waves[8:]:
            if wave["admitted"]:
                continue
            sample = wave["timing"]
            phase = sample["phase_wall_ms"]
            if set(phase) != set(LLADA_PLAN_PHASES) or abs(sum(phase.values()) - sample["iteration_wall_ms"]) > .001:
                raise ValueError("incomplete phase timing")
            # Keep row order, per-group Q, and visible lengths. Physical address
            # ownership and writes are audited separately for each execution.
            shape = tuple((g["rid"], g["offer"], g["q"], g["prefix"], g["phase"],
                           tuple((p["kind"], p["q"], p["k"]) for p in g["parts"])) for g in wave["groups"])
            planning = phase["receipt_and_validation_plan"] + phase["native_plan_and_prepare"]
            groups[shape].append({f:sample[f] for f in TIMING_FIELDS} | phase | {"planning_wall_ms": planning})
        card = (trace.parent/"gpu.uuid").read_text().strip()
        by_active = {}
        for label, lo, hi in (("up_to_8", 1, 8), ("9_to_16", 9, 16), ("17_plus", 17, math.inf)):
            measured = [row for shape, rows in groups.items() if lo <= len(shape) <= hi for row in rows]
            if measured:
                by_active[label] = dict(samples=len(measured), medians_ms={
                    field: median(row[field] for row in measured) for field in (*TIMING_FIELDS, "planning_wall_ms")
                })
        info = dict(trace=f"{trace.parent.name}/{trace.name}", trace_sha256=digest,
                    receipt_sha256=hashlib.sha256(receipt_raw).hexdigest(),
                    response_receipt_sha256=hashlib.sha256(http_raw).hexdigest(),
                    stats=stats, included=sum(map(len, groups.values())), unpaired_by_active=by_active)
        return (card, receipt["backend"], stats["manifest_sha256"], receipt["max_active"], receipt["kv_slots"],
                http["arrivals"]), responses, groups, info

    old, old_responses, a, old_info = load(dual, "dual")
    new, new_responses, b, new_info = load(comparison, comparison_mode)
    if old != new or old_responses.keys() != new_responses.keys():
        raise ValueError("plan comparison changed device, backend, arrivals, or SGLang capacity")
    shared = a.keys() & b.keys()
    groups = [(shape, a[shape], b[shape]) for shape in sorted(shared)]
    metrics = TIMING_FIELDS + LLADA_PLAN_PHASES + ("planning_wall_ms",)
    summaries = {}
    for label, selected in [
        ("all_shared", groups),
        ("up_to_8", [g for g in groups if len(g[0]) <= 8]),
        ("9_to_16", [g for g in groups if 9 <= len(g[0]) <= 16]),
        ("17_plus", [g for g in groups if len(g[0]) >= 17]),
    ]:
        if not selected:
            continue
        m = {field: [(median(x[field] for x in aa), median(x[field] for x in bb))
                     for _,aa,bb in selected] for field in metrics}
        active = [len(shape) for shape,_,_ in selected]
        summaries[label] = dict(shapes=len(selected), active_range=[min(active), max(active)],
            samples_dual=sum(len(a) for _,a,_ in selected),
            samples_comparison=sum(len(b) for _,_,b in selected),
            phases={field:dict(dual_median_ms=median(x for x,_ in values),
                               comparison_median_ms=median(y for _,y in values),
                               paired_delta_ms=median(x-y for x,y in values),
                               p95_abs_paired_delta_ms=sorted(abs(x-y) for x,y in values)[math.ceil(.95*len(values))-1])
                    for field,values in m.items()})
    exact_ids = sum(old_responses[r][0] == new_responses[r][0] for r in old_responses)
    term_changes = sum(old_responses[r][1] != new_responses[r][1] for r in old_responses)
    return dict(gpu_uuid=old[0], route=old[1], arrival_sha256=old[2], dual=old_info,
                comparison_mode=comparison_mode, comparison=new_info,
                shared_shapes=summaries, exact_ids=exact_ids, changed_finish_metadata=term_changes)


def service_profile_key(summary):
    return summary["model"], summary["route"], summary["expert_backend"], summary["physical_route"]


def service_profile(trace, holdouts):
    summary, points = read_service_profile(trace)
    key = service_profile_key(summary)
    if key in holdouts:
        other, test = holdouts[key]
        if summary["gpu_uuid"] != other["gpu_uuid"] or set().union(*(r["rids"] for r in points)) & set().union(
                *(r["rids"] for r in test)):
            raise ValueError("service holdout must use the same card and disjoint registered requests")
        train = points
        policy = {"holdout": other, "holdout_display_points": profile_bins(test)}
    else:
        split = len(points)*2//3
        test = points[split:]
        forbidden = set().union(*(r["rids"] for r in test))
        train = [r for r in points[:split] if not r["rids"] & forbidden]
        policy = {"purged":split-len(train)}
    return dict(summary, **summarize_profile(train, test), **policy, display_points=profile_bins(points))


def _service_manifest(trace, points, summary):
    raw = trace.with_suffix(".http.json").read_bytes()
    manifest = json.loads(raw)
    indices = {r["index"] for r in manifest["arrivals"]}
    expected = {f"workload-{i:03d}" for i in indices}
    observed = {r["rid"] for r in manifest["responses"] if r["status"] == 200}
    if (len(indices) != len(manifest["arrivals"]) or len(indices) != summary["throughput"]["requests"]
            or len(expected) != len(manifest["responses"]) or observed != expected
            or any(not r["rids"] <= expected for r in points)):
        raise ValueError("incomplete or inconsistent registered service manifest")
    decoder = [r for r in map(json.loads, trace.read_bytes().splitlines()) if r["kind"] == "decoder"]
    actual_routes = {r["backend"] for r in decoder}
    if len(actual_routes) != 1 or any(len(r["groups"]) != len({g["rid"] for g in r["groups"]}) for r in decoder):
        raise ValueError("service trace has mixed physical backends or duplicate active requests")
    sidecar = trace.with_suffix(".profile.json")
    seal = json.loads((sidecar if sidecar.exists() else trace.with_suffix(".json")).read_bytes())
    settings = {k: seal.get(k) for k in ("max_active", "kv_slots", "llada_plan")}
    return indices, next(iter(actual_routes)), hashlib.sha256(raw).hexdigest(), settings


def _service_code_receipt(trace):
    raw = (trace.parent / "code.sha256").read_bytes()
    files = {}
    for line in raw.decode().splitlines():
        checksum, path = line.split(maxsplit=1)
        files[path] = checksum
    runtime = {path: checksum for path, checksum in files.items() if not path.startswith("tools/")}
    if not runtime:
        raise ValueError("no runtime source fingerprint in the service receipt")
    return runtime, files, hashlib.sha256(raw).hexdigest()


def compare_gemma_service_routes(direct_path, candidate_path):
    """Compare one registered arrival trace between two full-layer routes."""
    def read(trace):
        summary, points = read_service_profile(trace)
        ids, route, http_digest, settings = _service_manifest(trace, points, summary)
        manifest = json.loads(trace.with_suffix(".http.json").read_bytes())
        receipt = json.loads(trace.with_suffix(".json").read_bytes())
        if (summary["model"], receipt["status"], route) != ("gemma", "pass", summary["physical_route"]):
            raise ValueError("expected a completed Gemma HTTP service receipt")
        source, _, code_digest = _service_code_receipt(trace)
        # The guard emits these extra checksums only when the compact route is selected.
        source = {path: value for path, value in source.items() if not path.endswith((
            "/0006-bdlm-gemma-compact-q-tiles.patch", "/triton_ops/extend_attention.py"))}
        decoder = [wave for wave in map(json.loads, trace.read_bytes().splitlines()) if wave["kind"] == "decoder"]
        path_flags = {(w.get("logit_storage"), w.get("canonical_plan_reused"),
                       w.get("encoder_requirements_shared")) for w in decoder}
        if len(path_flags) != 1 or decoder[-1]["pool"] != dict(
                request_rows=settings["max_active"], kv_slots=settings["kv_slots"]):
            raise ValueError("inconsistent execution path or SGLang lease recovery")
        matching = defaultdict(list)
        for w in decoder[8:]:
            if not w["admitted"]:
                encoded = json.dumps(w["groups"], separators=(",", ":"), sort_keys=True).encode()
                matching[hashlib.sha256(encoded).hexdigest()].append(w["timing"])
        responses = {r["rid"]: (r["finish"], r["output"]) for r in manifest["responses"]}
        identity = (ids, manifest["arrivals"], summary["gpu_uuid"], summary["expert_backend"], settings,
                    source, path_flags, route.partition("/")[0])
        return identity, matching, responses, dict(summary, http_manifest_sha256=http_digest,
                                                   code_receipt_sha256=code_digest)

    a, before, responses_a, direct = read(direct_path)
    b, after, responses_b, candidate = read(candidate_path)
    if a != b or direct["physical_route"] == candidate["physical_route"]:
        raise ValueError("A/B must retain one device, source, arrival trace and execution policy except full attention")
    shared = before.keys() & after.keys()
    timings = {}
    for field in TIMING_FIELDS:
        ratios = sorted(median(w[field] for w in after[k]) / median(w[field] for w in before[k]) for k in shared)
        if ratios:
            timings[field] = dict(median=median(ratios), p95=ratios[math.ceil(.95*len(ratios))-1], max=ratios[-1])
    return dict(direct=direct, candidate=candidate, shared_geometry=len(shared),
                shared_direct_waves=sum(len(before[k]) for k in shared),
                shared_candidate_waves=sum(len(after[k]) for k in shared), matched_timing_ratio=timings,
                equal_finish_counts=sum(responses_a[k][0]==responses_b[k][0] for k in responses_a),
                equal_output_lengths=sum(responses_a[k][1]==responses_b[k][1] for k in responses_a))


def compare_gemma_dynamic_replay(receipts):
    """Compare recorded physical geometry under one registered external budget trace."""
    def load(path, route):
        trace = path.with_suffix(".jsonl")
        raw = trace.read_bytes()
        data = json.loads(path.read_bytes())
        sha = hashlib.sha256(raw).hexdigest()
        if (data["family"], data["mode"], data["backend"], data["status"], data["trace_sha256"]) != (
                "gemma", "dynamic", route, "pass", sha):
            raise ValueError(f"unsealed dynamic {route} receipt")
        waves = [r for r in map(json.loads, raw.splitlines()) if r["kind"] == "decoder"]
        if len(waves) != data["physical_waves"] or waves[-1]["pool"] != data["pool"]:
            raise ValueError(f"physical waves or lease recovery differ from receipt: {path}")
        keys = ("expert_backend", "backend", "logit_storage",
                "canonical_plan_reused", "encoder_requirements_shared")
        policy = {tuple(w.get(k) for k in keys) for w in waves}
        if len(policy) != 1:
            raise ValueError(f"dynamic replay changed runtime policy: {path}")
        source, _, code_sha = _service_code_receipt(trace)
        identity = dict(gpu=(path.parent/"gpu.uuid").read_text().strip(), code_sha256=code_sha,
                        budget_trace_sha256=data["budget_trace_sha256"], policy=dict(zip(keys, next(iter(policy)))))
        summary = dict(route=route, source=f"{path.parent.name}/{path.name}", trace_sha256=sha,
                       receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       waves=len(waves), mixed_waves=data["mixed_waves"], pool=data["pool"],
                       F=sum(r["F"] for r in data["requests"].values()), Q=sum(r["Q"] for r in data["requests"].values()))
        return identity, source, data["requests"], waves, summary

    a, source_a, requests_a, waves_a, fa2 = load(receipts[0], "flashinfer_fa2")
    b, source_b, requests_b, waves_b, fa3 = load(receipts[1], "sgl_fa3")
    policy_a, policy_b = a["policy"], b["policy"]
    route_a, route_b = (p.pop("backend") for p in (policy_a, policy_b))
    if (a != b or source_a != source_b or route_a != "flashinfer_fa2/sglang_triton"
            or route_b != "sgl_fa3/sglang_triton" or requests_a.keys() != requests_b.keys()):
        raise ValueError("dynamic replays must retain one device, source and policy except sliding attention")

    def indexed(waves):
        result = defaultdict(list)
        for wave in waves[8:]:
            if not wave["admitted"]:
                key = json.dumps(wave["groups"], sort_keys=True, separators=(",", ":"))
                result[key].append(wave)
        return result

    x, y = indexed(waves_a), indexed(waves_b)
    pairs = [(l, r) for key in sorted(x.keys() & y.keys()) for l, r in zip(x[key], y[key])]
    mixed = [(l, r) for l, r in pairs if len({g["offer"] for g in l["groups"]}) > 1]

    def describe(samples):
        values = sorted(samples)
        if not values:
            return dict(count=0)
        return dict(count=len(values), median=median(values), p95=values[math.ceil(.95*len(values))-1])

    def timing(pairs):
        result = {}
        for field in ("forward_cuda_ms", "iteration_wall_ms"):
            values = [(l["timing"][field], r["timing"][field]) for l, r in pairs]
            if any(not (math.isfinite(x) and math.isfinite(y) and min(x, y) > 0) for x, y in values):
                raise ValueError("invalid paired runtime clocks")
            result[field] = dict(fa2=describe(x for x,_ in values), fa3=describe(y for _,y in values),
                                 ratio_fa3_fa2=describe(y/x for x,y in values))
        return result

    fields = ("F", "Q", "finish", "output_sha256", "wave_sha256", "encoder_F")
    exact = {k: sum(requests_a[r][k] == requests_b[r][k] for r in requests_a) for k in fields}
    return dict(schema="mixedq-gemma-sliding-dynamic-v1", identity=dict(a, full_attention="sglang_triton"),
                fa2=fa2, fa3=fa3,
                requests=len(requests_a), exact_request_fields=exact,
                same_ordered_geometry=[r["groups"] for r in waves_a] == [r["groups"] for r in waves_b],
                compared=dict(all=timing(pairs), mixed=timing(mixed)))


def compare_gemma_live_waves(path, *, warmup=4):
    """Reduce same-state serving iterations and validate Q-only on a different cohort."""
    raw = path.read_bytes()
    meta, *pairs, terminal = list(map(json.loads, raw.splitlines()))
    if (meta["schema"] != "mixedq-gemma-live-wave-paired-v1" or
            terminal != {"kind":"terminal", "status":"pass"} or not pairs):
        raise ValueError("unsealed same-state Gemma replay")
    routes = ("flashinfer_fa2", "sgl_fa3")
    balanced = "timing_replicates" in pairs[0]
    for p in pairs:
        n, actual = p["n"], p["actual_q"]
        if (p["kind"] != "pair" or len(actual) != n or len(p["offers"]) != n or
                any(not 0 < q <= offered for q, offered in zip(actual, p["offers"], strict=True))
                or sum(actual) != sum(p["group_q"]) or set(p["order"]) != set(routes)):
            raise ValueError("same-state replay did not reconcile its physical row count")
        p["S"] = sum(actual)
        for r in routes:
            timing = p["timing"][r]
            cuda, wall = (timing[f] for f in ("forward_cuda_ms", "iteration_wall_ms"))
            if not math.isfinite(cuda) or not math.isfinite(wall) or not 0 < cuda <= wall:
                raise ValueError("unsealed same-state forward or wall timing")
        if balanced:
            order, repeats = p["order"], p["timing_replicates"]
            quartets = [order[start:start + 4] for start in range(0, len(order), 4)]
            if (len(order) not in (4, 8) or len(repeats) != len(order)
                    or any(q != q[::-1] or q[0] == q[1] for q in quartets)
                    or len({q[0] for q in quartets}) != len(quartets)):
                raise ValueError("counterbalanced replay must use distinct ABBA/BAAB quartets")
            if any(not 0 < t["forward_cuda_ms"] <= t["iteration_wall_ms"] < math.inf for t in repeats):
                raise ValueError("unsealed counterbalanced repeat")
            if any("post_work_sha256" in t for t in repeats):
                work = [t["post_work_sha256"] for t in repeats]
                if p["same_post_work"] != (len(set(work)) == 1):
                    raise ValueError("post-forward work signature changed in the repeats")
            for route in routes:
                for key in TIMING_FIELDS:
                    values = [r[key] for r, name in zip(repeats, order, strict=True) if name == route]
                    if not math.isclose(sum(values)/len(values), p["timing"][route][key]):
                        raise ValueError("representative timing differs from counterbalanced repeats")
    kept = [p for p in pairs if p["wave"] >= warmup]
    compatible = [p for p in kept if p["same_post_work"]]
    mixed = [p for p in kept if len(set(p["actual_q"])) > 1]

    def describe(samples):
        values = sorted(samples)
        return (dict(count=len(values), median=median(values), p95=values[math.ceil(.95*len(values))-1])
                if values else dict(count=0))

    def timing(rows):
        stats = {}
        for field in TIMING_FIELDS:
            xy = [(p["timing"][routes[0]][field], p["timing"][routes[1]][field]) for p in rows]
            stats[field] = dict(fa2=describe(a for a,_ in xy), fa3=describe(b for _,b in xy),
                                ratio_fa3_fa2=describe(b/a for a,b in xy))
        return stats

    balance_receipt, quartet_receipt, orientation_delta = {}, {}, {}
    if balanced:
        adjacent = {f"{a}_first": defaultdict(list) for a in routes}
        outside = {a: defaultdict(list) for a in routes}
        deltas = defaultdict(list)
        for p in kept:
            order, repeats = p["order"], p["timing_replicates"]
            for key in TIMING_FIELDS:
                adjacent_ratios = {r: [] for r in routes}
                quartet_ratios = {}
                for i in range(0, len(order), 4):
                    a, b = order[i:i + 2]
                    v, w, x, y = [repeat[key] for repeat in repeats[i:i + 4]]
                    # Normalize every ratio to FA3 / FA2.
                    if a == routes[0]:
                        adjacent_ratios[a].append(w/v)
                        adjacent_ratios[b].append(x/y)
                        quartet_ratios[a] = (w+x)/(v+y)
                    else:
                        adjacent_ratios[a].append(v/w)
                        adjacent_ratios[b].append(y/x)
                        quartet_ratios[a] = (v+y)/(w+x)
                for route, values in adjacent_ratios.items():
                    adjacent[f"{route}_first"][key].append(sum(values)/len(values))
                for route, value in quartet_ratios.items():
                    outside[route][key].append(value)
                if len(quartet_ratios) == len(routes):
                    deltas[key].append(quartet_ratios[routes[1]] - quartet_ratios[routes[0]])
        balance_receipt = {order: {k:describe(v) for k,v in group.items()} for order,group in adjacent.items()}
        quartet_receipt = {route: {k:describe(v) for k,v in group.items()} for route,group in outside.items()}
        orientation_delta = {key: describe(values) for key, values in deltas.items()}

    profiles = {}
    for left in sorted({r["cohort"] for r in kept}):
        by_route = {}
        for route in routes:
            train, test = [], []
            for p in kept:
                row = dict(S=p["S"], n=p["n"], **{f:p["timing"][route][f] for f in TIMING_FIELDS})
                (train if p["cohort"] == left else test).append(row)
            by_route[route] = dict(summarize_profile(train, test), model="gemma", route=route,
                                   expert_backend=meta["experts"], display_points=train, holdout_display_points=test)
        profiles[str(left)] = by_route
    return dict(schema="mixedq-gemma-live-wave-cost-v1", meta=meta,
                source=f"{path.parent.name}/{path.name}", sha256=hashlib.sha256(raw).hexdigest(),
                warmup_per_cohort=warmup, total_pairs=len(pairs), kept_pairs=len(kept),
                unmatched_post_work=len(kept)-len(compatible), park_waves=sum(bool(p["parked"]) for p in pairs),
                five_actual_tiers=sum(set(p["actual_q"]) == {32,64,128,256,512} for p in pairs),
                compared=dict(all_same_input=timing(kept), mixed_same_input=timing(mixed),
                              same_post_work=timing(compatible),
                              mixed_same_post_work=timing([p for p in mixed if p["same_post_work"]]),
                              by_first_arm={route: timing([p for p in kept if p["order"][0]==route]) for route in routes}),
                adjacent_ratios_fa3_fa2=balance_receipt,
                quartet_ratios_fa3_fa2_by_outside_arm=quartet_receipt,
                same_state_quartet_ratio_delta_fa3_outside_minus_fa2_outside=orientation_delta,
                holdout_by_train_cohort=profiles, observations=pairs)


def refit_service_curve(points, field, baseline, *, extra=None):
    import numpy as np

    q = np.array([r["S"] for r in points], dtype=float)
    q_scale = max(q)
    knots = baseline["breakpoints"]
    columns = [np.ones_like(q), q/q_scale, *[np.maximum(0, q-k)/q_scale for k in knots]]
    if extra:
        values = np.array([r[extra] for r in points], dtype=float)
        extra_scale = max(values)
        if not extra_scale > 0:
            raise ValueError(f"nonpositive training scale for {extra}")
        columns.append(values/extra_scale)
    design = np.stack(columns, axis=-1)
    fit, _, rank, singular = np.linalg.lstsq(design, [r[field] for r in points], rcond=None)
    if rank != design.shape[1]:
        raise ValueError(f"service model columns are not identifiable for {extra}")
    slopes = [float(sum(fit[1:i+2])/q_scale) for i in range(len(knots)+1)]
    model = dict(support=baseline["support"], breakpoints=knots, intercept_ms=float(fit[0]),
                 slopes_ms_per_q=slopes, scaled_condition=float(singular[0]/singular[-1]))
    return model, float(fit[-1]/extra_scale) if extra else 0.


def compare_service_feature(train_path, holdout_path, *, feature):
    """Hold out whole registered requests. Compare nested fits on the same wave rows."""
    training, train = read_service_profile(train_path)
    holdout, test = read_service_profile(holdout_path)
    train_ids, train_route, train_sha, train_cfg = _service_manifest(train_path, train, training)
    test_ids, test_route, test_sha, test_cfg = _service_manifest(holdout_path, test, holdout)
    train_runtime, train_code, train_code_sha = _service_code_receipt(train_path)
    test_runtime, test_code, test_code_sha = _service_code_receipt(holdout_path)
    config = ("model", "route", "expert_backend", "gpu_uuid")
    if (train_ids & test_ids or train_route != test_route or train_cfg != test_cfg or train_runtime != test_runtime
            or any(training[k] != holdout[k] for k in config)):
        raise ValueError("need independent requests on the same hardware and physical route")
    n_support = defaultdict(list)
    for row in train:
        n_support[row["n"]].append(row["S"])
    support = {n: (min(values), max(values)) for n, values in n_support.items()}
    label = f"S_and_{feature}"
    coefficient = {"n": "ms_per_active", "P": "ms_per_visible_pair"}[feature]
    feature_support = min(r[feature] for r in train), max(r[feature] for r in train)
    formulas = {}
    for field in TIMING_FIELDS:
        legacy = fit_segments([r["S"] for r in train], [r[field] for r in train])
        q_only, empty = refit_service_curve(train, field, legacy)
        expanded, slope = refit_service_curve(train, field, legacy, extra=feature)
        q_only[coefficient], expanded[coefficient] = empty, slope
        rows = []
        for r in test:
            pred = predict_segments(q_only, r["S"])
            if pred is None:
                continue
            lo, hi = support.get(r["n"], (math.inf, -math.inf))
            rows.append(dict(S=r["S"], n=r["n"], ms=r[field], in_n_support=lo <= r["S"] <= hi,
                             in_feature_support=feature_support[0] <= r[feature] <= feature_support[1], S_only=pred,
                             **{label: predict_segments(expanded, r["S"]) + slope * r[feature]}))

        def errors(observations):
            summaries = {}
            for k in ("S_only", label):
                residuals = sorted(abs(r[k]-r["ms"]) for r in observations)
                result = dict(envelope(observations, k), nonpositive=sum(r[k] <= 0 for r in observations))
                if residuals:
                    result.update(median_absolute_ms=median(residuals),
                                  p95_absolute_ms=residuals[math.ceil(.95*len(residuals))-1])
                summaries[k] = result
            return summaries

        by_n = {n: errors([r for r in rows if r["n"] == n]) for n in sorted({r["n"] for r in rows})}
        formulas[field] = dict(original_s_curve=legacy, S_only=q_only, **{label: expanded},
                               within_S=errors(rows), within_S_and_observed_n=errors(
                                   [r for r in rows if r["in_n_support"]]),
                               outside_S=len(test)-len(rows), by_n=by_n)
        if feature == "P":
            formulas[field]["within_S_and_P"] = errors([r for r in rows if r["in_feature_support"]])
    extra_evidence = dict(P_support=feature_support) if feature == "P" else {}
    return dict(training=training, holdout=holdout, physical_route=train_route, service_capacity=train_cfg,
                registered_http_sha256=[train_sha, test_sha], requests=[len(train_ids), len(test_ids)],
                code_receipt_sha256=[train_code_sha, test_code_sha],
                harness_differences=sorted(p for p in train_code.keys() | test_code.keys()
                                           if train_code.get(p) != test_code.get(p)),
                train_waves=len(train), holdout_waves=len(test), n_support=support, fits=formulas, **extra_evidence)


def profile_bins(points):
    """Keep compact plot points rather than transferring request traces."""
    lower, upper = min(r["S"] for r in points), max(r["S"] for r in points)
    bucket = max(1, math.ceil((upper-lower+1)/30))
    bins = defaultdict(list)
    for r in points:
        bins[(r["S"]-lower)//bucket].append(r)
    return [dict(S=median(r["S"] for r in rows), count=len(rows),
                 **{f:median(r[f] for r in rows) for f in TIMING_FIELDS}) for _,rows in sorted(bins.items())]


def paired_profile(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    measured = [r for r in rows if r["status"]=="measured"]
    if not measured:
        raise ValueError("no sealed control shapes measured")
    configs = {tuple(r["samples"]) for r in measured}
    experts = {r.get("expert_backend") for r in measured}
    if len(configs) != 1 or len({r["gpu_uuid"] for r in measured}) != 1 or len(experts) != 1:
        raise ValueError("paired controls must retain one GPU, attention pair and experts path")
    routes, = configs
    a, b = routes
    summary = dict(model=measured[0]["model"], gpu_uuid=measured[0]["gpu_uuid"],
                   trace=f"{path.parent.name}/{path.name}", sha256=hashlib.sha256(raw).hexdigest(),
                   anchor=measured[0]["source"], expert_backend=next(iter(experts)),
                   failures=[dict(n=r.get("n"),S=r.get("S"),draw=r.get("draw"),
                       status=r["status"],error=r.get("error")) for r in rows if r["status"]!="measured"],
                   peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in measured),
                   by_route={}, same_shape_FA2_over_FA3={}, points=[])
    for r in measured:
        av, bv = (r["samples"][k] for k in routes)
        if ([v["repeat"] for v in av] != [v["repeat"] for v in bv] or
                len(av) != r["rounds"]*r["repeats"] or any(x["order"] == y["order"] for x,y in zip(av,bv))):
            raise ValueError("unmatched paired timing repetitions")
        points = {}
        for name in routes:
            points[name] = {f:median(s[f] for s in r["samples"][name]) for f in TIMING_FIELDS}
        trace_state = {}
        if "source_states" in r:
            states = r["source_states"]
            if [sum(s["q"]) for s in states] != r["actual_q"] or len(states) != r["n"] or sum(r["actual_q"]) != r["S"]:
                raise ValueError("paired replay source state does not reconcile its physical rows")
            trace_state = dict(open_tail_requests=sum(len(s["q"]) == 2 for s in states),
                               full_2b_requests=sum(s["q"] == [r["B"], r["B"]] for s in states),
                               q_histogram=sorted(Counter(r["actual_q"]).items()))
        summary["points"].append(dict(S=r["S"], n=r["n"], draw=r["draw"], routes=points, **trace_state,
            layout_sha256=r["layout_sha256"], top1_different=r["top1_different"],
            paired={f:median(x[f]/y[f] for x,y in zip(av,bv,strict=True)) for f in TIMING_FIELDS}))
    heldout = max(r["draw"] for r in summary["points"])
    for route in routes:
        train, test = [], []
        for r in summary["points"]:
            (test if r["draw"]==heldout else train).append(dict(S=r["S"], n=r["n"], **r["routes"][route]))
        points = train+test
        low, high = min(r["S"] for r in points), max(r["S"] for r in points)
        summary["by_route"][route] = dict(summarize_profile(train, test), physical_S=[low,high],
                                          timing_mix=timing_mix(points))
    for metric in TIMING_FIELDS:
        ratios = sorted(r["paired"][metric] for r in summary["points"])
        summary["same_shape_FA2_over_FA3"][metric] = dict(count=len(ratios), median=median(ratios),
            p10=ratios[max(0,math.ceil(.10*len(ratios))-1)], p90=ratios[math.ceil(.90*len(ratios))-1],
            fa2_faster=sum(r<1 for r in ratios))
    summary["heldout_draw"] = heldout
    summary["terminal_status"] = Counter(r["status"] for r in rows)
    return summary


def draw_profile(sources, out, title, *, wall_label="Iteration wall time (ms)"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = dict(llada21="LLaDA 2.1-mini · B32", gemma="DiffusionGemma · B256")
    families = [f for f in labels if any(arm["model"] == f for arm, _ in sources)]
    if not families:
        raise ValueError("no measured forwards to plot")
    fig, axes = plt.subplots(2, len(families), figsize=(5.4 * len(families), 6.4), squeeze=False,
                             sharex="col", layout="constrained")
    fig.suptitle(title, fontsize=14)
    expert_names = {"sglang_fused_tanh": "SGLang fused MoE", "hf_grouped": "HF canvas MoE"}
    for i, family in enumerate(families):
        columns = [(arm, points) for arm,points in sources if arm["model"]==family]
        for j, field in enumerate(("forward_cuda_ms", "iteration_wall_ms")):
            ax=axes[j,i]
            for k,(arm,points) in enumerate(columns):
                colors = ("#176b73", "#c06532", "#57659c", "#81632a")
                color = colors[k % len(colors)]
                fit=arm["fits"][field]
                label="FA2" if arm["route"].startswith("flashinfer") else "FA3"
                full = (arm.get("physical_route") or "").partition("/")[2]
                if full:
                    label += " / " + {"sglang_triton": "direct full", "sglang_triton_compact": "compact full"}.get(full, full)
                if arm.get("expert_backend") in expert_names:
                    label += " + " + expert_names[arm["expert_backend"]]
                ax.scatter([r["S"] for r in points],[r[field] for r in points],c=color,s=10,alpha=.28,
                           label=label if "support" not in fit else None)
                test = arm.get("holdout_display_points", ())
                if test:
                    ax.scatter([r["S"] for r in test], [r[field] for r in test], c=color,
                               marker="x", s=15, alpha=.7, linewidth=.8)
                if "support" in fit:
                    xs=np.linspace(*fit["support"],300)
                    ax.plot(xs,[predict_segments(fit,x) for x in xs],color=color,lw=1.5,label=label)
            ax.set_ylabel("Full CUDA forward (ms)" if not j else wall_label)
            if not j:
                ax.set_title(labels[family],loc="left")
            if j:
                ax.set_xlabel("Actual Q rows per batch")
            ax.grid(alpha=.24)
            if columns:
                ax.legend(frameon=False,loc="upper left")
    fig.savefig(out,dpi=160)
    plt.close(fig)


def draw_archive(result, args):
    if args.plot_service:
        draw_profile([(r,r["display_points"]) for r in result["service"]], args.plot_service,
                     "Runtime by actual total Q\nTraining circles · holdout crosses")
    if args.plot_paired:
        paired_series = [(dict(info, model=run["model"], route=route, expert_backend=run.get("expert_backend")),
                          [dict(S=r["S"], **r["routes"][route]) for r in run["points"]])
                         for run in result["paired"] for route,info in run["by_route"].items()]
        draw_profile(paired_series, args.plot_paired,
                     "Same-shape FA2 / FA3 · short, uneven resident KV")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", nargs="?", type=Path)
    p.add_argument("--attention-path-table", type=Path, help="fit held-out strict attention-path wall times")
    p.add_argument("--runtime-test", type=Path, help="fit using a queue trace and hold out this second trace")
    p.add_argument("--timed-service", type=Path, nargs="+", default=[])
    p.add_argument("--service-holdout", type=Path, nargs="+", default=[])
    p.add_argument("--paired-profile", type=Path, nargs="+", default=[])
    p.add_argument("--plot-service", type=Path)
    p.add_argument("--plot-paired", type=Path)
    p.add_argument("--plot-archive", type=Path, help="redraw from an archived compact profile JSON")
    p.add_argument("--service-plan-ab", nargs=2, action="append", type=Path, metavar=("DUAL_TRACE", "SINGLE_TRACE"))
    p.add_argument("--service-plan-repeat", nargs=2, action="append", type=Path, metavar=("DUAL_TRACE", "REPEAT_TRACE"))
    p.add_argument("--gemma-service-full-ab", nargs=2, action="append", type=Path, metavar=("DIRECT", "CANDIDATE"),
                   help="compare completed registered HTTP arrivals with one Gemma full-layer route change")
    p.add_argument("--gemma-sliding-dynamic", nargs=2, type=Path, metavar=("FA2_RECEIPT", "FA3_RECEIPT"),
                   help="compare legal dynamic replay waves with different sliding attention routes")
    p.add_argument("--gemma-live-wave-paired", type=Path, help="evaluate one sealed same-state Gemma replay")
    feature_ab = p.add_mutually_exclusive_group()
    feature_ab.add_argument("--service-active-ab", nargs=2, action="append", type=Path, metavar=("TRAIN_TRACE", "TEST_TRACE"),
                            help="compare actual total Q with total Q plus active requests")
    feature_ab.add_argument("--service-visible-ab", nargs=2, action="append", type=Path, metavar=("TRAIN_TRACE", "TEST_TRACE"),
                            help="compare actual total Q with total Q plus observed visible QK pairs")
    args = p.parse_args()
    if args.gemma_live_wave_paired:
        result = compare_gemma_live_waves(args.gemma_live_wave_paired)
        if args.plot_paired:
            profile = result["holdout_by_train_cohort"].get("0", {})
            draw_profile([(r, r["display_points"]) for r in profile.values()], args.plot_paired,
                         "Same-state Gemma decoder iteration\nTraining circles · independent cohort crosses",
                         wall_label="Decoder tick wall (ms)")
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.gemma_sliding_dynamic:
        if any((args.table, args.runtime_test, args.attention_path_table, args.timed_service, args.service_holdout,
                args.paired_profile, args.service_plan_ab, args.service_plan_repeat, args.gemma_service_full_ab,
                args.service_active_ab, args.service_visible_ab, args.plot_archive, args.plot_service, args.plot_paired)):
            p.error("select one input mode for the Gemma sliding replay")
        print(json.dumps(compare_gemma_dynamic_replay(args.gemma_sliding_dynamic), indent=2, allow_nan=False))
        return
    if args.gemma_service_full_ab:
        if any((args.table, args.runtime_test, args.attention_path_table, args.timed_service, args.service_holdout,
                args.paired_profile, args.service_plan_ab, args.service_plan_repeat, args.service_active_ab,
                args.service_visible_ab, args.plot_archive, args.plot_service, args.plot_paired)):
            p.error("select one input mode for the Gemma route comparison")
        result = dict(schema="mixedq-gemma-service-full-ab-v1",
                      profiles=[compare_gemma_service_routes(*paths) for paths in args.gemma_service_full_ab])
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.service_active_ab or args.service_visible_ab:
        if args.table or args.runtime_test or args.timed_service or args.paired_profile or args.service_plan_ab:
            p.error("select one fitting input mode")
        feature, name = ("P", "visible") if args.service_visible_ab else ("n", "active")
        result = dict(schema=f"mixedq-service-{name}-cost-ab-v1",
                      profiles=[compare_service_feature(*paths, feature=feature)
                                for paths in args.service_visible_ab or args.service_active_ab])
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.attention_path_table:
        if args.table or args.runtime_test or args.timed_service or args.paired_profile:
            p.error("select one fitting input mode")
        print(json.dumps(fit_attention_path(args.attention_path_table), indent=2, allow_nan=False))
        return
    if args.service_plan_ab or args.service_plan_repeat:
        result = dict(schema="mixedq-service-plan-ab-v1",
                      profiles=[compare_service_plans(*paths) for paths in args.service_plan_ab or ()],
                      controls=[compare_service_plans(*paths, comparison_mode="dual")
                                for paths in args.service_plan_repeat or ()])
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.plot_archive:
        draw_archive(json.loads(args.plot_archive.read_text()),args)
        return
    if args.timed_service or args.paired_profile:
        if args.table or args.runtime_test:
            p.error("select one fitting input mode")
        holdout_profiles = [read_service_profile(path) for path in args.service_holdout]
        holdouts = {service_profile_key(arm):(arm, pts) for arm,pts in holdout_profiles}
        if len(holdouts) != len(holdout_profiles):
            p.error("one service holdout per model, attention route and expert backend")
        services = [service_profile(path, holdouts) for path in args.timed_service]
        if holdouts.keys() - {service_profile_key(arm) for arm in services}:
            p.error("a supplied holdout does not match a training model, attention route and expert backend")
        pairings = [paired_profile(path) for path in args.paired_profile]
        result = dict(schema="mixedq-profile-v1", service=services, paired=pairings)
        draw_archive(result,args)
    elif args.table:
        result = fit_runtime(args.table, args.runtime_test) if args.runtime_test else fit_table(args.table)
    else:
        p.error("provide a measured table or profile receipts")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
