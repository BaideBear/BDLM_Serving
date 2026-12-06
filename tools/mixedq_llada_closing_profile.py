"""Evaluate light-load closing time on FIFO runs held out by queue seed."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

from bdlm_serving.runtime.mixedq_timedb import SCHEMA, TimeDB, fingerprint, percentiles


CLOCKS = {"iter": "iteration_wall_ms", "fwd": "forward_cuda_ms"}
MEASURED = 32
QUEUE_FIELDS = {"seed", "queue_sha256", "prompt_order", "row_target"}
PHASES = {
    "reserve": ("selected_grants", "selection_and_reserve"),
    "layout": ("receipt_and_validation_plan",),
    "bind": ("worker_and_bind",),
    "submit_through_logits": ("model_submit", "logit_checks_and_kv_ledger"),
    "sample_and_commit": ("sample_and_commit",),
    "finish_and_wait": ("final_bookkeeping", "stream_wait"),
}


def code_fingerprint(manifest, source_dir):
    entries = []
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = Path(name.lstrip("*"))
        if path.is_relative_to(source_dir):
            path = path.relative_to(source_dir)
        entries.append((str(path), digest))
    return fingerprint(sorted(entries))


def read_coordinate_run(path):
    lane = path.parents[2]
    if (lane/"exit").read_text().strip() != "0":
        raise ValueError(f"{lane}: run or GPU holder recovery did not complete")
    env = json.loads((path/"environment.json").read_text())
    summary = json.loads((path/"summary.json").read_text())
    raw = (path/"rounds.jsonl").read_bytes()
    waves = [json.loads(line) for line in raw.splitlines()]
    n = summary["n_target"]
    if (env.get("diagnostic") != "closing_coordinate_profile" or env["cohort"] != "extension90"
            or n not in (8, 32) or summary["status"] != "complete"
            or summary["decoder_F"] != MEASURED or [w["round"] for w in waves] != list(range(MEASURED))
            or "gpu_uuid" not in env or env["warmup_decoder_F"] != 8 or not summary["allocator_restored"]):
        raise ValueError(f"{path}: expected a complete light-load profiling window")
    for wave in waves:
        requests = wave["requests"]
        wall, fwd = wave[CLOCKS["iter"]], wave[CLOCKS["fwd"]]
        if (wave["solver"] != "profile_coordinate" or wave["fallback_reason"] is not None
                or wave["numeric_wave_fallback"] or wave["predicted_iter"] is not None
                or wave.get("profile_prospective_phase") not in ("head", "joint", "closing")
                or wave["decoder_F"] != 1 or wave["n_actual"] != n or len(requests) != n
                or len({r["rid"] for r in requests}) != n
                or any(not 0 < r["actual_rows"] == r["quoted_rows"] <= r["offer"] for r in requests)
                or wave["actual_Q"] != sum(r["actual_rows"] for r in requests)
                or wave["row_target"] != env["row_target"]
                or not isfinite(wall) or not 0 < fwd <= wall):
            raise ValueError(f"{path}: unaudited profile wave {wave['round']}")
    receipt = dict(lane=lane.name, seed=env["seed"], queue_sha256=env["queue_sha256"],
                   trace_sha256=sha256(raw).hexdigest(), target_Q=env["row_target"], n=n)
    runtime = {k: v for k, v in env.items() if k not in QUEUE_FIELDS}
    source_dir = lane.resolve().with_name(lane.name.rsplit("-h", 1)[0]+"-code")
    runtime["code_manifest_sha256"] = code_fingerprint(path.parents[1]/"code.sha256", source_dir)
    return {"receipt": receipt, "runtime": runtime, "waves": waves}


def evaluate(train, holdout):
    """Keep one well-supported, exact-Q median per training coordinate run."""
    if len(train) < 3 or len(holdout) < 2:
        raise ValueError("need at least three training and two independent held-out runs")
    runs = train+holdout

    def values(arms, key):
        return {r["receipt"][key] for r in arms}

    if (len({fingerprint(r["runtime"]) for r in runs}) != 1 or len(values(runs, "n")) != 1
            or len(values(runs, "trace_sha256")) != len(runs)
            or values(train, "seed") & values(holdout, "seed")
            or values(train, "queue_sha256") & values(holdout, "queue_sha256")):
        raise ValueError("runtime drift, duplicate trace or FIFO leakage between splits")
    n, = values(runs, "n")
    config = dict(profile="llada_light_closing_coordinate", **train[0]["runtime"])
    key = fingerprint(config)
    anchors, cells = [], []
    for run in train:
        closing = [w for w in run["waves"] if w["profile_prospective_phase"] == "closing"]
        counts = Counter(w["actual_Q"] for w in closing)
        if not counts or max(counts.values()) < 3:
            raise ValueError("training run has fewer than three closing observations at a measured Q")
        target = run["receipt"]["target_Q"]
        q = min(counts, key=lambda value: (-counts[value], abs(value-target), value))
        rows = [w for w in closing if w["actual_Q"] == q]
        times = {name: percentiles([w[field] for w in rows]) for name, field in CLOCKS.items()}
        cells.append(dict(context="live_fifo", phase="closing", n=n, S=q, status="valid",
                          composition_count=len({tuple(sorted(r["actual_rows"] for r in w["requests"]))
                                                 for w in rows}),
                          service_eligible=False, **times))
        anchors.append(dict(**run["receipt"], actual_Q=q, closing_waves=len(closing), **times))
    document = dict(schema=SCHEMA, config=config, config_hash=key, service_validated=False,
                    cells=cells, failures=[])
    candidate = TimeDB(document)
    cases, per_run = [], []
    for run in holdout:
        closing = [w for w in run["waves"] if w["profile_prospective_phase"] == "closing"]
        if not closing:
            raise ValueError("held-out run did not exercise a prospective closing wave")
        report = []
        for w in closing:
            q = w["actual_Q"]
            prediction = candidate.lookup(n, q, config_hash=key, context="live_fifo", phase="closing")
            point = dict(round=w["round"], actual_Q=q, observed_phase=w["observed_phase"],
                         status=prediction["status"], anchors=prediction["matched_cells"])
            for name, field in CLOCKS.items():
                result = prediction.get(name, {}).get("p50_ms")
                point[name] = dict(actual_ms=w[field], predicted_ms=result, absolute_error_pct=(
                    100*abs(result/w[field]-1) if result is not None else None))
            report.append(point)
        cases.extend(report)
        per_run.append(dict(**run["receipt"], **error_report(report), cases=report))
    pooled = error_report(cases)
    return dict(n=n, fit="piecewise linear in actual decoder Q", training=anchors,
                holdout=per_run, pooled=pooled, passes_holdout_gate=all(
                    coverage["covered"] == coverage["closing_waves"]
                    and coverage["errors"]["iter"]["p50_pct"] <= 5
                    and coverage["errors"]["iter"]["p95_pct"] <= 10
                    for coverage in (*per_run, pooled)), candidate=document)


def error_report(rows):
    errors = {}
    for clock in CLOCKS:
        covered = [r[clock]["absolute_error_pct"] for r in rows if r[clock]["predicted_ms"] is not None]
        if covered:
            stats = percentiles(covered)
            signed = [100*(r[clock]["predicted_ms"]/r[clock]["actual_ms"]-1) for r in rows
                      if r[clock]["predicted_ms"] is not None]
            errors[clock] = dict(p50_pct=stats["p50_ms"], p95_pct=stats["p95_ms"], count=stats["count"],
                                 signed_p50_pct=median(signed))
    return dict(closing_waves=len(rows), observed_closing=sum(r["observed_phase"] == "closing" for r in rows),
                covered=sum(r["status"] != "unsupported" for r in rows), errors=errors)


def summarize_phases(arms, report):
    """Compare held-out wall phases against their own training medians, not CUDA time."""
    def phase_values(wave):
        marks = wave["phase_wall_ms"]
        raw = [marks[mark] for fields in PHASES.values() for mark in fields]
        if (any(not isfinite(v) or v < 0 for v in raw)
                or abs(sum(raw)-wave[CLOCKS["iter"]]) > .05):
            raise ValueError("wall phase marks do not partition the decoder iteration")
        return {k: sum(marks[mark] for mark in fields) for k, fields in PHASES.items()}

    training = {}
    for arm, anchor in zip(arms[0], report["training"], strict=True):
        rows = [phase_values(w) for w in arm["waves"]
                if w["actual_Q"] == anchor["actual_Q"] and w["profile_prospective_phase"] == "closing"]
        training[anchor["actual_Q"]] = {k: median(row[k] for row in rows) for k in PHASES}
    axis = sorted(training)
    result = []
    for arm in arms[1]:
        measured, errors = {k: [] for k in PHASES}, {k: [] for k in PHASES}
        for wave in arm["waves"]:
            if wave["profile_prospective_phase"] != "closing":
                continue
            q = wave["actual_Q"]
            if q in training:
                lo = hi = q
                frac = 0.
            else:
                pair = next(((lo, hi) for lo, hi in zip(axis, axis[1:]) if lo < q < hi), None)
                if pair is None:
                    continue
                lo, hi = pair
                frac = (q-lo)/(hi-lo)
            for k, value in phase_values(wave).items():
                expected = training[lo][k] + frac*(training[hi][k]-training[lo][k])
                measured[k].append(value)
                errors[k].append(abs(expected-value))
        result.append(dict(**arm["receipt"], by_phase={
            k: dict(actual=percentiles(measured[k]), absolute_error=percentiles(errors[k]))
            for k in PHASES if measured[k]}))
    return result


def summarize_bind(runs):
    """Summarize the exact-Q closing waves on the split binding probe."""
    if len({fingerprint(run["runtime"]) for run in runs}) != 1:
        raise ValueError("binding probes used different runtimes")
    results = []
    for run in runs:
        receipt = run["receipt"]
        rows = [w for w in run["waves"] if w["profile_prospective_phase"] == "closing"
                and w["actual_Q"] == receipt["target_Q"]]
        if not rows:
            raise ValueError("no exact-Q closing waves in the binding probe")
        for pending in (True, False):
            selected = [w for w in rows if w["decoder_bind_split"]["prompt_pending"] is pending]
            if not selected:
                continue
            stages = [w["decoder_bind_split"]["stages"] for w in selected]
            if (not {"forward_batch", "fa2_plan", "ownership_operands"} <= stages[0].keys()
                    or any(s.keys() != stages[0].keys() for s in stages)
                    or any(not isfinite(v) or v < 0 for s in stages for c in s.values() for v in c.values())):
                raise ValueError("inconsistent or missing binding stage clocks")
            results.append(dict(**receipt, prompt_pending=pending, waves=len(selected),
                                binding_wall=percentiles([w["phase_wall_ms"]["worker_and_bind"] for w in selected]),
                                by_stage={
                                    stage: {clock: percentiles([s[stage][clock] for s in stages])
                                            for clock in ("wall_ms", "thread_ms")} for stage in stages[0]}))
    return results


def compare_abba(runs):
    a, b, br, ar = runs
    envelopes = {(r["receipt"]["n"], r["receipt"]["target_Q"], fingerprint(r["runtime"])) for r in runs}
    seeds = [r["receipt"]["seed"] for r in runs]
    queues = [r["receipt"]["queue_sha256"] for r in runs]
    if (len(envelopes) != 1 or not seeds[0] == seeds[3] != seeds[1] == seeds[2]
            or not queues[0] == queues[3] != queues[1] == queues[2]
            or len({r["receipt"]["trace_sha256"] for r in runs}) != 4):
        raise ValueError("expected an ABBA comparison at a single runtime and Q target")
    _, target, _ = next(iter(envelopes))

    def signature(wave):
        return fingerprint([wave[k] for k in ("actual_Q", "M2T", "committed", "prefill_Q",
                                              "profile_prospective_phase", "observed_phase", "requests")])

    def closing(run):
        return [w for w in run["waves"] if w["profile_prospective_phase"] == "closing"
                and w["actual_Q"] == target]

    def repeat(left, right):
        left_rows, right_rows = closing(left), closing(right)
        identical = [signature(w) for w in left["waves"]] == [signature(w) for w in right["waves"]]
        return dict(seed=left["receipt"]["seed"], identical_work=identical,
                    median_absolute_paired_pct={
                        key: median(100*abs(y[field]/x[field]-1) for x, y in zip(left_rows, right_rows, strict=True))
                        for key, field in CLOCKS.items()} if identical and left_rows else {})

    summary = []
    for arm in runs:
        rows = closing(arm)
        if not rows:
            raise ValueError("ABBA arm has no closing measurement at the exact requested Q")
        summary.append(dict(**arm["receipt"], exact_Q_closing_waves=len(rows),
                            clocks={key: percentiles([w[field] for w in rows]) for key, field in CLOCKS.items()}))
    return dict(arms=summary, repeats=[repeat(a, ar), repeat(b, br)])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+")
    parser.add_argument("--holdout", type=Path, nargs="+")
    parser.add_argument("--abba", type=Path, nargs=4)
    parser.add_argument("--bind", type=Path, nargs="+")
    parser.add_argument("--phase-breakdown", action="store_true",
                        help="also score disjoint wall phases against training-only anchors")
    args = parser.parse_args()
    if args.bind and not (args.abba or args.train or args.holdout or args.phase_breakdown):
        summary = summarize_bind([read_coordinate_run(path) for path in args.bind])
    elif args.abba and not (args.train or args.holdout or args.phase_breakdown or args.bind):
        summary = compare_abba([read_coordinate_run(path) for path in args.abba])
    elif args.train and args.holdout and not (args.abba or args.bind):
        arms = tuple([read_coordinate_run(path) for path in paths] for paths in (args.train, args.holdout))
        summary = evaluate(*arms)
        if args.phase_breakdown:
            summary["wall_phase_breakdown"] = summarize_phases(arms, summary)
    else:
        parser.error("use --bind alone, --abba alone, or --train and --holdout together")
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
