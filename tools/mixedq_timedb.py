"""Compile sealed TimeDB measurements and validate whole held-out cases."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median

from bdlm_serving.runtime.mixedq_timedb import TIMES, TimeDB, build_timedb, fingerprint


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_run(run, *, interrupted=False):
    environment = json.loads((run/"environment.json").read_text())
    config_hash = fingerprint(environment["config"])
    terminal_path = run/"terminal.json"
    if interrupted:
        outer = Path(f"{run.parent}.outer.exit")
        guard = Path(f"{run.parent}.guard.log")
        if terminal_path.exists() or int(outer.read_text()) == 0 or "restored holder" not in guard.read_text():
            raise ValueError("interrupted profiling must have an unsuccessful guard receipt and a restored holder")
    elif json.loads(terminal_path.read_text()) != dict(status="complete", config_hash=config_hash):
        raise ValueError("profile has no matching complete terminal receipt")
    if config_hash != environment["config_hash"]:
        raise ValueError("profile has no matching complete terminal receipt")
    shape_list = read_rows(run/"shape_manifest.jsonl")
    shapes = {r["case_id"]: r for r in shape_list}
    if len(shapes) != len(shape_list):
        raise ValueError("duplicated case registration")
    inputs = defaultdict(set)
    for prompt in read_rows(run/"input_manifest.jsonl"):
        if (prompt["prompt_sha256"] != fingerprint(prompt["token_ids"])
                or len(prompt["token_ids"]) != environment["config"]["prompt_length"]):
            raise ValueError("fixed input manifest differs from the configured prompt")
        inputs[prompt["split"]].add(prompt["prompt_sha256"])
    if inputs["train"] & inputs["holdout"]:
        raise ValueError("profiling train and holdout share input prompts")
    raw = run/"raw_iterations.jsonl"
    raw_bytes = raw.read_bytes()
    if interrupted and not raw_bytes.endswith(b"\n"):
        records = [json.loads(line) for line in raw_bytes.splitlines()[:-1]]
    else:
        records = [json.loads(line) for line in raw_bytes.splitlines()]
    seen, by_case = set(), defaultdict(list)
    for row in records:
        shape = shapes[row["case_id"]]
        if (row["config_hash"] != config_hash
                or any(row[k] != shape[k] for k in ("split", "target_S", "target_n", "q_offers"))):
            raise ValueError("measurement does not match its registered case and runtime")
        if row["status"] == "measured" and any(
                state.split(":", 1)[0] not in inputs[row["split"]] for state in row["state_ids"]):
            raise ValueError("measurement did not use an independent fixed input from its own split")
        identity = row["case_id"], row.get("repeat_id")
        if identity in seen:
            raise ValueError("duplicated profile repetition or failure receipt")
        seen.add(identity)
        by_case[row["case_id"]].append(row)
    for case in shapes:
        rows = by_case[case]
        if not rows or (all(r["status"] == "measured" for r in rows)
                        and len(rows) != environment["warmup"]+environment["repeats"]):
            if not interrupted:
                raise ValueError(f"complete profile is missing repetitions for {case}")
            shape = shapes[case]
            records.append(dict(shape, config_hash=config_hash, phase=shape["target_phase"],
                                context=f'prompt{environment["config"]["prompt_length"]}',
                                status="interrupted", reason="no finished measurement for this registered case"))
    return environment, shape_list, records, sha256(raw_bytes).hexdigest()


def coverage(shapes, records):
    by_case = defaultdict(list)
    for r in records:
        by_case[r["case_id"]].append(r)
    for s in shapes:
        current = by_case[s["case_id"]]
        measured = [r for r in current if r["status"] == "measured" and not r["warmup"]]
        exact = [r for r in measured if r["full_offer"] and r["phase"] == s["target_phase"]]
        states = sorted({r["phase"] for r in measured})
        actuals = sorted({r["S"] for r in measured})
        yield dict(case_id=s["case_id"], stage=s["stage"], split=s["split"], target_n=s["target_n"],
                   target_S=s["target_S"], target_phase=s["target_phase"], repeats=len(measured),
                   exact_repeats=len(exact), observed_S=" ".join(map(str,actuals)),
                   observed_phase=" ".join(states),
                   statuses=" ".join(sorted({r["status"] for r in current})) or "unmeasured",
                   failures=" | ".join(sorted({r["reason"] for r in current if "reason" in r})))


def error_summary(observations, actual, prediction):
    errors = [r[prediction]-r[actual] for r in observations if r[prediction] is not None]
    ratios = [(r[prediction]-r[actual])/r[actual] for r in observations if r[prediction] is not None]
    if not ratios:
        return {"count": 0}
    relative = sorted(map(abs, ratios))
    absolute = sorted(map(abs, errors))
    tail = ceil(.95*len(errors))-1
    return dict(count=len(errors), median_relative=median(relative), p95_relative=relative[tail],
                median_signed_relative=median(ratios), median_absolute_ms=median(absolute),
                p95_absolute_ms=absolute[tail])


def predictions(db, rows):
    out = []
    for r in rows:
        guess = db.lookup(r["n"], r["S"], config_hash=db.config_hash, context=r["context"], phase=r["phase"])
        out.append(dict(r, lookup_status=guess["status"], reason=guess.get("reason"),
                        matched_cells=guess["matched_cells"], **{
                            f"pred_{clock}_ms": guess.get(clock, {}).get("p50_ms") for clock in TIMES}))
    return out


def compare_cost_models(document, rows):
    """Refit the previous cost-model forms on exactly the TimeDB training cells."""
    import numpy as np

    from tools.mixedq_cost_fit import interpolate

    common = defaultdict(list)
    for row in rows:
        if row["lookup_status"] in {"exact", "interpolated"}:
            common[row["context"], row["phase"]].append(row)
    by_band = defaultdict(list)
    for row in document["cells"]:
        by_band[row["context"], row["phase"]].append(row)
    out = {}
    for clock, actual in TIMES.items():
        joined = []
        original = f"pred_{clock}_ms"
        for band, observations in common.items():
            train = by_band[band]
            grouped = defaultdict(list)
            for row in train:
                grouped[row["S"]].append(row[clock]["p50_ms"])
            curve = sorted((total, median(times)) for total, times in grouped.items())
            x = np.array([[1, r["S"], r["n"]] for r in train])
            scale = np.maximum(abs(x).max(axis=0), 1)
            beta, _, rank, _ = np.linalg.lstsq(x/scale, [r[clock]["p50_ms"] for r in train], rcond=None)
            for r in observations:
                guess = float(np.dot(np.array([1, r["S"], r["n"]])/scale, beta)) if rank == 3 else None
                joined.append(dict(r, Q_only=interpolate(curve, r["S"]),
                                   Q_and_n=guess if guess is not None and guess > 0 else None))
        # Compare on the intersection so missing reference predictions do not change difficulty.
        paired = [r for r in joined if r["Q_only"] is not None and r["Q_and_n"] is not None]
        out[clock] = {name: error_summary(paired, actual, key) for name, key in
                      (("TimeDB", original), ("Q_only", "Q_only"), ("Q_and_n", "Q_and_n"))}
    return out


def controlled_holdout(db, records, min_repeats):
    heldout = defaultdict(list)
    for r in records:
        if r["split"] == "holdout" and r["status"] == "measured" and not r["warmup"]:
            heldout[r["case_id"]].append(r)
    cases = []
    for case_id, rows in heldout.items():
        k = {(r["context"], r["phase"], r["n_executed"], r["S"], tuple(r["state_ids"]),
              r["transition_sha256"]) for r in rows}
        if len(k) != 1:
            raise ValueError(f"holdout repeat changed state, real workload or result: {case_id}")
        if len(rows) < min_repeats:
            continue
        ((context, phase, n, S, _, _),) = k
        cases.append(dict(case_id=case_id, context=context, phase=phase, n=n, S=S,
                          **{field: median(r[field] for r in rows) for field in TIMES.values()}))
    return predictions(db, cases)


def action_holdout(db, records, min_repeats):
    """Compare time-only choices from immutable cohorts; every candidate must be covered."""
    by_case = defaultdict(list)
    for row in records:
        if row["stage"] == "V":
            if row["split"] != "holdout":
                raise ValueError("counterfactual cases must be held out of calibration")
            by_case[row["case_id"]].append(row)
    observations = {r["case_id"]: r for r in controlled_holdout(db, records, min_repeats)}
    batches = defaultdict(list)
    for case_id, rows in by_case.items():
        worked = [r for r in rows if r["status"] == "measured"]
        state = tuple(worked[0]["state_ids"]) if worked else None
        batches[rows[0]["target_n"]].append((state, observations.get(case_id)))
    results = []
    for n, choices in sorted(batches.items()):
        states = {state for state, _ in choices}
        if None in states or len(states) != 1 or any(
                row is None or row["lookup_status"] == "unsupported" for _, row in choices):
            results.append(dict(n=n, status="unsupported", candidates=len(choices)))
            continue
        rows = [row for _, row in choices]
        metrics = {}
        for clock, actual in TIMES.items():
            best = min(rows, key=lambda r: (r[actual], r["case_id"]))
            estimated = min(rows, key=lambda r: (r[f"pred_{clock}_ms"], r["case_id"]))
            metrics[clock] = dict(best=best["case_id"], predicted=estimated["case_id"],
                                  best_ms=best[actual], chosen_ms=estimated[actual],
                                  relative_time_regret=estimated[actual]/best[actual]-1.)
        results.append(dict(n=n, status="measured", candidates=len(rows), timing=metrics, observations=rows))
    return results


def service_holdout(db, trace, *, service_manifest=None, calibration_run=None):
    """Audit oracle-shape coverage on a separate sealed service run, without training on it."""
    raw = trace.read_bytes()
    receipt = json.loads(trace.with_suffix(".json").read_text())
    if receipt.get("status") != "pass" or receipt.get("trace_sha256") != sha256(raw).hexdigest():
        raise ValueError("expected a sealed HTTP trace")
    if service_manifest:
        if sha256(service_manifest.read_bytes()).hexdigest() != receipt.get("service_input_sha256"):
            raise ValueError("the HTTP trace did not run the registered service input cohort")
        service_ids = {r["prompt_sha256"] for r in read_rows(service_manifest)}
        calibration_ids = {r["prompt_sha256"] for r in read_rows(calibration_run/"input_manifest.jsonl")}
        if service_ids & calibration_ids:
            raise ValueError("service inputs overlap with the TimeDB calibration or controlled holdout")
    cfg = db.config
    device = (trace.parent/"gpu.uuid").read_text().strip().lower().removeprefix("gpu-")
    if (receipt["family"] != cfg["model"] or receipt["backend"] != cfg["decoder_attention"]
            or device != cfg["GPU"].lower().removeprefix("gpu-")):
        raise ValueError("HTTP validation requires the calibrated model, route and physical GPU")
    records = [json.loads(line) for line in raw.splitlines()]
    prefixes, rows, excluded = {}, [], Counter()
    for r in records:
        if r["kind"] == "prefill":
            prefixes.update({e["rid"]: e["q"] for e in r["requests"]})
        elif r["kind"] == "decoder":
            expected_route = f'{cfg["decoder_attention"]}/{cfg["full"]}' if cfg["full"] else cfg["decoder_attention"]
            if r.get("backend") != expected_route:
                raise ValueError("HTTP trace did not use the calibrated physical route")
            if cfg["model"] == "gemma" and (
                    r.get("expert_backend") != cfg["experts"]
                    or r.get("logit_storage") != cfg["gemma_logit_storage"]
                    or not r.get("canonical_plan_reused") or not r.get("encoder_requirements_shared")):
                raise ValueError("HTTP trace did not use the calibrated Gemma experts and host configuration")
            groups = r["groups"]
            phases = {g.get("phase", g.get("route", "")) for g in groups}
            kinds = {p["kind"] for g in groups for p in g["parts"]}
            if r["admitted"]:
                phase = "admission"
            elif any(g.get("encoder_f", 0) for g in groups):
                phase = "encoder"
            elif r["finished"] or "paid_eos" in phases:
                phase = "closing"
            elif any("verify" in p or "close" in p for p in phases):
                phase = "special"
            elif "drain" in phases:
                phase = "joint_writeback" if "tail" in kinds else "special"
            else:
                phase = "joint" if "tail" in kinds else "head"
            timing = r.get("timing")
            if not timing:
                excluded["untimed"] += 1
                continue
            prompt_lengths = {prefixes.get(g["rid"]) for g in groups}
            context = f"prompt{next(iter(prompt_lengths))}" if len(prompt_lengths) == 1 else "mixed_prompt_lengths"
            if context == f'prompt{cfg["prompt_length"]}':
                committed_prefix = []
                for group in groups:
                    if cfg["model"] == "llada21":
                        committed_prefix.append(group["prefix"])
                    else:
                        committed_prefix.append(next(
                            (p["prefix"] for p in group["parts"] if p["kind"] == "head"), None))
                if any(p is None or p > cfg["prompt_length"] for p in committed_prefix):
                    context = "later_blocks"
            rows.append(dict(turn=r["turn"], n=len(groups), S=sum(g["q"] for g in groups),
                             phase=phase, context=context,
                             T_fwd_ms=timing["forward_cuda_ms"], T_iter_ms=timing["iteration_wall_ms"]))
    lengths = list(prefixes.values())
    prompt_summary = dict(requests=len(lengths), min=min(lengths), median=median(lengths), max=max(lengths),
                          matching_calibration=sum(n == cfg["prompt_length"] for n in lengths))
    return dict(source=str(trace), source_sha256=sha256(raw).hexdigest(), excluded=dict(excluded),
                prompt_lengths=prompt_summary, phases=dict(Counter(r["phase"] for r in rows)),
                contexts=dict(Counter(r["context"] for r in rows)),
                scope="oracle actual shape; context transfer is not enabled", observations=predictions(db, rows))


def as_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", newline="") as file:
        if fields:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser("build")
    build.add_argument("run", type=Path)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--min-repeats", type=int, default=10)
    build.add_argument("--interrupted", action="store_true",
                       help="archive completed cases after a documented guard failure")
    http = sub.add_parser("validate-http")
    http.add_argument("timedb", type=Path)
    http.add_argument("trace", type=Path)
    http.add_argument("--out", type=Path, required=True)
    http.add_argument("--summary-only", action="store_true")
    http.add_argument("--service-manifest", type=Path)
    http.add_argument("--calibration-run", type=Path)
    http.add_argument("--compare-cost-models", action="store_true")
    actions = sub.add_parser("validate-actions")
    actions.add_argument("timedb", type=Path)
    actions.add_argument("run", type=Path)
    actions.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.action == "validate-actions":
        document = json.loads(args.timedb.read_text())
        db = TimeDB(document)
        env, _, records, source_hash = load_run(args.run)
        # The code digest also covers the profiler. It may differ for an
        # independent probe, while the actual execution configuration must match.
        if ({k: v for k, v in env["config"].items() if k != "project_sources" and v is not None}
                != {k: v for k, v in db.config.items() if k != "project_sources" and v is not None}):
            raise ValueError("counterfactual run used a different runtime configuration")
        result = action_holdout(db, records, document["min_repeats"])
        write_json(args.out, dict(scope="oracle-shape, time-only; no TPF or scheduler", config_hash=db.config_hash,
                                  source_config_hash=env["config_hash"], source_raw_sha256=source_hash,
                                  results=result))
        return
    if args.action == "validate-http":
        document = json.loads(args.timedb.read_text())
        db = TimeDB(document)
        if bool(args.service_manifest) != bool(args.calibration_run):
            p.error("independent service input verification requires both manifests")
        result = service_holdout(db, args.trace, service_manifest=args.service_manifest,
                                 calibration_run=args.calibration_run)
        result["lookup_counts"] = dict(Counter(r["lookup_status"] for r in result["observations"]))
        result["errors"] = {clock: error_summary(result["observations"], actual, f"pred_{clock}_ms")
                            for clock, actual in TIMES.items()}
        result["unsupported_reasons"] = dict(Counter(r["reason"] for r in result["observations"] if r["reason"]))
        if args.compare_cost_models:
            result["matched_cost_models"] = compare_cost_models(document, result["observations"])
        if args.summary_only:
            del result["observations"]
        write_json(args.out, result)
        return
    env, shapes, records, raw_sha = load_run(args.run, interrupted=args.interrupted)
    database = build_timedb(env["config"], records, min_repeats=args.min_repeats)
    database["source_raw_sha256"] = raw_sha
    database["source_status"] = "interrupted" if args.interrupted else "complete"
    held = controlled_holdout(TimeDB(database), records, args.min_repeats)
    args.out.mkdir()
    write_json(args.out/"timedb.json", database)
    as_csv(args.out/"coverage.csv", coverage(shapes, records))
    as_csv(args.out/"capacity.csv", database["failures"])
    as_csv(args.out/"heldout_predictions.csv", held)
    write_json(args.out/"controlled_holdout.json", dict(
        total_registered=sum(s["split"]=="holdout" for s in shapes),
        measured_holdout_cases=len(held), lookup_counts=dict(Counter(r["lookup_status"] for r in held)),
        errors={clock: error_summary(held, field, f"pred_{clock}_ms") for clock,field in TIMES.items()},
        independent_service_validation="pending"))


if __name__ == "__main__":
    main()
