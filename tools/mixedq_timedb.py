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


def validate_continuation(base, base_env, run, env):
    """Allow sampler-only source changes while requiring the same physical runtime and inputs."""
    for key in ("seed", "warmup", "repeats", "profile_row_limit", "high_load_abort_ms", "suite"):
        if env[key] != base_env[key]:
            raise ValueError(f"continuation differs from the sealed run in {key}")
    def runtime(environment):
        return {key: value for key, value in environment["config"].items() if key != "project_sources"}
    if (runtime(env) != runtime(base_env)
            or (base/"input_manifest.jsonl").read_bytes() != (run/"input_manifest.jsonl").read_bytes()):
        raise ValueError("continuation requires the same runtime, GPU, and exact input manifest")
    sampler_files = {"tools/mixedq_timedb_profile.py", "tools/mixedq_timedb_spread.py"}
    def sources(profile, environment):
        data = (profile.parent/"code.sha256").read_bytes()
        if sha256(data).hexdigest() != environment["config"]["project_sources"]:
            raise ValueError("continuation has an invalid guarded source manifest")
        entries = dict(line.split(maxsplit=1)[::-1] for line in data.decode().splitlines())
        return {name: digest for name, digest in entries.items() if name not in sampler_files}
    if sources(base, base_env) != sources(run, env):
        raise ValueError("runtime source receipts differ outside the sampling scripts")


def load_continuation_base(profile):
    """Re-use completed and attempted cases from a guarded original run."""
    interrupted = not (profile/"terminal.json").exists()
    env, shapes, records, digest = load_run(profile, interrupted=interrupted)
    if env.get("prior_profile"):
        raise ValueError("a continuation must reference the original spread run")
    attempted = {row["case_id"] for row in records if row["status"] != "interrupted"}
    return (env, [row for row in shapes if row["case_id"] in attempted],
            [row for row in records if row["case_id"] in attempted], digest, interrupted)


def load_campaign(run, *, interrupted=False):
    env, shapes, records, raw_sha = load_run(run, interrupted=interrupted)
    sources = [dict(run=run.parent.name, config_hash=env["config_hash"], raw_sha256=raw_sha)]
    if not env.get("prior_profile"):
        return env, shapes, records, sources
    prior = Path(env["prior_profile"])
    old_env, old_shapes, old_records, old_sha, old_interrupted = load_continuation_base(prior)
    validate_continuation(prior, old_env, run, env)
    combined = old_shapes+shapes
    keys = {(r["target_n"], r["quoted_S"], r["target_phase"]) for r in combined}
    if (len(keys) != len(combined) or any(n > env["per_batch_case_limit"]
            for n in Counter(r["target_n"] for r in combined).values())):
        raise ValueError("campaign repeats a coordinate or exceeds the per-batch ceiling")
    shapes = [dict(r, case_id=f'prior-{r["case_id"]}') for r in old_shapes]+shapes
    records = [dict(r, case_id=f'prior-{r["case_id"]}', config_hash=env["config_hash"])
               for r in old_records]+records
    sources.insert(0, dict(run=prior.parent.name, config_hash=old_env["config_hash"], raw_sha256=old_sha,
                           status="interrupted" if old_interrupted else "complete"))
    return env, shapes, records, sources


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
    env, shapes, records, sources = load_campaign(args.run, interrupted=args.interrupted)
    database = build_timedb(env["config"], records, min_repeats=args.min_repeats)
    database["source_raw_sha256"] = sources[-1]["raw_sha256"]
    if len(sources) > 1:
        database["source_runs"] = sources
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
        errors={clock: error_summary(held, field, f"pred_{clock}_ms") for clock,field in TIMES.items()}))


if __name__ == "__main__":
    main()
