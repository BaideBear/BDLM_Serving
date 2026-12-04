"""Measure isolated decoder waves on recorded LLaDA FIFO states."""

from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import copy, deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median

from bdlm_serving.runtime.mixedq_prefix_cost import ClosingPrefixCost, interpolate
from bdlm_serving.runtime.mixedq_timedb import TimeDB, build_timedb, fingerprint, percentiles


def read_rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def probe_rounds(rounds):
    """Spread a few seeds through the forced-close and old-table-hit populations."""
    groups = ([r["round"] for r in rounds if r["fallback_reason"]],
              [r["round"] for r in rounds if not r["fallback_reason"]])
    selected = {}
    for group, size in zip(groups, (5, 3)):
        for j in range(min(size, len(group))):
            i = j*(len(group)-1)//(min(size, len(group))-1) if min(size, len(group)) > 1 else 0
            selected[group[i]] = "holdout" if j % 2 else "train"
    return selected


def vectors(requests):
    """Keep the actual offer vector and add evenly spaced per-request row choices."""
    menus = [sorted(r["alternatives"], key=lambda a: (a[1], a[0])) for r in requests]
    actual = tuple(r["offer"] for r in requests)
    shapes = {"recorded": actual}
    for i, tag in enumerate(("small", "low_mid", "middle", "high_mid", "large")):
        offers = tuple(m[(len(m)-1)*i//4][0] for m in menus)
        if offers not in shapes.values():
            shapes[tag] = offers
    return shapes


class LivePhaseReplay:
    def __init__(self, reference: Path, db, *, repeats=10, warmup=3, detail_rounds=(), defer_gen2=False):
        self.history = read_rows(reference/"rounds.jsonl")
        self.environment = json.loads((reference/"environment.json").read_text())
        self.summary = json.loads((reference/"summary.json").read_text())
        self.waves = self.summary["warmup"]+self.history
        self.db = db
        self.probes = probe_rounds(self.history)
        self.detail_rounds = frozenset(detail_rounds)
        if self.detail_rounds:
            if len(self.detail_rounds) > 4 or not self.detail_rounds <= self.probes.keys():
                raise ValueError("detail requires at most four originally profiled rounds")
            self.probes = {i: split for i, split in self.probes.items() if i in self.detail_rounds}
        self.repeats, self.warmup = repeats, warmup
        self.defer_gen2 = defer_gen2
        self.trace_sha256 = sha256((reference/"rounds.jsonl").read_bytes()).hexdigest()
        self.index = 0
        self.cases = []
        self.n = self.summary["n_target"]
        if self.summary["status"] != "complete" or len(self.history) != 32 or len(self.waves) != 40:
            raise ValueError("phase replay requires a sealed 32-round FIFO trace")

    def choose(self, ready):
        saved = self.waves[self.index]
        self.index += 1
        if len(ready) != self.n:
            raise ValueError("replay batch size differs from its registered trace")
        for live, row in zip(ready, saved["requests"], strict=True):
            state = live.state
            head = state.ctrl.block(state.head)
            actual = state.spec.request_id, state.ctrl.version, len(head.masks), head.size-len(head.resident), len(head.dirty)
            if actual != tuple(row[k] for k in ("rid", "revision", "M", "U", "D")):
                raise ValueError(f"replay state differs from the recorded input at round {saved['round']}")
        return deepcopy(saved["requests"]), {
            "preview_ms": 0.0, "solver_ms": 0.0, "predicted_iter": saved["predicted_iter"],
            "coverage": saved["coverage"], "fallback_reason": saved["fallback_reason"],
        }

    def verify(self, warmup, rounds):
        for a, b in zip(warmup+rounds, self.waves, strict=True):
            keys = ("round", "n_actual", "actual_Q", "M2T", "committed", "admitted", "observed_phase")
            changed = [k for k in keys if fingerprint(a[k]) != fingerprint(b[k])]
            if changed:
                raise RuntimeError(f"replay changed {changed} at round {b['round']}")
            for c, d in zip(a["requests"], b["requests"], strict=True):
                keys = ("actual_rows", "m2t", "committed", "paid_phase", "retired", "tail_q", "visible_k")
                changed = [k for k in keys if fingerprint(c[k]) != fingerprint(d[k])]
                if changed:
                    raise RuntimeError(f"replay changed request {changed} at round {b['round']}")

    def measure(self, driver, ready, chosen, round_id, timer):
        if round_id not in self.probes:
            return
        import torch

        from tools.mixedq_scheduler32 import B, CLOSING, TAIL, compare_gc, observe_gc, phase, settles_head
        from tools.mixedq_timedb_profile import classify

        menus = [{row[0]: row[1] for row in req["alternatives"]} for req in chosen]
        row_limit = self.db.config["runtime_row_limit"]
        shapes = {tag: offers for tag, offers in vectors(chosen).items()
                  if sum(rows[q] for rows, q in zip(menus, offers, strict=True)) <= row_limit}
        if "recorded" not in shapes:
            raise ValueError("the recorded decoder wave is outside the physical row cap")
        offers_by_request = tuple({q[i] for q in shapes.values()} for i in range(self.n))
        plans = [{q: live.state.select(q) for q in offers}
                 for live, offers in zip(ready, offers_by_request, strict=True)]
        write_slots = []
        for live, options in zip(ready, plans, strict=True):
            driver.reserve(live, max(c.end for c in options.values()))
            write_slots.extend(live.slots[pos] for pos in {p for c in options.values() for p in c.rows})
        slots = torch.tensor(sorted(write_slots), dtype=torch.long, device=driver.runner.device)
        buffers = [kv for layer in range(driver.layers)
                   for kv in driver.runner.token_to_kv_pool.get_kv_buffer(layer)]
        snapshots = [kv.index_select(0, slots) for kv in buffers]

        def restore():
            for kv, snapshot in zip(buffers, snapshots, strict=True):
                kv.index_copy_(0, slots, snapshot)
            timer.stream.synchronize()

        for tag, offers in shapes.items():
            calls = [options[q] for options, q in zip(plans, offers, strict=True)]
            flags = 0
            tail_requests = settling_requests = 0
            for live, call in zip(ready, calls, strict=True):
                state = live.state
                if any(p >= state.head+B for p in call.rows):
                    flags |= TAIL
                    tail_requests += 1
                if settles_head(state, state.ctrl.block(state.head), call):
                    flags |= CLOSING
                    settling_requests += 1
            self.cases.append(dict(case_id=f"r{round_id:02d}-{tag}", round=round_id,
                                   split=self.probes[round_id], n=self.n, prospective_phase=phase(flags),
                                   actual_q=[len(call.rows) for call in calls], offers=offers,
                                   sampling_rows=sum(len(call.sampled) for call in calls),
                                   sampling_requests=sum(bool(call.sampled) for call in calls),
                                   settling_requests=settling_requests, tail_requests=tail_requests,
                                   observed_phase=None, transition_sha256=None, observations=[]))

        order = list(zip(shapes, self.cases[-len(shapes):], strict=True))
        generator = Random(20261203+round_id)
        driver.decoder_timing = timer

        def probe(attempt, tag, record, gc_events):
            restore()
            peers = [copy(live) for live in ready]
            for peer in peers:
                peer.state = deepcopy(peer.state)
                peer.srt_req = copy(peer.srt_req)
                peer.kv_ids = peer.kv_ids.copy()
            gc_start = len(gc_events)
            timer.begin()
            quotes = [p.state.select(q) for p, q in zip(peers, shapes[tag], strict=True)]
            selected = [(p, call, call.end) for p, call in zip(peers, quotes, strict=True)]
            if self.detail_rounds:
                timer.mark("selection")
            jobs = [(p, call.rows, end, end-len(call.rows)) for p, call, end in selected]
            logits, plan = driver.forward(jobs, selected=selected)
            lengths = [len(call.rows) for _, call, _ in selected]
            if lengths != record["actual_q"] or logits.shape[0] != sum(lengths):
                raise RuntimeError("probe executed a different set of physical Q rows")
            events = []
            samples = driver.sampled_scores(logits, quotes, plan)
            for (p, call, _), left, right, scores in zip(selected, plan.request_qo_indptr[:-1],
                                                         plan.request_qo_indptr[1:], samples, strict=True):
                state = p.state
                state.finish(call, logits[left:right], sampled_scores=scores)
                if {pos for pos in state.ctrl.initialized if p.kv_ids[pos] != state.ids[pos]} != state.dirty:
                    raise RuntimeError("probe left inconsistent resident token versions")
                events.append(state.last_event)
            if self.detail_rounds:
                timer.mark("sample_and_commit")
            clock = timer.finish()
            del logits
            observed = classify({c.phase for _, c, _ in selected}, 0,
                                any(p.state.done or p.state.last_event["retired"] for p in peers),
                                any(r.tail_q for r in plan.requests))
            visible_qk = sum(len(g.query_positions)*g.read.kv_len for g in plan.groups)
            decision = fingerprint(events)
            if attempt and (record["observed_phase"], record["transition_sha256"], record["visible_qk"]) != (
                    observed, decision, visible_qk):
                raise RuntimeError("probe did not repeat the same decoder transition")
            record.update(observed_phase=observed, transition_sha256=decision, visible_qk=visible_qk)
            obs = dict(warmup=attempt < self.warmup, iteration_wall_ms=clock["iteration_wall_ms"],
                       forward_cuda_ms=clock["forward_cuda_ms"],
                       gc_gen2_wall_ms=sum(duration for _, generation, duration in gc_events[gc_start:]
                                           if generation == 2))
            if self.defer_gen2 and obs["gc_gen2_wall_ms"]:
                raise RuntimeError("generation-2 GC ran inside a deferred replay measurement")
            if self.detail_rounds:
                obs["phase_wall_ms"] = clock["phase_wall_ms"]
            record["observations"].append(obs)

        try:
            with observe_gc(True) as gc_events:
                for attempt in range(self.warmup+self.repeats):
                    generator.shuffle(order)
                    # Align with the measured runtime, and collect between sweeps of the candidates.
                    with compare_gc(True) if self.defer_gen2 else nullcontext():
                        for tag, record in order:
                            probe(attempt, tag, record, gc_events)
        finally:
            restore()
        for _, record in order:
            measured = [r for r in record["observations"] if not r["warmup"]]
            record.update(S=sum(record["actual_q"]),
                          iter_p50_ms=median(r["iteration_wall_ms"] for r in measured),
                          fwd_p50_ms=median(r["forward_cuda_ms"] for r in measured))
        print(f"phase replay n={self.n} wave={round_id} shapes={len(shapes)}", flush=True)


def compare(probes, legacy, *, sampling="per_request", replay_gc="automatic", prior=None):
    """Fit only reported training waves and score intact, non-overlapping holdout waves."""
    config = dict(legacy.config, calibration="live_fifo_phase_replay", phase_key="predecision",
                  frozen_sampling=sampling, replay_gc=replay_gc,
                  timing_excludes=["prefill", "admission", "request_release", "DP", "restore"])
    key = fingerprint(config)
    rows = []
    for probe in probes:
        n, total = probe["n"], probe["S"]
        case_id = f'n{n}-{probe["case_id"]}'
        for repeat, obs in enumerate(probe["observations"]):
            rows.append(dict(config_hash=key, case_id=case_id, repeat_id=repeat, split=probe["split"],
                             context="live_fifo", phase=probe["prospective_phase"], status="measured",
                             warmup=obs["warmup"], n_executed=n, S=total, S_phys=total,
                             q_offers=probe["offers"], actual_q=probe["actual_q"], S_nom=sum(probe["offers"]),
                             state_ids=[f'n{n}-r{probe["round"]}-{i}' for i in range(n)],
                             physical_f=1, semantic_check="pass", service_eligible=False, encoder_calls=0,
                             admission_count=0, transition_sha256=probe["transition_sha256"],
                             T_iter_ms=obs["iteration_wall_ms"], T_fwd_ms=obs["forward_cuda_ms"]))
    table = build_timedb(config, rows, phases={"head", "joint", "closing"})
    candidate = TimeDB(table)
    comparisons = [("legacy", legacy, "prompt32"), ("candidate", candidate, "live_fifo")]
    if prior is not None:
        comparisons.append(("prior_closing", prior, "live_fifo"))
    holdout = defaultdict(list)
    for probe in probes:
        if probe["split"] != "holdout":
            continue
        n, total, phase = (probe[k] for k in ("n", "S", "prospective_phase"))
        for label, db, context in comparisons:
            guess = db.lookup(n, total, config_hash=db.config_hash, context=context, phase=phase)
            holdout[n, phase, label].append(dict(case_id=probe["case_id"], status=guess["status"],
                reason=guess.get("reason"), iter_actual_ms=probe["iter_p50_ms"],
                fwd_actual_ms=probe["fwd_p50_ms"], iter_pred_ms=guess.get("iter", {}).get("p50_ms"),
                fwd_pred_ms=guess.get("fwd", {}).get("p50_ms")))

    report = []
    for (n, phase, label), records in sorted(holdout.items()):
        errs = {}
        for clock in ("iter", "fwd"):
            errors = [100*abs(row[f"{clock}_pred_ms"]/row[f"{clock}_actual_ms"]-1) for row in records
                      if row[f"{clock}_pred_ms"] is not None]
            if errors:
                stats = percentiles(errors)
                errs[clock] = {"p50_pct": stats["p50_ms"], "p95_pct": stats["p95_ms"], "count": stats["count"]}
        report.append(dict(n=n, phase=phase, table=label, holdout_cases=len(records),
                           coverage=dict(Counter(r["status"] for r in records)), errors=errs, cases=records))
    return table, report


def reachable_phases(requests):
    """Return per-phase bitsets of physically reachable row totals."""
    phase_rank = {"head": 0, "joint": 1, "closing": 2}
    reachable = {0: 1}
    for req in requests:
        next_phases = defaultdict(int)
        for _, rows, _, phase in req["alternatives"]:
            for prior, bits in reachable.items():
                next_phases[max(prior, phase_rank[phase])] |= bits << rows
        reachable = next_phases
    return {phase: reachable[rank] for phase, rank in phase_rank.items() if rank in reachable}


def historic_coverage(root, candidate, counts):
    stats = []
    for n in counts:
        rounds = read_rows(root/f"n{n}"/"rounds.jsonl")
        failed = [r for r in rounds if r["fallback_reason"]]
        recovery = 0
        phases = Counter()
        for row in failed:
            reachable = reachable_phases(row["requests"])
            phases[",".join(sorted(reachable))] += 1
            mask = reachable.get("closing", 0)
            while mask:
                lowest = mask & -mask
                q = lowest.bit_length()-1
                if candidate.lookup(n, q, config_hash=candidate.config_hash, context="live_fifo",
                                    phase="closing")["status"] != "unsupported":
                    recovery += 1
                    break
                mask ^= lowest
        stats.append(dict(n=n, historical_fallbacks=len(failed), feasible_phases=dict(phases),
                          fallback_rounds_with_calibrated_closing_shape=recovery,
                          observed_phases=dict(Counter(r["observed_phase"] for r in rounds))))
    return stats


def fit_prefix_cost(probes, reference, database_path):
    """Fit the residual using only training waves and test the bounded adjustment."""
    n = 64
    database_bytes = database_path.read_bytes()
    db = TimeDB(json.loads(database_bytes))
    prefix_at_round = {r["round"]: sum(x["block_start"] for x in r["requests"]) for r in reference}
    closing = [dict(r, prefix_rows=prefix_at_round[r["round"]]) for r in probes
               if r["n"] == n and r["prospective_phase"] == "closing"]
    train = [r for r in closing if r["split"] == "train"]

    def grid(cases):
        by_total = defaultdict(list)
        for r in cases:
            by_total[r["S"]].append(r)
        axis = sorted(by_total)
        return axis, {s: median(r["iter_p50_ms"] for r in group) for s, group in by_total.items()}, {
            s: median(r["prefix_rows"] for r in group) for s, group in by_total.items()}

    # Removing a whole wave keeps both the regression and its anchor curve
    # independent of the correlated budget variants for that initial state.
    training_residuals = []
    for state in sorted({r["round"] for r in train}):
        axis, walls, prefixes = grid([r for r in train if r["round"] != state])
        for r in train:
            if r["round"] != state:
                continue
            baseline = interpolate(walls, axis, r["S"])
            if baseline is not None:
                x = r["prefix_rows"]-interpolate(prefixes, axis, r["S"])
                training_residuals.append((x, r["iter_p50_ms"]-baseline))
    xx = sum(x*x for x, _ in training_residuals)
    if not xx:
        raise ValueError("no independent training variation for the prefix correction")
    coefficient = sum(x*y for x, y in training_residuals)/xx
    axis, _, prefixes = grid(train)
    dataset_prefixes = [r["prefix_rows"] for r in train]
    digest = sha256(database_bytes).hexdigest()
    model = dict(feature="sum_committed_prefix_rows", n=n, timedb_sha256=digest,
                 trained_prefix_bounds=[min(dataset_prefixes), max(dataset_prefixes)],
                 coefficient_ms_per_row=coefficient, training_residuals=len(training_residuals),
                 anchors=[dict(S=s, prefix_rows=prefixes[s]) for s in axis])
    fit = ClosingPrefixCost(model, timedb_sha256=digest)
    scores = []
    for r in closing:
        if r["split"] != "holdout":
            continue
        cell = db.lookup(n, r["S"], config_hash=db.config_hash, context="live_fifo", phase="closing")
        entry = dict(case_id=r["case_id"], S=r["S"], prefix_rows=r["prefix_rows"],
                     iter_actual_ms=r["iter_p50_ms"], status=cell["status"])
        if cell["status"] != "unsupported":
            baseline = cell["iter"]["p50_ms"]
            adjustment, clipped = fit.correction(n, r["S"], r["prefix_rows"])
            entry.update(base_ms=baseline, corrected_ms=baseline+adjustment, prefix_clipped=clipped)
        scores.append(entry)
    return model, scores


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="guarded replay output indexed by concurrency")
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--prior-closing", type=Path, help="score an older closing TimeDB on the same holdout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="original read-only FIFO traces")
    parser.add_argument("--counts", type=int, nargs="+", default=(32, 64),
                        help="concurrency levels present in both the replay and the reference")
    parser.add_argument("--fit-prefix-cost", action="store_true", help="calibrate the optional n64 closing correction")
    args = parser.parse_args()
    probes = []
    sources = {}
    profiles = set()
    legacy = TimeDB(json.loads(args.legacy.read_text()))
    prior = TimeDB(json.loads(args.prior_closing.read_text())) if args.prior_closing else None
    if prior is not None and (prior.config.get("calibration") != "live_fifo_phase_replay"
                              or any(prior.config.get(k) != v for k, v in legacy.config.items())):
        raise ValueError("prior closing table belongs to a different runtime")
    if len(set(args.counts)) != len(args.counts) or any(n < 1 for n in args.counts):
        parser.error("replay concurrency levels must be unique and positive")
    if args.fit_prefix_cost and 64 not in args.counts:
        parser.error("prefix calibration requires the n64 replay")
    for n in args.counts:
        folder = args.root/f"n{n}"
        receipt = json.loads((folder/"summary.json").read_text())
        records = read_rows(folder/"phase-probes.jsonl")
        if (receipt["status"] != "complete" or not receipt["replay_equal"]
                or receipt["n_target"] != n or receipt["probes"] != len(records) or receipt.get("detail_rounds")):
            raise ValueError("unsealed or unreconciled LLaDA replay")
        profiles.add((receipt.get("frozen_sampling", "per_request"), receipt.get("replay_gc", "automatic"),
                      receipt["measured_gpu"]))
        probes.extend(records)
        sources[str(n)] = receipt["source_trace_sha256"]
        reference = args.reference/f"n{n}"/"rounds.jsonl"
        if sha256(reference.read_bytes()).hexdigest() != sources[str(n)]:
            raise ValueError("coverage audit must use the same original FIFO trace as the probes")
    if len(profiles) != 1:
        raise ValueError("the closing TimeDB requires a single sampling, GC and GPU configuration")
    (sampling, replay_gc, gpu), = profiles
    if gpu != legacy.config["GPU"]:
        raise ValueError("closing profiles must be measured on the legacy TimeDB GPU")
    table, results = compare(probes, legacy, sampling=sampling, replay_gc=replay_gc, prior=prior)
    args.out.mkdir()
    report = dict(sources=sources, results=results, frozen_sampling=sampling, replay_gc=replay_gc, gpu=gpu,
                  historical=historic_coverage(args.reference, TimeDB(table), args.counts))
    for path, result in (("timedb.json", table), ("holdout.json", report)):
        (args.out/path).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    if args.fit_prefix_cost:
        model, scores = fit_prefix_cost(probes, read_rows(args.reference/"n64"/"rounds.jsonl"),
                                        args.out/"timedb.json")
        for path, result in (("prefix-cost.json", model), ("prefix-holdout.json", scores)):
            (args.out/path).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
