"""In-memory measured costs for a specific Mixed-Q runtime configuration."""
from bisect import bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil, isfinite
from statistics import median


TIMES = {"fwd": "T_fwd_ms", "iter": "T_iter_ms"}
BLOCKERS = {"oom", "precheck_capacity", "discontinuity"}
CALIBRATED_PHASES = {"head", "joint", "joint_writeback"}
SCHEMA = "mixedq-timedb-v1"


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def percentiles(values):
    values = sorted(values)
    return {"p50_ms": median(values), "p95_ms": values[ceil(.95*len(values))-1], "count": len(values)}


def build_timedb(config, rows, *, min_repeats=10, phases=CALIBRATED_PHASES):
    """Use whole cases as units and keep within-case jitter separate from case medians."""
    if type(min_repeats) is not int or min_repeats < 1:
        raise ValueError("min_repeats must be positive")
    phases = frozenset(phases)
    if not phases or not phases <= CALIBRATED_PHASES | {"closing"}:
        raise ValueError("invalid TimeDB calibration phases")
    config_hash = fingerprint(config)
    cases, failures, seen = defaultdict(list), [], set()
    excluded = Counter()
    for row in rows:
        if row["config_hash"] != config_hash:
            raise ValueError("cannot combine different runtime configurations")
        if row["split"] != "train":
            continue
        if row["status"] != "measured":
            keys = ("case_id", "target_n", "target_S", "phase", "context", "status", "reason",
                    "observed_phase", "observed_S")
            failures.append({k: row[k] for k in keys if k in row})
            continue
        if row["warmup"]:
            continue
        if row["phase"] not in phases or row["encoder_calls"] or row["admission_count"]:
            excluded[row["phase"]] += 1
            continue
        n, total = row["n_executed"], row["S"]
        offered, actual = row["q_offers"], row["actual_q"]
        identity = row["case_id"], row["repeat_id"]
        if (identity in seen or n != len(offered) or n != len(actual) or n < 1
                or any(not 0 < r <= q for r, q in zip(actual, offered))
                or total != sum(actual) or sum(offered) != row["S_nom"] or total != row["S_phys"]
                or len(row["state_ids"]) != n or len(set(row["state_ids"])) != n
                or row["physical_f"] != 1 or row["semantic_check"] != "pass"):
            raise ValueError("unreconciled Mixed-Q measurement")
        fwd, wall = row[TIMES["fwd"]], row[TIMES["iter"]]
        if not (isfinite(wall) and 0 < fwd <= wall):
            raise ValueError("invalid forward/iteration time")
        seen.add(identity)
        key = row["context"], row["phase"], n, total
        cases[row["case_id"]].append((key, row))
    buckets = defaultdict(list)
    failed_cases = {r["case_id"] for r in failures}
    for case, observations in cases.items():
        if case in failed_cases:
            continue
        records = [r for _, r in observations]
        signatures = {(key, tuple(r["state_ids"]), tuple(r["q_offers"]), tuple(r["actual_q"]),
                       r["transition_sha256"]) for key, r in observations}
        if len(signatures) != 1:
            raise ValueError(f"repetitions changed initial state, real workload or result: {case}")
        if len(records) < min_repeats:
            continue
        key = observations[0][0]
        buckets[key].append((case, records, all(
            r["service_eligible"] and not r["admission_count"] and not r["encoder_calls"] for r in records)))

    cells = []
    for (context, phase, n, total), members in sorted(buckets.items()):
        data = {}
        for clock, field in TIMES.items():
            within = [percentiles([r[field] for r in records]) for _, records, _ in members]
            middles = [m["p50_ms"] for m in within]
            # Each case contributes once to all clock quantiles regardless of repeat count.
            p95 = sorted(m["p95_ms"] for m in within)[ceil(.95*len(within))-1]
            data[clock] = dict(p50_ms=median(middles), p95_ms=p95, count=sum(m["count"] for m in within),
                               case_p50_range_ms=[min(middles), max(middles)],
                               minimax_relative_error=(max(middles)-min(middles))/(max(middles)+min(middles)))
        cells.append(dict(context=context, phase=phase, n=n, S=total, status="valid", **data,
                          composition_count=len({tuple(sorted(records[0]["actual_q"]))
                                                 for _, records, _ in members}),
                          case_ids=[case for case, _, _ in members],
                          service_eligible=all(ok for _, _, ok in members)))
    return dict(schema=SCHEMA, config=config, config_hash=config_hash, min_repeats=min_repeats,
                service_validated=False, cells=cells, failures=failures, excluded_phase_repeats=dict(excluded))


class TimeDB:
    def __init__(self, document):
        if document.get("schema") != SCHEMA or fingerprint(document["config"]) != document["config_hash"]:
            raise ValueError("invalid TimeDB schema or runtime configuration fingerprint")
        self.config = document["config"]
        self.config_hash = document["config_hash"]
        self.service_validated = document["service_validated"]
        self._cells = defaultdict(lambda: defaultdict(dict))
        self._blocked = defaultdict(set)
        for row in document["cells"]:
            band = self._cells[row["context"], row["phase"]][row["n"]]
            if row["S"] in band:
                raise ValueError("duplicate TimeDB cell")
            band[row["S"]] = row
        for failure in document["failures"]:
            if failure["status"] in BLOCKERS:
                self._blocked[failure["context"], failure["phase"]].add(
                    (failure["target_n"], failure["target_S"]))
                if "observed_phase" in failure:
                    self._blocked[failure["context"], failure["observed_phase"]].add(
                        (failure["target_n"], failure["observed_S"]))
        self._axes = {band: (sorted(rows), {n: sorted(points) for n, points in rows.items()})
                      for band, rows in self._cells.items()}

    def lookup(self, n, S, *, config_hash, context, phase, online=False):
        """Query actual (n,S), interpolating inside measured brackets.

        Outside the measured range the nearest two-point segment is extended
        linearly instead of refusing the query: the scheduler must always have a
        price for a legal wave. Extrapolated prices are floored at 5% of the
        cheapest anchor so a downward extension cannot go non-positive. Known
        failure cells and uncovered phases still refuse.
        """
        def unsupported(reason):
            return dict(status="unsupported", reason=reason, matched_cells=[])

        if config_hash != self.config_hash:
            return unsupported("configuration_mismatch")
        if online and not self.service_validated:
            return unsupported("independent_service_validation_pending")
        if type(n) is not int or type(S) is not int or min(n, S) < 1:
            return unsupported("invalid_shape")
        band = context, phase
        blockers = self._blocked.get(band, ())
        if (n, S) in blockers:
            return unsupported("known_failure")
        if band not in self._axes:
            return unsupported("context_or_phase_uncovered")
        rows = self._cells[band]
        ns, q_axes = self._axes[band]

        def segment(axis, x, *, clamp=False):
            """Interpolate inside; scale from the edge knot (or clamp) outside.

            A two-point slope is unstable on the sparse closing table, where the
            last two knots can be noisy and adjacent. Scaling the nearest edge
            knot through the origin keeps the estimate positive and monotone;
            clamping on the batch axis avoids negative n weights.
            """
            i = bisect_left(axis, x)
            if i < len(axis) and axis[i] == x:
                return [(x, 1.)], "exact"
            if i == 0:
                if clamp:
                    return [(axis[0], 1.)], "clamped"
                return [(axis[0], x/axis[0])], "extrapolated"
            if i == len(axis):
                if clamp:
                    return [(axis[-1], 1.)], "clamped"
                return [(axis[-1], x/axis[-1])], "extrapolated"
            lo, hi = axis[i-1], axis[i]
            return [(lo, (hi-x)/(hi-lo)), (hi, (x-lo)/(hi-lo))], "interpolated"

        anchors = []
        kinds = set()
        n_pairs, n_kind = segment(ns, n, clamp=True)
        kinds.add(n_kind)
        for neighbor, n_weight in n_pairs:
            support, q_kind = segment(q_axes[neighbor], S)
            kinds.add(q_kind)
            if any(min(n, neighbor) <= knot <= max(n, neighbor) and support[0][0] <= q <= support[-1][0]
                   for knot, q in blockers):
                return unsupported("missing_bracket_or_known_failure")
            anchors.extend((rows[neighbor][q], n_weight*q_weight) for q, q_weight in support)
        if not anchors:
            return unsupported("outside_measured_n")
        if online and not all(row["service_eligible"] for row, _ in anchors):
            return unsupported("service_capacity_unverified")
        if not (kinds & {"extrapolated", "clamped"}) and sum(w for _, w in anchors) < .999999:
            raise RuntimeError("incomplete interpolation weights")
        status = ("exact" if kinds == {"exact"} else
                  "extrapolated" if kinds & {"extrapolated", "clamped"} else
                  "interpolated" if "interpolated" in kinds else "exact")
        floors = {clock: .05 * min(r[clock]["p50_ms"] for r, _ in anchors) for clock in TIMES}
        return dict(status=status,
                    matched_cells=[(r["n"], r["S"]) for r, _ in anchors],
                    **{clock: dict(p50_ms=max(sum(r[clock]["p50_ms"]*w for r, w in anchors), floors[clock]),
                                    p95_anchor_envelope_ms=max(r[clock]["p95_ms"] for r, _ in anchors),
                                    min_repeats=min(r[clock]["count"] for r, _ in anchors),
                                    measured_compositions=min(r["composition_count"] for r, _ in anchors))
                       for clock in TIMES})

    def support(self, n, *, context, phase):
        """Measured total-Q points for one (context, phase, n), ascending."""
        return tuple(self._axes.get((context, phase), ((), {}))[1].get(n, ()))
