"""Offline audit of uniform Mixed-Q sweep receipts (Python standard library only)."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import fmean, median, stdev


A1_N = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
TARGET_RATIOS = ("0.25", "0.5", "0.75", "0.85", "0.90", "0.95", "1.00",
                 "1.05", "1.10", "1.15", "1.25", "1.5", "2.0", "3.0")
STRATUM_FIELDS = (
    "model", "layer_type", "kv_tier", "backend", "device", "precision",
    "graph_mode", "cache_regime", "workload_id", "timing_scope", "timing_source",
)
STATUSES = {"ok", "oom", "resource_limit", "invalid", "backend_unsupported", "error", "not_run"}
LIMIT_STATUSES = {"oom", "resource_limit", "invalid", "backend_unsupported"}
METRICS = {"rows", "visible_pairs", "useful_flops"}
BLOCK_SIZES = {"llada21": 32, "diffusiongemma26b": 256}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _positive_int(value):
    return type(value) is int and value > 0


def _positive_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _shape(point):
    return point.get("n"), point.get("nominal_q")


def _index(records, key, label, valid_key):
    result = {}
    for record in records:
        item = key(record)
        _require(valid_key(item), f"{label}: invalid key {item!r}")
        _require(item not in result, f"{label}: duplicate key {item!r}")
        result[item] = record
    return result


def _uniform_point(point, block_size, work_metric):
    """Return measured work, or a reason why this receipt is not a uniform anchor."""
    n, q = _shape(point)
    label = f"n={n}, nominal_q={q}"
    status = point.get("status")
    _require(status in STATUSES, f"{label}: invalid status {status!r}")
    if status != "ok":
        _require(_text(point.get("reason")), f"{label}: non-ok receipt needs reason")
        return None, status

    actual = point.get("actual_q")
    _require(isinstance(actual, list) and len(actual) == n and all(
        type(x) is int and x >= 0 for x in actual
    ), f"{label}: invalid actual_q")
    if any(x != q for x in actual):
        return None, "not_full_tier"
    evidence_fields = ("legality_evidence", "correctness_evidence")
    if q == 2 * block_size:
        evidence_fields += ("dual_block_evidence",)
    for field in evidence_fields:
        if not _text(point.get(field)):
            return None, f"missing_{field}"

    samples = point.get("samples_ms")
    _require(isinstance(samples, list) and len(samples) >= 3 and all(
        _positive_number(x) for x in samples
    ), f"{label}: need at least 3 positive finite samples_ms")
    s = sum(actual)
    if "s_phys" in point:
        _require(_positive_int(point["s_phys"]) and point["s_phys"] >= s,
                 f"{label}: s_phys must be an integer >= S")
    for field in ("visible_pairs", "unique_kv_bytes", "useful_flops"):
        if field in point:
            _require(_positive_int(point[field]), f"{label}: invalid {field}")
    work = s if work_metric == "rows" else point.get(work_metric)
    _require(_positive_int(work), f"{label}: missing {work_metric}")
    ms = median(samples)
    mean_ms = fmean(samples)
    stdev_ms = stdev(samples)
    rate = work / ms * 1000
    _require(_positive_number(rate), f"{label}: non-finite or zero work rate")
    return {
        "n": n, "s": s, "median_ms": ms, "sample_count": len(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
        "mean_ms": mean_ms, "stdev_ms": stdev_ms, "cv": stdev_ms / mean_ms,
        "rate_per_s": rate,
    }, "measured"


def _bound(limit, receipts, q):
    if limit is None:
        return None
    n = limit.get("first_excluded_n")
    _require(_positive_int(n), f"Q={q}: invalid first_excluded_n")
    _require(limit.get("status") in LIMIT_STATUSES and _text(limit.get("evidence")),
             f"Q={q}: upper-bound claim needs resource or legality evidence")
    observation = receipts.get((n, q))
    _require(observation is not None and observation["status"] == limit["status"],
             f"Q={q}: upper-bound claim needs a matching excluded-point receipt at n={n}")
    _require(not any(key_q == q and key_n >= n and record["status"] == "ok"
                     for (key_n, key_q), record in receipts.items()),
             f"Q={q}: success contradicts the claimed upper bound at n={n}")
    return n


def _plateau(grid, peak):
    # A failed/unmeasured point is never silently skipped within the supporting run.
    prefix = list(grid)
    while prefix and prefix[-1]["coverage"] == "excluded_by_bound":
        prefix.pop()
    suffix = []
    for entry in reversed(prefix):
        point = entry["measurement"]
        if point is None or point["rate_per_s"] < 0.90 * peak["rate_per_s"]:
            break
        suffix.append(point)
    suffix.reverse()
    if len(suffix) < 3 or 2 * suffix[-1]["s"] < 3 * suffix[0]["s"]:
        return None
    tail = [point["rate_per_s"] for point in suffix[-3:]]
    if max(tail) > 1.05 * min(tail):
        return None
    return suffix


def _bottleneck(profiles, suffix):
    # The label uses a reviewed counter interpretation at both onset and next point.
    supporting = [profiles.get(point["n"]) for point in suffix[:2]]
    if not all(supporting):
        return "unresolved", []
    labels = {p["classification"] for p in supporting}
    if len(labels) != 1:
        return "unresolved", supporting
    return labels.pop(), supporting


def _menu(stratum):
    _require(all(_text(stratum.get(key)) for key in STRATUM_FIELDS),
             "incomplete stratum identity")
    scope = stratum["timing_scope"]
    _require(scope in {"attn", "path", "fwd", "iter"}, "invalid timing_scope")
    _require(stratum["timing_source"] == ("wall" if scope == "iter" else "cuda_event"),
             f"wrong timing source for {scope}")
    block_size = BLOCK_SIZES.get(stratum["model"])
    _require(block_size is not None, "model must be llada21 or diffusiongemma26b")
    return tuple(block_size * multiplier // 8 for multiplier in (1, 2, 4, 8, 16))


def analyse_sweep(manifest, records):
    """Analyse one comparable stratum and timing/work definition.

    ``records`` is one decoded JSON object per attempted/planned (n, nominal_q).
    See docs/mixedq/capacity-protocol.md for the exact manifest and receipts.
    """
    stratum = manifest["stratum"]
    menu = _menu(stratum)
    block_size = menu[-2]
    work_metric = manifest["work_metric"]
    _require(work_metric in METRICS, "invalid work_metric")
    _require(_text(manifest.get("run_id")), "missing run_id")
    plans = _index(manifest.get("tiers", []), lambda plan: plan.get("nominal_q"),
                   "tier plan", lambda q: _positive_int(q) and q in menu)

    def valid_shape(shape):
        n, q = shape
        return _positive_int(n) and _positive_int(q) and q in menu

    receipts = _index(records, _shape, "uniform receipts", valid_shape)
    points = {}
    for key, record in receipts.items():
        _require(record.get("run_id") == manifest["run_id"], f"{key}: mismatched run_id")
        _require(record.get("stratum", stratum) == stratum, f"{key}: mismatched stratum")
        points[key] = _uniform_point(record, block_size, work_metric)
    curves = []
    for q in menu:
        plan = plans.get(q, {})
        extra = plan.get("extra_n", [])
        _require(isinstance(extra, list) and all(_positive_int(n) for n in extra),
                 f"Q={q}: invalid extra_n")
        planned = set(A1_N).union(extra)
        limit = plan.get("bound")
        bound_n = _bound(limit, receipts, q)
        if bound_n is not None:
            planned.add(bound_n)
        observed_n = {n for n, tier in points if tier == q}
        unplanned = sorted(observed_n - planned)
        profiles = _index(plan.get("profiles", []), lambda p: p.get("n"),
                          f"Q={q} profiles", _positive_int)
        for n, profile in profiles.items():
            _require((n, q) in points and points[n, q][0] is not None and
                     profile.get("classification") in {
                         "compute_bound_confirmed", "memory_bound", "other_bound"
                     } and _text(profile.get("evidence")),
                     f"Q={q}, n={n}: profile needs a measured anchor and reviewed evidence")

        grid = []
        for n in sorted(planned | observed_n):
            point, status = points.get((n, q), (None, "missing"))
            if point is not None:
                coverage = "measured"
            elif bound_n is not None and n >= bound_n:
                coverage = "excluded_by_bound"
            elif status in LIMIT_STATUSES:
                coverage = "blocked_at_point"
            else:
                coverage = "open"
            grid.append({
                "n": n, "status": status, "coverage": coverage, "planned": n in planned,
                "reason": receipts.get((n, q), {}).get("reason"), "measurement": point,
            })

        measured = [entry["measurement"] for entry in grid if entry["measurement"] is not None]
        peak = max(measured, key=lambda p: p["rate_per_s"], default=None)
        max_s = measured[-1]["s"] if measured else None
        upper_s = (bound_n - 1) * q if bound_n is not None else None
        outstanding = [entry["n"] for entry in grid if entry["coverage"] == "open"]
        reasons = []
        if outstanding:
            reasons.append("missing_or_unqualified_planned_points")
        if unplanned:
            reasons.append("unregistered_observations")
        if not measured:
            reasons.append("no_eligible_timing")
        suffix = _plateau(grid, peak) if peak is not None else None
        if measured and suffix is None:
            reasons.append("stable_high_load_tail_not_demonstrated")
        if reasons:
            suffix = None
        bottleneck, profiles_used = _bottleneck(profiles, suffix) if suffix else ("unresolved", [])
        curves.append({
            "nominal_q": q,
            "s_peak": peak["s"] if peak else None,
            "peak_rate_per_s": peak["rate_per_s"] if peak else None,
            "s_90": suffix[0]["s"] if suffix else None,
            "s_sat_uniform": suffix[0]["s"] if suffix else None,
            "plateau_rate_per_s": median(p["rate_per_s"] for p in suffix[-3:]) if suffix else None,
            "plateau_support_n": [p["n"] for p in suffix] if suffix else [],
            "saturation": "plateau_observed" if suffix else "not_reached",
            "bottleneck": bottleneck,
            "profiles_used": profiles_used,
            "reasons": reasons,
            "s_max_feasible_observed": max_s,
            "s_max_feasible_upper": upper_s,
            "s_max_feasible": upper_s if upper_s is not None and max_s == upper_s else None,
            "bound": limit,
            "outstanding_n": outstanding,
            "unplanned_n": unplanned,
            "coverage_counts": {
                label: sum(entry["coverage"] == label for entry in grid if entry["planned"])
                for label in ("measured", "excluded_by_bound", "blocked_at_point", "open")
            },
            "grid": grid,
        })
    return {"run_id": manifest["run_id"], "stratum": stratum,
            "work_metric": work_metric, "curves": curves}


def audit_target_grid(report, ref_s):
    """Map A3 targets to observed legal anchors only, retaining every rounding gap."""
    _require(_positive_int(ref_s), "ref_s must be a positive integer")
    # Keep distinct total S, not duplicate downstream workloads. On S ties use the
    # smaller n as the representative, and expose alternate shapes for matching.
    by_s = {}
    for curve in report["curves"]:
        for entry in curve["grid"]:
            if entry["measurement"] is not None:
                s = entry["measurement"]["s"]
                by_s.setdefault(s, []).append((entry["n"], curve["nominal_q"]))
    _require(ref_s in by_s, "ref_s must itself be an eligible measured S in this stratum")
    low, high = min(by_s), max(by_s)
    uppers = [curve["s_max_feasible_upper"] for curve in report["curves"]]
    proven_upper = max(uppers) if all(upper is not None for upper in uppers) else None
    targets, anchors = [], {}
    for ratio in TARGET_RATIOS:
        target = Fraction(ratio) * ref_s
        entry = {"target_ratio": ratio, "target_s": float(target), "anchor_s": None}
        if proven_upper is not None and target > proven_upper:
            entry["status"] = "beyond_proven_upper"
        elif target > high:
            entry["status"] = "above_observed_range"
        elif target < low:
            entry["status"] = "below_observed_range"
        else:
            nearest = min(by_s, key=lambda s: (abs(s - target), s))
            if nearest not in anchors:
                shapes = [{"n": n, "nominal_q": q} for n, q in sorted(by_s[nearest])]
                anchors[nearest] = {"s": nearest, "representative": shapes[0], "shapes": shapes}
            entry.update(status="exact" if nearest == target else "rounded",
                         anchor_s=nearest, actual_ratio=nearest / ref_s,
                         rounding_gap_s=float(nearest - target))
        targets.append(entry)
    return {"ref_s": ref_s, "observed_range": [low, high], "proven_upper": proven_upper,
            "targets": targets, "anchors": [anchors[s] for s in sorted(anchors)]}


def analyse_mixed_pair(uniform, mixed, *, work_match_evidence=None, cross_backend=False):
    """Audit paired full-tier timings; emit a strict ratio only for verified matches."""
    left, right = uniform["stratum"], mixed["stratum"]
    menu = _menu(left)
    _menu(right)
    _require(left == right or (cross_backend and
             {k: v for k, v in left.items() if k != "backend"} ==
             {k: v for k, v in right.items() if k != "backend"}),
             "different pair strata")
    pair_id = uniform.get("pair_id")
    _require(_text(pair_id) and pair_id == mixed.get("pair_id"), "pair_id mismatch")
    arms = []
    for point in (uniform, mixed):
        q = point.get("actual_q")
        _require(isinstance(q, list) and bool(q) and _positive_int(point.get("n")) and
                 len(q) == point["n"] and all(_positive_int(x) and x in menu for x in q) and
                 q == point.get("nominal_q"),
                 "pair needs full-tier actual and nominal Q vectors")
        _require(point.get("status") == "ok" and _text(point.get("legality_evidence")) and
                 _text(point.get("correctness_evidence")) and
                 (menu[-1] not in q or _text(point.get("dual_block_evidence"))),
                 "pair needs validated, legal receipts (including any 2B)")
        _require(_positive_int(point.get("s_phys")) and point["s_phys"] >= sum(q) and
                 all(_positive_int(point.get(k)) for k in ("visible_pairs", "unique_kv_bytes")),
                 "pair needs measured physical rows, visible pairs and unique KV bytes")
        ids, samples = point.get("round_ids"), point.get("samples_ms")
        _require(isinstance(ids, list) and _text(point.get("timing_evidence")) and
                 isinstance(samples, list) and len(ids) == len(samples) >= 3 and
                 all(type(r) is int and r >= 0 for r in ids) and len(set(ids)) == len(ids) and
                 all(_positive_number(ms) for ms in samples),
                 "pair needs at least 3 uniquely identified timed rounds and timing evidence")
        arms.append(dict(zip(ids, samples)))
    _require(len(set(uniform["actual_q"])) == 1 and len(set(mixed["actual_q"])) > 1,
             "expected a uniform arm and a heterogeneous arm")
    _require(arms[0].keys() == arms[1].keys(), "timed rounds do not match")
    mismatches = [key for key in ("s_phys", "visible_pairs", "unique_kv_bytes")
                  if uniform[key] != mixed[key]]
    u_s, m_s = sum(uniform["actual_q"]), sum(mixed["actual_q"])
    if u_s != m_s:
        match = "legal_unmatched"
    elif uniform["n"] != mixed["n"]:
        match = "cross_n_match"
    elif mismatches or not _text(work_match_evidence):
        match = "semantic_partial_match"
    else:
        match = "strict_match"
    ratio = median(arms[1][r] / arms[0][r] for r in arms[0]) if u_s == m_s else None
    _require(ratio is None or _positive_number(ratio), "non-finite or zero paired ratio")
    return {
        "pair_id": pair_id, "match": match, "work_mismatches": mismatches,
        "work_match_evidence": work_match_evidence,
        "uniform_s": u_s, "mixed_s": m_s,
        "round_count": len(arms[0]), "median_paired_ratio": ratio,
        "strict_ratio": ratio if match == "strict_match" else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--ref-s", type=int, help="Audit A3 targets around this measured total Q")
    args = parser.parse_args(argv)
    try:
        with args.manifest.open(encoding="utf-8") as source:
            manifest = json.load(source)
        with args.receipts.open(encoding="utf-8") as source:
            report = analyse_sweep(manifest, (json.loads(line) for line in source if line.strip()))
        if args.ref_s is not None:
            report["target_grid"] = audit_target_grid(report, args.ref_s)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
