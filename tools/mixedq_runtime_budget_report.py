"""Summarize and model the measured Mixed-Q runtime budget sweep.

The source archive contains measured windows, not synthetic points.  This
report deliberately keeps ``row_target`` separate from ``actual_Q``:

* ``row_target`` controls the experiment;
* ``actual_Q`` is the cost coordinate;
* repeated observations at the same actual Q are aggregated by the median;
* interpolation is local and never extrapolates outside measured support.

The recommended cap is the lowest measured actual-Q group whose robust
committed-token throughput reaches ``threshold * best``.  Quality is reported
separately from the runtime rule and is never silently used to select a cap.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


SCHEMA = "mixedq-runtime-budget-v1"


def _median(values):
    values = [float(value) for value in values]
    if not values:
        return None
    return median(values)


def _wave(value, decoder_f):
    if decoder_f <= 0:
        raise ValueError("decoder_F must be positive")
    return float(value) / decoder_f


def _quality_index(path):
    if path is None:
        return {}
    raw = json.loads(path.read_text())
    if not isinstance(raw, list):
        raise ValueError("quality archive must be a list")
    result = {}
    for batch in raw:
        groups = {row["dataset"]: row for row in batch.get("groups", [])}
        capped = batch.get("runs", [])
        if len(capped) < 2:
            continue
        window = capped[1]["window"]
        target = window.get("row_target")
        if target is None:
            continue
        result[batch["n"], int(target)] = {
            "target": int(target),
            "actual_Q_total": int(window["actual_Q"]),
            "actual_Q_per_wave": _wave(window["actual_Q"], window["decoder_F"]),
            "stops": capped[1].get("stops", {}),
            "groups": groups,
            "all": next((groups[name] for name in ("all",) if name in groups), None),
        }
    return result


def _row(row):
    decoder_f = int(row["decoder_F"])
    actual_q = int(row["actual_Q"])
    return {
        "source": row.get("source"),
        "row_target": row.get("row_target"),
        "control": row.get("row_target") is None,
        "actual_Q_total": actual_q,
        "actual_Q_per_wave": _wave(actual_q, decoder_f),
        "decoder_F": decoder_f,
        "wall_ms_total": float(row["wall_ms"]),
        "wall_ms_per_wave": _wave(row["wall_ms"], decoder_f),
        "forward_cuda_ms_total": float(row["forward_cuda_ms"]),
        "forward_cuda_ms_per_wave": _wave(row["forward_cuda_ms"], decoder_f),
        "q_per_forward_s": actual_q / float(row["forward_cuda_ms"]) * 1000.0,
        "tpf": float(row["tpf"]),
        "committed": int(row["committed"]),
        "committed_per_wave": _wave(row["committed"], decoder_f),
        "committed_tps": float(row["committed_tps"]),
        "fallback": int(row.get("fallback", 0)),
        "row_target_overruns": int(row.get("row_target_overruns", 0)),
        "legal_row_floor_range": row.get("legal_row_floor_range"),
    }


def _aggregate(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["actual_Q_total"]].append(row)
    observations = []
    for actual_q, members in sorted(grouped.items()):
        numeric = (
            "actual_Q_per_wave",
            "wall_ms_total",
            "wall_ms_per_wave",
            "forward_cuda_ms_total",
            "forward_cuda_ms_per_wave",
            "q_per_forward_s",
            "tpf",
            "committed",
            "committed_per_wave",
            "committed_tps",
        )
        item = {
            "actual_Q_total": actual_q,
            "actual_Q_per_wave": _median([r["actual_Q_per_wave"] for r in members]),
            "repetitions": len(members),
            "row_targets": sorted({r["row_target"] for r in members if r["row_target"] is not None}),
            "control_windows": sum(r["control"] for r in members),
            "sources": [r["source"] for r in members],
        }
        for key in numeric[1:]:
            item[key] = _median([r[key] for r in members])
        item["row_target_overruns"] = sum(r["row_target_overruns"] for r in members)
        item["fallback"] = sum(r["fallback"] for r in members)
        observations.append(item)
    return observations


def recommend(observations, threshold):
    if not observations:
        raise ValueError("no measured observations")
    best = max(observations, key=lambda row: row["committed_tps"])
    limit = best["committed_tps"] * threshold
    eligible = [row for row in observations if row["committed_tps"] >= limit]
    if not eligible:
        raise ValueError("no observation reaches the throughput threshold")
    chosen = min(eligible, key=lambda row: row["actual_Q_total"])
    return {
        "threshold_ratio": threshold,
        "best_actual_Q_total": best["actual_Q_total"],
        "best_actual_Q_per_wave": best["actual_Q_per_wave"],
        "best_committed_tps": best["committed_tps"],
        "required_committed_tps": limit,
        "recommended_actual_Q_total": chosen["actual_Q_total"],
        "recommended_actual_Q_per_wave": chosen["actual_Q_per_wave"],
        "recommended_committed_tps": chosen["committed_tps"],
        "recommended_wall_ms_per_wave": chosen["wall_ms_per_wave"],
        "recommended_q_per_forward_s": chosen["q_per_forward_s"],
        "selection_note": (
            "Robust median over repeated actual-Q groups; row_target is not the "
            "runtime cost coordinate."
        ),
    }


def interpolate(observations, actual_q_total):
    """Return a local linear runtime estimate without extrapolation."""
    points = sorted(observations, key=lambda row: row["actual_Q_total"])
    if not points:
        return {"status": "unsupported", "reason": "empty"}
    for point in points:
        if point["actual_Q_total"] == actual_q_total:
            return {"status": "exact", "matched": [point["actual_Q_total"]], **{
                key: point[key] for key in ("wall_ms_total", "forward_cuda_ms_total")
            }}
    if actual_q_total < points[0]["actual_Q_total"] or actual_q_total > points[-1]["actual_Q_total"]:
        return {"status": "unsupported", "reason": "outside_measured_support"}
    for left, right in zip(points, points[1:]):
        if left["actual_Q_total"] < actual_q_total < right["actual_Q_total"]:
            alpha = (actual_q_total - left["actual_Q_total"]) / (
                right["actual_Q_total"] - left["actual_Q_total"]
            )
            return {
                "status": "interpolated",
                "matched": [left["actual_Q_total"], right["actual_Q_total"]],
                "wall_ms_total": left["wall_ms_total"] + alpha * (
                    right["wall_ms_total"] - left["wall_ms_total"]
                ),
                "forward_cuda_ms_total": left["forward_cuda_ms_total"] + alpha * (
                    right["forward_cuda_ms_total"] - left["forward_cuda_ms_total"]
                ),
            }
    raise RuntimeError("failed to bracket a supported point")


def build_report(source, quality=None, threshold=0.99):
    archive = json.loads(source.read_text())
    if not isinstance(archive.get("ours"), list) or not isinstance(archive.get("optimus"), list):
        raise ValueError("source archive must contain ours and optimus arrays")
    quality_rows = _quality_index(quality)
    batches = {}
    for n in sorted({int(row["n"]) for row in archive["ours"]}):
        raw = [_row(row) for row in archive["ours"] if int(row["n"]) == n]
        observations = _aggregate(raw)
        rec = recommend(observations, threshold)
        rec_target = next(
            (target for target in archive["ours"]
             if int(target["n"]) == n
             and target.get("row_target") is not None
             and int(target["actual_Q"]) == rec["recommended_actual_Q_total"]),
            None,
        )
        quality_match = None
        if rec_target is not None:
            quality_match = quality_rows.get((n, int(rec_target["row_target"])))
        optimus = [
            {
                "source": row.get("source"),
                "actual_Q_total": int(row["actual_q"]),
                "actual_Q_per_wave": _wave(row["actual_q"], row["physical_decoder_F"]),
                "wall_ms_total": float(row["wall_ms"]),
                "wall_ms_per_wave": _wave(row["wall_ms"], row["physical_decoder_F"]),
                "tpf": float(row["tpf"]),
                "committed": int(row["committed"]),
                "committed_tps": float(row["committed_tps"]),
            }
            for row in archive["optimus"] if int(row["n_target"]) == n
        ]
        batches[str(n)] = {
            "n": n,
            "observations": observations,
            "recommended": rec,
            "recommended_quality": quality_match,
            "optimus_reference": optimus,
        }
    return {
        "schema": SCHEMA,
        "source_archive": str(source),
        "protocol": archive.get("protocol"),
        "reference_label": archive.get("reference_label"),
        "selection_metric": "committed_tps",
        "runtime_coordinate": "actual_Q_total, with actual_Q_per_wave shown for readability",
        "interpolation": "local linear interpolation between measured actual-Q groups; no extrapolation",
        "batches": batches,
    }


def write_csv(report, path):
    rows = []
    for batch in report["batches"].values():
        for item in batch["observations"]:
            rows.append({"n": batch["n"], "kind": "ours", **item})
        for item in batch["optimus_reference"]:
            rows.append({"n": batch["n"], "kind": "optimus", **item})
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_report(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batches = list(report["batches"].values())
    fig, axes = plt.subplots(len(batches), 3, figsize=(15, 4.3 * len(batches)), squeeze=False,
                             layout="constrained")
    for row_index, batch in enumerate(batches):
        observations = batch["observations"]
        x = [row["actual_Q_per_wave"] for row in observations]
        cap = batch["recommended"]["recommended_actual_Q_per_wave"]
        wall = [row["wall_ms_per_wave"] for row in observations]
        forward = [row["forward_cuda_ms_per_wave"] for row in observations]
        committed = [row["committed_tps"] for row in observations]
        q_forward = [row["q_per_forward_s"] for row in observations]
        optimus = batch["optimus_reference"]
        opt_x = [row["actual_Q_per_wave"] for row in optimus]

        ax = axes[row_index][0]
        ax.plot(x, wall, "o-", label="Ours wall", color="#1769aa")
        ax.plot(x, forward, "s--", label="Ours CUDA forward", color="#d95f02")
        for item in optimus:
            ax.scatter(item["actual_Q_per_wave"], item["wall_ms_per_wave"],
                       marker="x", s=70, color="#333333", label="Optimus wall" if item is optimus[0] else None)
        ax.axvline(cap, color="#555555", alpha=.5, linestyle=":")
        ax.set_title(f"n={batch['n']}: latency")
        ax.set_xlabel("actual Q / decoder wave")
        ax.set_ylabel("ms / wave")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

        ax = axes[row_index][1]
        ax.plot(x, committed, "o-", color="#18823b", label="Ours committed token/s")
        for item in optimus:
            ax.scatter(item["actual_Q_per_wave"], item["committed_tps"],
                       marker="x", s=70, color="#333333", label="Optimus" if item is optimus[0] else None)
        ax.axvline(cap, color="#555555", alpha=.5, linestyle=":")
        ax.set_title(f"n={batch['n']}: delivered throughput")
        ax.set_xlabel("actual Q / decoder wave")
        ax.set_ylabel("committed token/s")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

        ax = axes[row_index][2]
        ax.plot(x, q_forward, "o-", color="#7b3294", label="Q / forward second")
        ax.axvline(cap, color="#555555", alpha=.5, linestyle=":")
        ax.set_title(f"n={batch['n']}: forward work rate")
        ax.set_xlabel("actual Q / decoder wave")
        ax.set_ylabel("actual Q / CUDA forward second")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)

    fig.suptitle("Mixed-Q Runtime Budget Sweep: measured support and conservative cap", fontsize=14)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--quality", type=Path)
    parser.add_argument("--out", type=Path, required=True,
                        help="output stem; writes .json, .csv and .png")
    parser.add_argument("--threshold", type=float, default=.99)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    report = build_report(args.source, args.quality, args.threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_csv(report, args.out.with_suffix(".csv"))
    plot_report(report, args.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
