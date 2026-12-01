#!/usr/bin/env python3
"""Build and plot frozen-90 native-target/reference points for both models.

Rows are read only from sealed frozen-90 receipts already present in the
publish tree.  The output deliberately separates:
* Live v1: the ten fixed-budget sealed points, connected per model.
* references: capped/nominal IBS and Flow W1/W2 where measured.
* default-native target: measured only at LLaDA Q32 and Gemma Q256.
* other measured configurations: scattered, never connected.

No row is invented.  Missing receipts remain missing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

CONTROLS_REL = Path("experiments/t2t/serving_slots/controls")
METRICS_REL = Path("fixed-request-comparison/metrics.csv")
PARTIAL_REL = Path("frontier-window/gemma-live-q128-partial-close90.json")
METHODS = ("Live profile", "IBS capped", "IBS nominal", "Native", "Flow W1", "Flow W2")
COHORTS = ("frozen90", "original30", "new60")
MODELS = ("llada21", "gemma")
DEFAULT_BUDGET = {"llada21": 32, "gemma": 256}
PHYSICAL_B = {"llada21": 32, "gemma": 256}
METRIC_NAMES = ("correct", "macro_TPF", "TE")
INDEPENDENT_SCATTER = {
    ("llada21", 64, "Compact W2"),
    ("llada21", 16, "Full candidate window"),
    ("gemma", 64, "Live prefix 1/4"),
    ("gemma", 128, "Close-prefix partial90"),
    ("gemma", 512, "EOS open guard"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_rows(controls: Path) -> list[dict[str, object]]:
    path = require_file(controls / METRICS_REL)
    rows: list[dict[str, object]] = []
    with path.open(newline="", encoding="utf-8") as f:
        for src in csv.DictReader(f):
            if src["method"] not in METHODS:
                continue
            rel = Path(src["source"])
            source_path = require_file(controls / rel)
            rows.append({
                "model": src["model"],
                "cohort": src["cohort"],
                "budget": int(src["budget"]),
                "method": src["method"],
                "cohort_n": int(src["n"]),
                "correct": int(src["correct"]),
                "macro_TPF": float(src["macro_TPF"]),
                "TE": float(src["token_efficiency"]),
                "N": int(src["N"]),
                "F": int(src["F"]),
                "Q": int(src["history_Q"]),
                "source_repo_relative": (CONTROLS_REL / rel).as_posix(),
                "source_sha256": sha256(source_path),
            })
    rows.sort(key=lambda r: (MODELS.index(r["model"]), COHORTS.index(r["cohort"]),
                             int(r["budget"]), METHODS.index(r["method"])))
    return rows


def add_partial_rows(rows: list[dict[str, object]], controls: Path) -> list[dict[str, object]]:
    path = require_file(controls / PARTIAL_REL)
    doc = json.loads(path.read_text(encoding="utf-8"))
    extra: list[dict[str, object]] = []
    required_cohorts = {"all90", "original30", "new60"}
    assert required_cohorts <= set(doc["cohorts"]), (
        f"partial90 missing cohorts: {sorted(required_cohorts - set(doc['cohorts']))}")
    for key, c in doc["cohorts"].items():
        if key not in required_cohorts:
            continue
        cohort = "frozen90" if key == "all90" else key
        tr = c["treatment"]
        extra.append({
            "model": "gemma",
            "cohort": cohort,
            # This receipt reports expected/valid pairs rather than a fixed n.
            "cohort_n": int(c["valid_pairs"]),
            "cohort_expected": int(c["expected"]),
            "cohort_valid_pairs": int(c["valid_pairs"]),
            "budget": int(doc["hard_decoder_q"]),
            "method": "Close-prefix partial90",
            "correct": int(tr["correct"]),
            "macro_TPF": float(tr["macro_TPF"]),
            "TE": float(tr["TE"]),
            "N": int(tr["N"]),
            "F": int(tr["F"]),
            "Q": int(tr["Q"]),
            "source_repo_relative": (CONTROLS_REL / PARTIAL_REL).as_posix(),
            "source_sha256": sha256(path),
            "physical_verified": bool(doc["physical_verified"]),
            "run": doc["run"],
        })
    return [*rows, *extra]


def measured_variants(controls: Path) -> list[dict]:
    records = []
    for model, q, name, rel in [
        ("llada21", 16, "Full candidate window", "frontier-window/llada-q16-half-confirm90.json"),
        ("llada21", 64, "Compact W2", "fixed-step-endpoints/llada-q64.json"),
        ("gemma", 64, "Live prefix 1/4", "frontier-window/gemma-subblock-pressure.json"),
        ("gemma", 512, "EOS open guard", "fixed-step-endpoints/gemma-q512-open-cost.json"),
    ]:
        path = controls / rel
        raw = json.loads(path.read_bytes())
        for cohort, full, compact, expected in [
            ("frozen90", "full", "all90", 90), ("original30", "original30", "original30", 30),
            ("new60", "new60", "additional60", 60),
        ]:
            if name == "Compact W2":
                m = raw["llada_q64"][compact]
            elif name == "Live prefix 1/4":
                m, = [x for x in raw["rows"] if x["cohort"] == cohort and x["q"] == q]
                assert m["prefix_fraction"] == "1/4"
            else:
                m = raw["cohorts"][full]["width_q" if model == "llada21" else "veto"]
            cost = next(m[k] for k in ("decoder_Q", "D_Q", "Q") if k in m)
            if "cases" in m or "requests" in m:
                assert m.get("cases", m.get("requests")) == expected
            te = m.get("pooled_TE", m.get("decoder_te"))
            assert abs(te - m["N"]/cost) < 1.e-10
            records.append(dict(model=model, budget=q, method=name, cohort=cohort,
                                cohort_n=expected, correct=m["correct"], N=m["N"], F=m["F"],
                                Q=cost, TE=te, macro_TPF=m.get("macro_TPF", m.get("macro_tpf")),
                                source_repo_relative=(CONTROLS_REL/rel).as_posix(),
                                source_sha256=sha256(path)))
    return records


def enrich(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    native = {(r["model"], r["cohort"]): r for r in rows if r["method"] == "Native"}
    out: list[dict[str, object]] = []
    for row in rows:
        model, cohort = row["model"], row["cohort"]
        key = (model, cohort)
        if key not in native:
            raise ValueError(f"missing default-native target for {key}")
        target = native[key]
        target_rel = target["source_repo_relative"]
        row = dict(row)
        row.update({
            "default_native_budget": DEFAULT_BUDGET[model],
            "target_method": "Native",
            "target_source_repo_relative": target_rel,
            "target_source_sha256": target["source_sha256"],
            "target_correct": int(target["correct"]),
            "target_macro_TPF": float(target["macro_TPF"]),
            "target_TE": float(target["TE"]),
            "quality_delta_correct": int(row["correct"]) - int(target["correct"]),
            "quality_ratio": float(row["correct"]) / int(target["correct"]),
            "TPF_retention_vs_default_native": float(row["macro_TPF"]) / float(target["macro_TPF"]),
            "TE_delta_pp": 100.0 * (float(row["TE"]) - float(target["TE"])),
            "is_default_native_measured": row["method"] == "Native",
        })
        if row["method"].startswith("IBS") and int(row["budget"]) == 2 * PHYSICAL_B[model]:
            row["physical_block_note"] = "2B IBS run saturates to one physical block"
        out.append(row)
    return out


def write_points(path: Path, rows: Iterable[dict[str, object]]) -> None:
    fields = (
        "model", "cohort", "cohort_n", "cohort_expected", "cohort_valid_pairs",
        "budget", "method", "correct", "quality_delta_correct", "quality_ratio",
        "macro_TPF", "TPF_retention_vs_default_native", "TE", "TE_delta_pp",
        "default_native_budget", "target_method", "target_correct",
        "target_macro_TPF", "target_TE", "is_default_native_measured",
        "N", "F", "Q", "physical_block_note", "physical_verified", "run",
        "source_repo_relative", "source_sha256",
        "target_source_repo_relative", "target_source_sha256",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _annotate(ax, x: float, y: float, text: str, color: str, dy: float) -> None:
    ax.annotate(text, (x, y), xytext=(0, 6 if dy >= 0 else -13),
                textcoords="offset points", ha="center", fontsize=6.0,
                color=color, alpha=0.92)


def plot(path: Path, rows: list[dict[str, object]]) -> None:
    frozen = [r for r in rows if r["cohort"] == "frozen90"]
    if not frozen:
        raise ValueError("no frozen90 rows")
    fig = plt.figure(figsize=(20.0, 12.2))
    gs = GridSpec(2, 3, figure=fig, hspace=0.24, wspace=0.24,
                  left=0.055, right=0.985, top=0.90, bottom=0.10)
    colors = {"llada21": "#1f77b4", "gemma": "#d62728"}
    model_titles = {"llada21": "LLaDA-2.1", "gemma": "DiffusionGemma"}
    metric_titles = {"correct": "Correct requests / 90", "macro_TPF": "Macro TPF", "TE": "Token efficiency (%)"}

    for row_i, model in enumerate(MODELS):
        mr = [r for r in frozen if r["model"] == model]
        if not mr:
            raise ValueError(f"no frozen90 rows for {model}")
        for col_i, metric in enumerate(METRIC_NAMES):
            ax = fig.add_subplot(gs[row_i, col_i])
            scale = 100.0 if metric == "TE" else 1.0
            target_value = scale * float(mr[0]["target_" + metric])
            ax.axhline(target_value, color=colors[model], linestyle="--",
                       linewidth=1.25, alpha=0.70, zorder=1)

            live = sorted((r for r in mr if r["method"] == "Live profile"),
                          key=lambda r: int(r["budget"]))
            if len(live) != 5:
                raise ValueError(f"missing Live v1 five points for {model}")
            x_live = [int(r["budget"]) for r in live]
            y_live = [scale * float(r[metric]) for r in live]
            ax.plot(x_live, y_live, "-o", color=colors[model], linewidth=1.8,
                    markerfacecolor="white", markersize=6.2, zorder=4)
            for x, y, r in zip(x_live, y_live, live):
                _annotate(ax, x, y, f"{y:.3g}", colors[model], 1)

            native = next(r for r in mr if r["method"] == "Native")
            x_native = int(native["budget"])
            y_native = scale * float(native[metric])
            ax.scatter([x_native], [y_native], marker="D", s=58, color=colors[model], zorder=5)
            _annotate(ax, x_native, y_native, f"{y_native:.3g}", colors[model], -1)

            refs = [r for r in mr if r["method"].startswith("IBS") or
                    r["method"] in ("Flow W1", "Flow W2")]
            markers = {"IBS capped": "s", "IBS nominal": "^", "Flow W1": "v", "Flow W2": "P"}
            for r in refs:
                x = int(r["budget"]); y = scale * float(r[metric])
                ax.scatter([x], [y], marker=markers[r["method"]], s=48,
                           facecolor="none", edgecolor=colors[model], linewidth=1.35, zorder=3)
                if r["method"] == "IBS nominal" and x == 2 * PHYSICAL_B[model]:
                    ax.annotate("2B=one physical block", (x, y), xytext=(0, -16),
                                textcoords="offset points", ha="center", fontsize=6.0,
                                color=colors[model])

            independent = [r for r in mr if (r["model"], int(r["budget"]), r["method"]) in INDEPENDENT_SCATTER]
            for r in independent:
                x = int(r["budget"]); y = scale * float(r[metric])
                ax.scatter([x], [y], marker="*", s=90, color="#ffbf00",
                           edgecolor="black", linewidth=0.55, zorder=6)
                _annotate(ax, x, y, f"{y:.3g}", "#7a5b00", 1)

            ax.set_title(f"{model_titles[model]} — {metric_titles[metric]}", fontsize=11)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted({int(r["budget"]) for r in mr}))
            ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
            ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
            ax.grid(True, which="major", linestyle=":", linewidth=0.6)
            ax.tick_params(labelsize=8.5)
            if col_i == 0:
                ax.set_ylabel(model_titles[model], fontsize=10, color=colors[model])
            if row_i == 1:
                ax.set_xlabel("Per-request decoder budget Q", fontsize=9.5)
            if metric == "TE":
                ax.set_ylabel("TE (%)")

    handles = [
        Line2D([0], [0], linestyle="-", marker="o", color="#333333", markerfacecolor="white", label="Live v1 five budgets"),
        Line2D([0], [0], linestyle="--", color="#666666", label="Default-native target (Q32/Q256 measured)"),
        Line2D([0], [0], marker="D", linestyle="none", color="#666666", label="Measured default-native endpoint"),
        Line2D([0], [0], marker="*", linestyle="none", color="#ffbf00", markeredgecolor="black", label="Other measured configuration"),
        Line2D([0], [0], marker="s", linestyle="none", color="#666666", markerfacecolor="none", label="IBS capped"),
        Line2D([0], [0], marker="^", linestyle="none", color="#666666", markerfacecolor="none", label="IBS nominal"),
        Line2D([0], [0], marker="v", linestyle="none", color="#666666", markerfacecolor="none", label="Flow W1"),
        Line2D([0], [0], marker="P", linestyle="none", color="#666666", markerfacecolor="none", label="Flow W2"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=8, fontsize=8.2,
               frameon=True, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle("Frozen-90 default-native targets, Live v1, and same-budget references",
                 fontsize=15, y=0.998)
    fig.text(0.5, 0.014,
             "Sealed frozen-90 receipts only.  Additional measured configurations are not connected, "
             "and are not a unified algorithm.  Missing native/Flow receipts remain missing.",
             ha="center", fontsize=8.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=185)
    plt.close(fig)


def build(root: Path, *, output_dir: Path | None = None) -> tuple[list[dict[str, object]], Path, Path, Path]:
    controls = root / CONTROLS_REL
    outdir = output_dir if output_dir is not None else controls / "native-budget-targets"
    points_path = outdir / "points.csv"
    png_path = outdir / "frozen90.png"
    rows = enrich(add_partial_rows(read_rows(controls), controls) + measured_variants(controls))
    assert {(r["model"], r["budget"], r["method"]) for r in rows
            if r["cohort"] == "frozen90" and r["method"] not in METHODS} == INDEPENDENT_SCATTER
    partial_cohorts = {r["cohort"] for r in rows
                       if r["method"] == "Close-prefix partial90"}
    assert partial_cohorts == {"frozen90", "original30", "new60"}, (
        f"partial90 cohort coverage is {sorted(partial_cohorts)}")
    assert len([r for r in rows if r["method"] == "Close-prefix partial90"]) == 3
    write_points(points_path, rows)
    plot(png_path, rows)
    return rows, points_path, png_path, outdir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    rows, points, png, _ = build(args.root.resolve())
    print(json.dumps({
        "rows": len(rows),
        "points_csv": str(points),
        "points_sha256": sha256(points),
        "png": str(png),
        "png_sha256": sha256(png),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
