"""Which test sets make the right-hand side of the threshold curve flat?

Enumerates every subset of the eight test sets, measures the peak-to-peak
spread of the four strictest thresholds (0.80 to 0.95) and reports the losses
at 0.85, 0.80, 0.75 and 0.70. The subset search is post hoc: a subset chosen
for flatness is not an unbiased estimate of quality. CIs reuse the paired
bootstrap of plateau_stats (items resampled within each test set, one draw per
item shared by all budgets and thresholds).
"""
import csv
import itertools
from pathlib import Path
import sys

import json

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "quality"))
import plateau_stats as stats  # noqa: E402

DEST = HERE.parents[1] / "outputs/threshold-plateau-20261216"
THRESHOLDS = ["0.95", "0.90", "0.85", "0.80", "0.75", "0.70"]
# Column names of the macro table; the search table uses the same names.
LABEL = {"gsm8k": "GSM8K", "math500": "MATH500", "minerva-algebra": "Minerva-Algebra", "asdiv": "ASDIV",
         "humaneval": "HumanEval", "mbpp": "MBPP", "mbppplus": "MBPP+", "ifeval": "IFEval"}
# Candidates: the all-set average for reference, then groups that have a meaning of their own.
CANDIDATES = [
    ("All 8 test sets", ("gsm8k", "math500", "minerva-algebra", "asdiv", "humaneval", "mbpp", "mbppplus", "ifeval")),
    ("Math reasoning (4)", ("gsm8k", "math500", "minerva-algebra", "asdiv")),
    ("Math reasoning + IFEval (5)", ("gsm8k", "math500", "minerva-algebra", "asdiv", "ifeval")),
    ("Minerva + ASDIV + IFEval", ("minerva-algebra", "asdiv", "ifeval")),
    ("Minerva + MBPP+ + IFEval", ("minerva-algebra", "mbppplus", "ifeval")),
]


def point_values():
    rows = list(csv.DictReader((DEST / "llada21-threshold-plateau-quality-macro.csv").open(newline="")))
    return {task: [float(next(r for r in rows if r["mask_threshold"] == t)[LABEL[task]]) for t in THRESHOLDS]
            for task in LABEL}


def search(values):
    tasks = list(LABEL)
    table = []
    for size in range(2, len(tasks) + 1):
        for members in itertools.combinations(tasks, size):
            series = [sum(values[task][i] for task in members) / size for i in range(len(THRESHOLDS))]
            table.append(dict(sets="+".join(LABEL[task] for task in members), count=size,
                              spread_080_095_pp=round(max(series[:4]) - min(series[:4]), 4),
                              loss_090_pp=round(series[0] - series[1], 4), loss_085_pp=round(series[0] - series[2], 4),
                              loss_080_pp=round(series[0] - series[3], 4), loss_075_pp=round(series[0] - series[4], 4),
                              loss_070_pp=round(series[0] - series[5], 4),
                              **{f"q{t[2:]}": round(value, 4) for t, value in zip(THRESHOLDS, series)}))
    return sorted(table, key=lambda row: row["spread_080_095_pp"])


def intervals(members):
    """Paired bootstrap of each candidate's loss against 0.95."""
    blocks, sizes = stats.load(True)
    rng = np.random.default_rng(20261216)
    draws = {task: rng.integers(0, sizes[task], size=(stats.REPLICATES, sizes[task])) for task in LABEL}
    # plateau_stats stores thresholds ascending (0.70 first); this file draws the strictest first.
    order = [stats.THRESHOLDS.index(t) for t in THRESHOLDS]
    per_task = {task: np.stack([blocks[task][index].mean(axis=0) for index in draws[task]]).reshape(
        (stats.REPLICATES, len(THRESHOLDS), 5)).mean(axis=2)[:, order] * 100 for task in LABEL}
    result = {}
    for name, group in members:
        samples = np.mean([per_task[task] for task in group], axis=0)
        rows = []
        for i, threshold in enumerate(THRESHOLDS):
            distribution = samples[:, 0] - samples[:, i]
            low, high = np.percentile(distribution, [2.5, 97.5])
            rows.append(dict(threshold=threshold, loss_pp=round(float(distribution.mean()), 4),
                             ci95_low=round(float(low), 4), ci95_high=round(float(high), 4)))
        result[name] = rows
    return result


def figure(values, bounds):
    # Matplotlib lives in the default interpreter; the bootstrap runs in the scoring one.
    from render import INK, SLATE, TEAL, save
    import matplotlib.pyplot as plt

    x = [float(t) for t in THRESHOLDS]
    fig, axes = plt.subplots(1, len(CANDIDATES), figsize=(13.2, 3.9), sharey=True)
    fig.subplots_adjust(left=.055, right=.988, bottom=.2, top=.74, wspace=.1)
    for axis, (name, members) in zip(axes, CANDIDATES):
        series = [sum(values[task][i] for task in members) / len(members) for i in range(len(THRESHOLDS))]
        low = [r["loss_pp"] - r["ci95_low"] for r in bounds[name]]
        high = [r["ci95_high"] - r["loss_pp"] for r in bounds[name]]
        axis.axvspan(.775, .975, color="#dff1ec", lw=0, zorder=0)
        axis.errorbar(x, series, yerr=[low, high], fmt="none", ecolor="#43718f", elinewidth=1, capsize=2.6,
                      capthick=1, zorder=2)
        axis.plot(x, series, color=TEAL, lw=2, marker="o", ms=5, zorder=3)
        detectable = [r["threshold"] for r in bounds[name] if r["ci95_low"] > 0]
        axis.scatter([float(t) for t in detectable], [series[THRESHOLDS.index(t)] for t in detectable], s=34,
                     facecolor="white", edgecolor=TEAL, linewidth=1.7, zorder=4)
        axis.axvline(.85, color=TEAL, lw=.8, ls=(0, (3, 2)), zorder=1)
        spread = max(series[:4]) - min(series[:4])
        axis.set_title(f"{name}\nspread 0.80–0.95: {spread:.2f} pp", loc="left", fontsize=9.2, weight="bold",
                       color=INK, pad=7)
        axis.set_xticks(x, [f"{t:.2f}" for t in x], fontsize=8)
        axis.set_xlim(.675, .975)
        axis.grid(axis="y", alpha=.85)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", labelsize=8)
    axes[0].set_ylim(76.3, 92.6)
    for axis in axes:
        axis.set_yticks([78, 80, 82, 84, 86, 88, 90, 92])
    axes[0].set_ylabel("Quality (%)")
    fig.suptitle("Same vertical range in every panel: which test sets give a flat right-hand side",
                 x=.055, y=.975, ha="left", fontsize=11, weight="bold", color=INK)
    fig.text(.055, .075, "Equal-weight average over the named test sets, each averaged over the five Mixed-Q budgets. "
                         "Bars are 95% intervals of the paired loss", fontsize=8.2, color=SLATE)
    fig.text(.055, .035, "from 0.95; hollow markers are thresholds whose loss excludes 0. The dashed line marks the "
                         "default 0.85.", fontsize=8.2, color=SLATE)
    save(fig, "llada21-threshold-plateau-subsets")


def main():
    values = point_values()
    table = search(values)
    with (DEST / "llada21-threshold-plateau-subset-search.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    cache = HERE / "quality/subset-candidates.json"
    if "--figure-only" not in sys.argv:
        cache.write_text(json.dumps(intervals(CANDIDATES), indent=1) + "\n")
    bounds = json.loads(cache.read_text())
    with (DEST / "llada21-threshold-plateau-subset-candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group", "test_sets", "threshold", "loss_pp", "ci95_low", "ci95_high"])
        writer.writeheader()
        for name, members in CANDIDATES:
            for row in bounds[name]:
                writer.writerow(dict(group=name, test_sets="+".join(LABEL[task] for task in members), **row))
    for name, _ in ([] if "--figure-only" in sys.argv else CANDIDATES):
        cells = [f"{r['threshold']}: {r['loss_pp']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]"
                 for r in bounds[name][2:4]]
        print(f"{name:28s} loss at " + " | ".join(cells))
    figure(values, bounds)
    print(len(table), "subsets ranked;", (DEST / "figures/llada21-threshold-plateau-subsets.png"))


if __name__ == "__main__":
    main()
