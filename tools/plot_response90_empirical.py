"""Render the sealed aggregate CSVs. The figure contains no request outputs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


MODES = [("head_only", "Head only"), ("can_open", "May open"), ("resident", "Two active"),
         ("parked", "Tail parked")]
PHASES = [("unbuilt", "KV incomplete"), ("rolling", "MASK > B/4"), ("tail", "MASK <= B/4"),
          ("no_masks", "No MASK")]
COLORS = ("#365ca8", "#bc591d", "#137364", "#78529a")
MARKERS = ("o", "s", "^", "D")


def panel(fig, spec, all_rows, model, field):
    slots = [4, 8, 16, 32, 64] if model == "llada21" else [32, 64, 128, 256, 512]
    phase = field == "phase"
    if phase:
        slots = slots[:-1]
    gs = spec.subgridspec(2, 1, height_ratios=[2, 1.45], hspace=.39)
    ax = fig.add_subplot(gs[0])
    tab = fig.add_subplot(gs[1])
    tab.axis("off")
    rows, styles = [], []
    for i, (key, label) in enumerate(PHASES if phase else MODES):
        take = [r for r in all_rows if r[field] == key and
                (r["mode"] == "head_only" if phase else r["phase"] == "all")]
        if not take:
            continue
        points = {int(r["q"]): float(r["question_mean"]) for r in take}
        x = [j for j, q in enumerate(slots) if q in points]
        ax.plot(x, [points[slots[j]] for j in x], color=COLORS[i], marker=MARKERS[i], lw=1.9, ms=5)
        rows.append([label, take[0]["questions"] + " / " + format(int(take[0]["anchors"]), ",")] +
                    [format(points[q], ".2f") if q in points else "n/a" for q in slots])
        styles.append(COLORS[i])
    ax.set_title(("LLaDA 2.1" if model == "llada21" else "DiffusionGemma") +
                 ("  |  Head-only, by head state" if phase else "  |  By successor status"),
                 loc="left", fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(slots)), [str(q) for q in slots])
    ax.set_xlabel("Offered Q")
    ax.set_ylabel("Delivered tokens / F")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_ylim(bottom=-.025*max(ax.get_ylim()[1], 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.25)
    table = tab.table(cellText=rows, colLabels=["Head state" if phase else "Successor", "Items / states"] +
                      [str(q) for q in slots], loc="upper left", cellLoc="right",
                      colWidths=[.24, .23] + [.53/len(slots)]*len(slots), bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (j, k), c in table.get_celld().items():
        c.set_linewidth(0)
        c.set_facecolor("#e9edf2" if j == 0 else "#f4f6f8" if j % 2 else "white")
        if k == 0 and j:
            c.set_text_props(color=styles[j-1], weight="bold", ha="left")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="directory with llada21.csv and gemma.csv")
    p.add_argument("output", type=Path)
    p.add_argument("--cohort", choices=("full90", "original30"), default="full90")
    a = p.parse_args()
    fig = plt.figure(figsize=(13.8, 10.5))
    fig.suptitle("Single-decision delivery at matched budgets", fontsize=20, fontweight="bold",
                 x=.073, ha="left", y=.98)
    fig.text(.074, .943, ("Frozen 90" if a.cohort == "full90" else "Original 30") +
             " questions  |  Three mother paths  |  Equal weight per question within each line",
             fontsize=11)
    grid = fig.add_gridspec(2, 2, left=.073, right=.985, bottom=.065, top=.895, wspace=.22, hspace=.25)
    for k, model in enumerate(("llada21", "gemma")):
        with (a.data/(model+".csv")).open() as f:
            data = [r for r in csv.DictReader(f) if r["cohort"] == a.cohort and r["path"] == "all"]
        for j, field in enumerate(("mode", "phase")):
            panel(fig, grid[j, k], data, model, field)
    fig.text(.073, .017, "n/a = ineligible, not zero. Values rounded to two decimals. "
             "One-step delivery is not whole-request TPF or future progress.", fontsize=10)
    fig.savefig(a.output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
