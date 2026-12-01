"""Render absolute and marginal one-step errors from the archived holdout CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render(directory, output, cohort):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.8), layout="constrained")
    for j, (model, title) in enumerate((("llada21", "LLaDA 2.1"), ("gemma", "DiffusionGemma"))):
        with (directory/(model+"-holdout.csv")).open() as f:
            records = [r for r in csv.DictReader(f) if r["cohort"] == cohort]
        for i in range(2):
            a = axes[i, j]
            data = {(int(r["low_q"]), int(r["q"]), r["method"]): float(r["mae"])
                    for r in records if bool(int(r["low_q"])) == bool(i)}
            keys = sorted({(lo, hi) for lo, hi, _ in data})
            names = ("zero", "budget", "mode_phase")
            for y, (lo, hi) in enumerate(keys):
                vals = [data[lo, hi, name] for name in names]
                for x, v in enumerate(vals):
                    if v == min(vals):
                        a.add_patch(plt.Rectangle((x-.47, y-.43), .94, .86, fc="#dfefe7", ec="none"))
                    a.text(x, y, f"{v:.3f}", ha="center", va="center", fontsize=12)
            a.set(xlim=(-.5, 2.5), ylim=(len(keys)-.5, -.5), xticks=range(3), yticks=range(len(keys)))
            a.set_xticklabels(("Always zero", "Budget only", "Request state"))
            a.set_yticklabels([f"{lo} to {hi}" if i else f"Q{hi}" for lo, hi in keys])
            a.xaxis.tick_top()
            a.tick_params(length=0, pad=5)
            for spine in a.spines.values():
                spine.set_visible(False)
            a.set_title(title+" | "+("Adjacent-budget gain" if i else "Single budget"), pad=12, loc="left")
    fig.suptitle(f"Held-out questions: mean absolute error ({cohort})\n"
                 "Delivered tokens / generation forward; green = lowest error in row", fontsize=14)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cohort", choices=("full90", "original30"), default="full90")
    a = p.parse_args()
    render(a.directory, a.output, a.cohort)
