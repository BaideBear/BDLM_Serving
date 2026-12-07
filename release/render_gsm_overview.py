"""Rebuild the two-model comparison from the reviewed GSM8K result table."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import ticker


ROOT = Path(__file__).resolve().parent
BATCH = [16, 32, 64, 128, 256]
MODELS = ["SDAR", "LLaDA2.1-mini"]
STYLES = [("Native", "#405775", "--", "s"), ("Mixed-Q", "#b44922", "-", "o")]
METRICS = [
    ("token/s", "Delivered tokens / second"),
    ("TPF", "M2T / forward"),
    ("Q/F", "Query rows / forward"),
    ("T2T count", "Total T2T"),
    ("Strict", "Official accuracy (%)"),
    ("Audit v1", "Normalized accuracy (%)"),
]


def records():
    rows = [[v.strip() for v in line.strip("|").split("|")]
            for line in (ROOT / "GSM8K_PROGRESS.md").read_text().splitlines()
            if line.startswith("|")]
    by_key = {}
    for values in rows[2:]:
        row = dict(zip(rows[0], values, strict=True))
        key = (row["Model"], row["Arm"].split()[0].rstrip(","), int(row["BS"]))
        if key in by_key:
            raise ValueError(f"duplicate result: {key}")
        by_key[key] = row
    return by_key


def render():
    rows = records()
    fig, axes = plt.subplots(2, 6, figsize=(17.4, 6.1))
    fig.subplots_adjust(left=.045, right=.985, top=.77, bottom=.17,
                        hspace=.54, wspace=.42)
    fig.text(.045, .925, "GSM8K  |  Mixed-Q and native SGLang", weight="bold", fontsize=20)
    fig.text(.045, .865, "Full 1,319-question split   /   5-shot   /   512-token cap   /   H800",
             fontsize=11, color="#40515c")
    handles = [Line2D([], [], color=c, linestyle=s, marker=m, label=a)
               for a, c, s, m in STYLES]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.98,.985),
               ncol=2, frameon=False)
    for i, model in enumerate(MODELS):
        for j, (key, title) in enumerate(METRICS):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, fontsize=10, pad=12, loc="left", weight="bold")
            for arm, color, style, marker in STYLES:
                ys = []
                for b in BATCH:
                    value = rows.get((model, arm, b), {}).get(key, "n/a")
                    y = math.nan if value in ("n/a", "OOM") else float(value)
                    ys.append(y*100/1319 if key in ("Strict", "Audit v1") else y)
                ax.plot(range(len(BATCH)), ys, color=color, ls=style, marker=marker, ms=4)
            ax.set_xticks(range(len(BATCH)), BATCH, fontsize=8)
            ax.tick_params(axis="both", length=0, labelsize=8)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, integer=True))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce2e4", lw=.7)
            ax.spines[["top","right","left"]].set_visible(False)
            ax.spines["bottom"].set_color("#d5dcdf")
            if j == 0:
                ax.set_ylabel(model, weight="bold", fontsize=10)
            if key == "T2T count":
                ax.set_ylim(-.25,1)
                ax.set_yticks([0,1])
                ax.text(.06,.70,"Native: not recorded" if i == 0 else "Not recorded",
                        transform=ax.transAxes, fontsize=8, color="#5c6872")
            elif model == "LLaDA2.1-mini" and key in ("TPF","Q/F"):
                ax.text(.05,.83,"Native: not recorded",transform=ax.transAxes,
                        fontsize=8,color="#5c6872")
            if i == 0 and j == 0:
                ax.text(.53,.12,"Mixed-Q: OOM\nat 128 and 256", transform=ax.transAxes,
                        fontsize=8, color=STYLES[1][1])
    fig.text(.045,.082,"Horizontal axis: maximum concurrent requests. Speed includes repeats; scoring uses the first answer only.",fontsize=10)
    fig.text(.045,.041,"Normalized accuracy is a format diagnostic, not the official score. Missing measurements are not plotted.",fontsize=9,color="#40515c")
    fig.savefig(ROOT / "gsm8k-overview.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
