"""Plot paired adjacent-budget errors from sealed aggregate CSVs only."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def render(data, output, *, closing=False):
    fields = (("debt_mae", "Block state + D"), ("action_mae", "Next action + fallback")) if closing else (
        ("parent_mae", "Block state"), ("debt_mae", "Block state + D"))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), constrained_layout=True)
    for ax, model, title in zip(axes, ("llada21", "gemma"), ("LLaDA 2.1", "DiffusionGemma")):
        table = "closing" if closing else "debt"
        with (data/f"{model}-{table}-scores.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["path"] == "all" and r["cohort"] == "full90"
                    and int(r["low_q"]) > 0]
        if len(rows) != 4:
            raise ValueError("expected four adjacent legal comparisons")
        for (field, label), color, offset in zip(fields, ("#597385", "#C95C27"), (-.20, .20)):
            values = [float(r[field]) for r in rows]
            ax.bar_label(ax.bar([k+offset for k in range(4)], values, .36,
                                label=label, color=color), fmt="%.2f", padding=3, fontsize=8)
        ax.set_xticks(range(4), [f"{r['low_q']}→{r['q']}\n{int(r['states']):,} states" for r in rows])
        ax.set(title=title, xlabel="Budget increase and number of paired states", ylim=(0, ax.get_ylim()[1]*1.13))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Held-question MAE (delivered tokens / forward)")
    fig.suptitle("Predicting the immediate gain from a larger budget: does the next action help?"
                 if closing else "Does outstanding head KV debt help predict the gain from one more budget tier?")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--closing", action="store_true", help="compare the debt and action-conditioned curves")
    args = p.parse_args()
    render(args.data, args.output, closing=args.closing)
