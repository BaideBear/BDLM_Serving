"""Plot realized decoder-Q savings and progress regressions on matched held-out states."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cohort", choices=("full90","original30"), default="full90")
    a = p.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11.4,4.8), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.22, top=.72, wspace=.15)
    fig.suptitle("When does a lower Q budget save work?", x=.075, y=.98, ha="left",
                 weight="bold", fontsize=19)
    fig.text(.075,.885, ("Frozen 90" if a.cohort == "full90" else "Original 30")+
             " questions  |  Each held-out decision compared to its highest allowed grant")
    for ax, model, title in zip(axes, ("llada21","gemma"), ("LLaDA 2.1","DiffusionGemma")):
        with (a.data/f"{model}-budget-choice.csv").open() as f:
            rows = {(int(r["cap"]), r["method"]):r for r in csv.DictReader(f) if r["cohort"] == a.cohort}
        caps = sorted({q for q,_ in rows})
        for name, color in (("state","#25669b"), ("guard","#a74c28")):
            values = [rows[q,name] for q in caps]
            save = [100*(1-float(r["mean_decoder_q"])/float(rows[q,"cap"]["mean_decoder_q"]))
                    for q,r in zip(caps,values)]
            harm = [100*int(r["any_violation"])/int(r["states"]) for r in values]
            ax.plot(range(len(caps)), save, "o-", color=color, label=f"{name}: Q saved")
            ax.plot(range(len(caps)), harm, "x--", color=color, label=f"{name}: audited regressions")
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="y", alpha=.23)
        ax.set_ylim(-4, 102)
        ax.set_xticks(range(len(caps)), [str(q) for q in caps])
        ax.set_xlabel("Nominal grant ceiling (2B only where legal)")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Percent (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper left",
               frameon=False, bbox_to_anchor=(.065,.86), fontsize=9)
    fig.text(.075,.055, "Savings: change in question-mean decoder rows. Regressions: fraction of states "
             "with lower delivery rate/net progress or more rows/calls.", fontsize=9)
    fig.savefig(a.output, facecolor="white", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
