"""Plot fixed-budget scores alongside the matched historical capped IBS reference."""
import argparse
import json
from pathlib import Path


def plot(s, title, target, *, eos_open=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    arms = [("stock", "Cold-first", "#556473", "-"), ("window", "Frontier window", "#087f69", "-"),
            ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    if eos_open:
        arms = [("stock", "Compact W2 Q512", "#556473", "--"), ("veto", "EOS open guard Q512", "#087f69", "-"),
                ("native", "Native Q256 (different budget)", "#aa512e", "--")]
    for ax, (k, heading) in zip(axs, [("correct", "Correct answers (%)"), ("macro_TPF", "Tokens per forward"),
                                       ("pooled_TE", "Token efficiency (%)")]):
        for j, (arm, label, color, line) in enumerate(arms):
            for i, cohort in enumerate(("full", "original30", "new60", "external84")):
                r = s["cohorts"][cohort][arm]
                v = r[k] * (100/r["requests"] if k == "correct" else 100 if k == "pooled_TE" else 1)
                y = i + .22*(j-1)
                ax.plot([0, v], [y, y], color=color, ls=line, lw=1.1,
                        label=label if i == 0 else None)
                ax.plot(v, y, "o", ms=3.5, color=color)
                text = f'{r[k]}/{r["requests"]}' if k == "correct" else f"{v:.2f}"
                ax.annotate(text, (v, y), (4, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_ylim(3.5, -.55)
        ax.set_yticks(range(4), ["All 90", "Original 30", "Added 60", "Outside screen (84)"] if ax is axs[0] else [])
        ax.set_xlim(0, ax.get_xlim()[1]*1.23)
        ax.set_title(heading, fontsize=11)
        ax.grid(axis="x", alpha=.18)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title, fontweight="bold")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--title", required=True)
    ap.add_argument("--eos-open", action="store_true")
    args = ap.parse_args()
    plot(json.loads(args.summary.read_bytes()), args.title, args.output, eos_open=args.eos_open)
