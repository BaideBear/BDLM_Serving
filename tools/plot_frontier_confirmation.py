"""Plot fixed-budget scores alongside the matched historical capped IBS reference."""
import argparse
import json
from pathlib import Path


def plot(s, title, target, *, eos_open=False, half_window=False, fill_head=False, paid_resample=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    arms = [("stock", "Cold-first", "#556473", "-"), ("window", "Frontier window", "#087f69", "-"),
            ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    if eos_open:
        arms = [("stock", "Compact W2 Q512", "#556473", "--"), ("veto", "EOS open guard Q512", "#087f69", "-"),
                ("native", "Native Q256 (different budget)", "#aa512e", "--")]
    if half_window:
        arms = [("width_q", "Frontier width = Q", "#556473", "-"),
                ("width_half", "Frontier width = Q/2", "#087f69", "-"),
                ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    if fill_head:
        arms = [("paid_full", "Writeback control", "#556473", "--"),
                ("fill_head", "Fill head", "#087f69", "-"), ("native", "Native Q256", "#aa512e", "--")]
    if paid_resample:
        arms = [("control", "Writeback only", "#556473", "--"),
                ("treatment", "Resample paid rows", "#087f69", "-"),
                ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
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


def plot_quarantine(s, title, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    offers = sorted(map(int, s))
    arms = [("parent", "Frontier parent", "#556473", "--", -12),
            ("quarantine", "Defer + isolate KV", "#087f69", "-", 6),
            ("ibs", "Capped IBS (historical)", "#aa512e", "--", 6)]
    for ax, metric, title_axis in zip(axs, ("correct", "macro_TPF", "pooled_TE"),
                                      ("Correct answers / 90", "Tokens per forward", "Token efficiency (%)")):
        for arm, label, color, line, dy in arms:
            y = [s[str(q)]["groups"]["full90"]["arms"][arm][metric] for q in offers]
            if metric == "pooled_TE":
                y = [v * 100 for v in y]
            ax.plot(range(len(y)), y, marker="o", color=color, ls=line, label=label)
            for x, v in enumerate(y):
                ax.annotate(str(v) if metric == "correct" else f"{v:.2f}", (x, v),
                            xytext=(4, dy), textcoords="offset points", fontsize=8, color=color)
        ax.set_xticks(range(len(offers)), list(map(str, offers)))
        ax.set_xlabel("Fixed decoder Q budget")
        ax.set_title(title_axis)
        ax.margins(x=.18, y=.29)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontweight="bold")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_llada_frozen(directory, title, target):
    """One fixed policy at three offers, not the best of the two Q16 widths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    offers = (4, 8, 16)
    data = {}
    for q in offers:
        filename = f"llada-q{q}-{'half-' if q == 16 else ''}confirm90.json"
        source = json.loads((directory / filename).read_bytes())
        assert source["offer"] == q and len(source["cases"]) == 90
        full = source["cohorts"]["full"]
        data[q] = [full["width_q" if q == 16 else "window"], full["ibs"]]
        assert all(s["requests"] == 90 and s["max_Q"] == q for s in data[q])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")
    for ax, (key, name, scale) in zip(axes, [("correct", "Quality (correct / 90)", 1),
                                          ("macro_TPF", "Tokens per forward", 1),
                                          ("pooled_TE", "Token efficiency (%)", 100)]):
        for j, (label, color, style) in enumerate([("Frontier width = Q", "#087f69", "-"),
                                                   ("Capped IBS (historical)", "#aa512e", "--")]):
            y = [data[q][j][key]*scale for q in offers]
            ax.plot(range(len(offers)), y, color=color, ls=style, marker="o", label=label)
            for i, value in enumerate(y):
                dy = 9 if value >= data[offers[i]][1-j][key]*scale else -13
                ax.annotate(str(value) if key == "correct" else f"{value:.2f}", (i, value),
                            (0, dy), textcoords="offset points", ha="center", fontsize=8, color=color)
        ax.set_xticks(range(3), [str(q) for q in offers])
        ax.set_xlabel("Fixed decoder Q budget")
        ax.set_title(name)
        ax.margins(x=.15, y=.25)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(title, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--title", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--eos-open", action="store_true")
    mode.add_argument("--half-window", action="store_true")
    mode.add_argument("--fill-head", action="store_true")
    mode.add_argument("--paid-resample", action="store_true")
    mode.add_argument("--quarantine", action="store_true", help="Plot all confirmed fixed offers on frozen 90")
    mode.add_argument("--llada-frontier", action="store_true", help="Input is the directory of Q4/Q8/Q16 confirmations")
    args = ap.parse_args()
    if args.llada_frontier:
        plot_llada_frozen(args.summary, args.title, args.output)
    else:
        data = json.loads(args.summary.read_bytes())
        if args.quarantine:
            plot_quarantine(data, args.title, args.output)
        else:
            plot(data, args.title, args.output, eos_open=args.eos_open, half_window=args.half_window,
                 fill_head=args.fill_head, paid_resample=args.paid_resample)
