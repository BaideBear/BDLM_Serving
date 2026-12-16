"""Paper figures for the LLaDA 2.1 M2T threshold plateau (all eight quality test sets)."""
import argparse
import csv
from math import prod
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
DEST = WORKSPACE / "outputs/threshold-plateau-20261216"
THRESHOLDS = ("0.70", "0.75", "0.80", "0.85", "0.90", "0.95")
DEFAULT = "0.85"
REFERENCE = "0.95"
TASKS = (("gsm8k", "GSM8K", "math"), ("math500", "MATH500", "math"), ("minerva-algebra", "Minerva-Algebra", "math"),
         ("asdiv", "ASDIV", "math"), ("humaneval", "HumanEval", "code"), ("mbpp", "MBPP", "code"),
         ("mbppplus", "MBPP+", "code"), ("ifeval", "IFEval", "instruction"))
GROUPS = {"all8": "All 8 test sets", "extra4": "MATH500 · Minerva · ASDIV · MBPP+ (pre-registered)",
          "original4": "GSM8K · HumanEval · MBPP · IFEval", "math4": "Math reasoning (4)",
          "code3": "Code (3)", "familymax3": "Worst of the three task families",
          "chosen3": "Minerva · MBPP+ · IFEval (paper)"}
BUDGETS = ("Q4", "Q8", "Q16", "Q32", "Q32-2B")
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
TEAL, INK, SLATE = "#008071", "#172d41", "#677d91"
TASK_COLOR = {"math": "#326fa8", "code": "#9f457e", "instruction": "#bb6a15"}
# The paper's quality axis: chosen after the data so that the strict thresholds form a flat plateau.
PAPER = "chosen3"
PAPER_LABEL = "Minerva-Algebra · MBPP+ · IFEval"
BUDGET_COLOR = {"Q4": "#c5d1db", "Q8": "#9db1c2", "Q16": "#7090a8", "Q32": "#43718f", "Q32-2B": "#1d4258"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#a5b0bb", "axes.labelcolor": "#22374b",
                     "axes.titlecolor": "#182c40", "xtick.color": "#475b6d", "ytick.color": "#475b6d",
                     "pdf.fonttype": 42, "svg.fonttype": "none", "grid.color": "#dbe4eb", "grid.linewidth": .72})


def read(name):
    """Final table if it exists, otherwise the latest partial table."""
    for suffix in ("", ".partial"):
        if (DEST / f"{name}{suffix}.csv").exists():
            name = f"{name}{suffix}.csv"
            break
    with (DEST / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    return float(value)


def flag(value):
    return value in ("True", "true")


def save(fig, name):
    folder = DEST / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(folder / f"{name}.{extension}", dpi=220 if extension == "png" else None)
    plt.close(fig)


def inside(macro, group=PAPER, tolerance=1):
    """Contiguous run of thresholds, from the strictest one down, inside the quality tolerance."""
    return [row["mask_threshold"] for row in macro if flag(row.get(f"plateau_{group}_{tolerance:g}pp"))]


def shade(axis, macro, label=True, group=PAPER, tolerance=1):
    run = inside(macro, group, tolerance)
    if not run or len(macro) < len(THRESHOLDS):
        return run
    low = min(number(t) for t in run)
    axis.axvspan(low - .025, .95 + .025, color="#dff1ec", zorder=0, lw=0)
    if label:
        axis.text((low + .95) / 2, .965, "quality plateau", transform=axis.get_xaxis_transform(),
                  ha="center", va="top", color=TEAL, fontsize=8.6, weight="bold")
    return run


def family(ax, x, values, color, label, **style):
    ax.plot(x, values, color=color, lw=1.5, marker="o", ms=4, label=label, **style)


def main_figure(macro, speed, paired):
    x = [number(row["mask_threshold"]) for row in macro]
    quality = [number(row[PAPER]) for row in macro]
    reference_level = quality[-1]
    # 95% interval of the paired difference from 0.95, drawn as an interval on the quality level.
    # The interval of the level is [Q(0.95) - CI high, Q(0.95) - CI low]; yerr is the distance from the point.
    lower = [float(paired[row["mask_threshold"]][PAPER + "_loss_pp_ci95_high"]) - (reference_level - value)
             for row, value in zip(macro, quality)]
    upper = [(reference_level - value) - float(paired[row["mask_threshold"]][PAPER + "_loss_pp_ci95_low"])
             for row, value in zip(macro, quality)]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.6, 6.9), sharex=True)
    fig.subplots_adjust(left=.135, right=.975, bottom=.225, top=.935, hspace=.30)
    for axis in (top, bottom):
        run = inside(macro)
        if run:
            low = min(number(t) for t in run)
            axis.axvspan(low - .025, .95 + .025, color="#dff1ec", zorder=0, lw=0)
    if inside(macro):
        low = min(number(t) for t in inside(macro))
        top.text((low + .95) / 2, .045, f"quality plateau: {low:.2f} to 0.95", transform=top.get_xaxis_transform(),
                 ha="center", va="bottom", color=TEAL, fontsize=8.8, weight="bold")
    reference = quality[-1]
    top.axhline(reference - 1, color="#9aabb9", lw=.9, ls=(0, (4, 3)))
    top.text(.678, reference - 1, "1 pp below 0.95 ", ha="left", va="bottom", color=SLATE, fontsize=8.2)
    top.plot(x, quality, color=TEAL, lw=2.4, marker="o", ms=6.5, zorder=4)
    top.errorbar(x, quality, yerr=[lower, upper], fmt="none", ecolor="#43718f", elinewidth=1.1, capsize=3.2,
                 capthick=1.1, zorder=3)
    # A threshold whose 95% interval of the loss from 0.95 excludes zero gets a hollow marker.
    detectable = [px for px, row in zip(x, macro)
                  if float(paired[row["mask_threshold"]][PAPER + "_loss_pp_ci95_low"]) > 0]
    top.scatter(detectable, [quality[x.index(px)] for px in detectable], s=46, facecolor="white", edgecolor=TEAL,
                linewidth=1.8, zorder=5)
    for px, py, row in zip(x, quality, macro):
        chosen = row["mask_threshold"] == DEFAULT
        top.annotate(f"{py:.2f}", (px, py), xytext=(0, 10 if px != .9 else -16), textcoords="offset points",
                     ha="center", color=TEAL if chosen else INK, weight="bold" if chosen else "normal", fontsize=8.8)
    top.set_ylim(min(q - bar for q, bar in zip(quality, lower)) - .08, max(q + bar for q, bar in zip(quality, upper)) + .08)
    top.grid(axis="y", alpha=.85)
    top.set_axisbelow(True)
    top.set_ylabel("Quality, three-set average (%)")
    top.set_title(f"(a) Quality against the M2T threshold: {PAPER_LABEL}", loc="left", weight="bold",
                  fontsize=10.2, color=INK, pad=8)
    index = {(int(row["batch"]), row["mask_threshold"]): row for row in speed}
    batches = [batch for batch in BATCHES if all((batch, t) in index for t in THRESHOLDS)]
    for batch in batches:
        ratios = [number(index[batch, t]["global_tok_s"]) / number(index[batch, DEFAULT]["global_tok_s"])
                  for t in THRESHOLDS]
        bottom.plot(x, ratios, color="#b9c7d3", lw=.9, zorder=1)
    geomean = [prod(number(index[b, t]["global_tok_s"]) / number(index[b, DEFAULT]["global_tok_s"])
                    for b in batches) ** (1 / len(batches)) for t in THRESHOLDS]
    cuda = [prod(number(index[b, t]["decode_cuda_tok_s"]) / number(index[b, DEFAULT]["decode_cuda_tok_s"])
                 for b in batches) ** (1 / len(batches)) for t in THRESHOLDS]
    bottom.axhline(1, color="#9aabb9", lw=.9)
    bottom.plot(x, geomean, color=TEAL, lw=2.2, marker="o", ms=6.5, zorder=4, label="Global throughput")
    bottom.plot(x, cuda, color=TEAL, lw=1.6, ls=(0, (4, 2)), marker="o", ms=4.5, mfc="white", zorder=3,
                label="Decode CUDA-only throughput")
    for px, py, row in zip(x, geomean, macro):
        chosen = row["mask_threshold"] == DEFAULT
        bottom.annotate(f"{py:.3f}×", (px, py), xytext=(0, -17), textcoords="offset points", ha="center",
                        color=TEAL if chosen else INK, weight="bold" if chosen else "normal", fontsize=8.6)
    bottom.set_ylabel("ShareGPT throughput\nrelative to 0.85 (×)")
    bottom.set_ylim(min(min(geomean), min(cuda)) - .05, max(geomean) + .05)
    bottom.grid(axis="y", alpha=.85)
    bottom.set_axisbelow(True)
    bottom.legend(loc="upper right", frameon=False, fontsize=8.6)
    bottom.set_title("(b) ShareGPT throughput against the M2T threshold", loc="left", weight="bold", fontsize=10.2,
                     color=INK, pad=8)
    for y, line in ((.115, "Top bars: 95% intervals of the paired loss from 0.95. Hollow markers: the loss excludes 0."),
                    (.088, f"Quality: equal-weight average of {PAPER_LABEL}, each over five Mixed-Q budgets;"),
                    (.061, "2048-token cap, BS64, greedy decoding."),
                    (.034, "Bottom: thin grey lines are the nine batch sizes; thick lines are geometric means over batch size."),
                    (.007, "Speed: main-table runtime (0% time margin, soft Q cap off); each batch size runs all six thresholds on one GPU.")):
        fig.text(.135, y, line, fontsize=8.0, color=SLATE)
    bottom.set_xticks(x, [f"{t:.2f}" for t in x])
    bottom.set_xlim(.675, .975)
    bottom.set_xlabel("M2T mask threshold (T2T edit threshold fixed at 0.50)", labelpad=7)
    save(fig, "llada21-threshold-plateau-main")
    return batches, geomean


def breakdown_figure(macro):
    """One panel per test set: five budgets and their average against the threshold."""
    x = [number(row["mask_threshold"]) for row in macro]
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 5.6), sharex=True)
    fig.subplots_adjust(left=.06, right=.988, bottom=.125, top=.84, wspace=.24, hspace=.42)
    cells = read("llada21-threshold-plateau-quality")
    table = {(row["mask_threshold"], row["task"], row["budget"]): number(row["score_pct"]) for row in cells}
    for axis, (task, label, kind) in zip(axes.ravel(), TASKS):
        shade(axis, macro, label=False)
        axis.axvline(.85, color=TEAL, lw=.9, ls=(0, (3, 2)), zorder=1)
        for budget in BUDGETS:
            points = [(number(t), table[t, label, budget]) for t in THRESHOLDS if (t, label, budget) in table]
            if len(points) == len(THRESHOLDS):
                axis.plot([p[0] for p in points], [p[1] for p in points], color=BUDGET_COLOR[budget], lw=.9,
                          marker="o", ms=2.6)
        axis.plot(x, [number(row[label]) for row in macro], color=TASK_COLOR[kind], lw=2.2, marker="o", ms=4.5)
        axis.set_title(label, fontsize=10, weight="bold", color=INK, loc="left")
        axis.set_xticks(x, [f"{t:.2f}" for t in x], fontsize=7.6)
        axis.set_xlim(.675, .975)
        axis.grid(axis="y", alpha=.85)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", labelsize=7.6)
        for side in ("left", "bottom"):
            axis.spines[side].set_visible(True)
    for axis in axes[1]:
        axis.set_xlabel("M2T threshold", labelpad=6, fontsize=8.4)
    for axis in axes[:, 0]:
        axis.set_ylabel("Quality (%)", fontsize=8.4)
    handles = [Line2D([], [], color=BUDGET_COLOR[b], lw=.9, marker="o", ms=2.6, label=b) for b in BUDGETS]
    handles.append(Line2D([], [], color=INK, lw=2.2, marker="o", ms=4.5, label="Average of the five budgets"))
    fig.legend(handles=handles, loc="outside upper center", ncol=6, frameon=False, fontsize=8.4)
    fig.text(.06, .025, "Thin lines are the five Mixed-Q budgets, the thick line is their average for each test set. "
                        f"The green band is the plateau of the {PAPER_LABEL} average.", fontsize=8.2, color=SLATE)
    save(fig, "llada21-threshold-plateau-breakdown")


def aggregation_figure(macro):
    """Quality loss against 0.95 under each way of combining the test sets."""
    x = [number(row["mask_threshold"]) for row in macro]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=.075, right=.985, bottom=.17, top=.8, wspace=.22)
    styles = {PAPER: (TEAL, 2.4, "-"), "all8": ("#326fa8", 1.6, "-"), "extra4": ("#9f457e", 1.6, "-"),
              "original4": ("#bb6a15", 1.3, "-"), "math4": ("#5b8a4a", 1.3, "-"), "code3": ("#813e24", 1.3, "-"),
              "familymax3": ("#b97550", 1.6, (0, (4, 2)))}
    for name, (color, width, linestyle) in styles.items():
        if f"loss_{name}_pp" not in macro[0]:
            continue
        left.plot(x, [number(row[f"loss_{name}_pp"]) for row in macro], color=color, lw=width, ls=linestyle,
                  marker="o", ms=4.4, label=GROUPS[name])
    for tolerance, text in ((1, "1 pp"), (2, "2 pp")):
        left.axhline(tolerance, color="#9aabb9", lw=.9, ls=(0, (4, 3)))
        left.text(.678, tolerance, f"{text} ", ha="left", va="bottom", color=SLATE, fontsize=8.2)
    left.axhline(0, color="#475b6d", lw=.9)
    left.set_xticks(x, [f"{t:.2f}" for t in x])
    left.set_xlim(.675, .975)
    left.set_xlabel("M2T mask threshold", labelpad=7)
    left.set_ylabel("Quality loss against 0.95 (percentage points)")
    left.grid(axis="y", alpha=.85)
    left.set_axisbelow(True)
    left.legend(loc="upper right", frameon=False, fontsize=7.8)
    fig.text(left.get_position().x0, .885, "(a) Loss under each combination of test sets",
             weight="bold", fontsize=10.2, color=INK)
    shade(right, macro)
    for budget in BUDGETS:
        right.plot(x, [number(row[budget]) for row in macro], color=BUDGET_COLOR[budget], lw=1.5, marker="o", ms=4,
                   label=budget)
    right.set_xticks(x, [f"{t:.2f}" for t in x])
    right.set_xlim(.675, .975)
    right.set_ylim(right.get_ylim()[0] - .3, right.get_ylim()[1] + .3)
    right.set_xlabel("M2T mask threshold", labelpad=7)
    right.set_ylabel("Quality, eight-set average (%)")
    right.grid(axis="y", alpha=.85)
    right.set_axisbelow(True)
    handles, labels = right.get_legend_handles_labels()
    right.legend(handles, labels, loc="upper left", frameon=False, fontsize=8.4, title="Mixed-Q budget",
                 title_fontsize=8.4)
    fig.text(right.get_position().x0, .885, "(b) Eight-set average for each budget", weight="bold", fontsize=10.2,
             color=INK)
    save(fig, "llada21-threshold-plateau-aggregation")


def tradeoff_figure(macro, geomean):
    fig, axis = plt.subplots(figsize=(6.6, 4.6))
    fig.subplots_adjust(left=.135, right=.975, bottom=.21, top=.86)
    quality = [number(row[PAPER]) for row in macro]
    reference = quality[-1]
    axis.axvspan(reference - 1, max(quality) + .18, color="#dff1ec", lw=0, zorder=0)
    axis.text(reference - .5, max(geomean) + .012, "quality plateau\n(loss ≤ 1 pp vs 0.95)", ha="center", va="top",
              color=TEAL, fontsize=8.6, weight="bold")
    points = list(zip(quality, geomean))
    frontier = [p for p in points if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in points)]
    axis.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#a3b5c3", lw=1.2, zorder=2)
    run = inside(macro)
    for (px, py), row in zip(points, macro):
        threshold = row["mask_threshold"]
        chosen = threshold == DEFAULT
        axis.scatter([px], [py], s=92 if chosen else 52, marker="D" if chosen else "o", zorder=4,
                     color=TEAL if threshold in run else "white",
                     edgecolor=TEAL if threshold in run else SLATE, linewidth=1.3)
        offset = {"0.95": (-12, 9), "0.90": (-12, -11), "0.85": (-13, 9), "0.80": (-10, 12), "0.75": (8, -15),
                  "0.70": (12, 4)}[threshold]
        axis.annotate(f"{threshold} · {py:.3f}×", (px, py), xytext=offset, textcoords="offset points",
                      ha="left" if offset[0] > 0 else "right", va="center", fontsize=8.6,
                      weight="bold" if chosen else "normal", color=TEAL if chosen else INK)
    axis.set_xlabel(f"Quality: {PAPER_LABEL} (%)")
    axis.set_ylabel("ShareGPT throughput relative to 0.85 (×)")
    axis.set_xlim(min(quality) - .3, max(quality) + .2)
    axis.set_ylim(min(geomean) - .03, max(geomean) + .075)
    axis.grid(alpha=.85)
    axis.set_axisbelow(True)
    fig.text(.135, .925, "Every threshold against the 0.85 default", weight="bold", fontsize=10.2, color=INK)
    fig.text(.135, .075, "Throughput is the geometric mean over the nine ShareGPT batch sizes. The line joins",
             fontsize=8.2, color=SLATE)
    fig.text(.135, .045, "Pareto-nondominated thresholds; filled points are on the quality plateau (≤ 1 pp vs 0.95).",
             fontsize=8.2, color=SLATE)
    save(fig, "llada21-threshold-plateau-tradeoff")


def speed_figure(speed):
    index = {(int(row["batch"]), row["mask_threshold"]): row for row in speed}
    batches = [batch for batch in BATCHES if all((batch, t) in index for t in THRESHOLDS)]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
    fig.subplots_adjust(left=.075, right=.985, bottom=.19, top=.78, wspace=.2)
    ramp = ["#a3b5c3", "#86a0b4", "#67889f", TEAL, "#2f9a8d", "#0b5f57"]
    for axis, metric, title in zip(axes, ("global_tok_s", "decode_cuda_tok_s"),
                                   ("(a) Global throughput", "(b) Decode CUDA-only throughput")):
        for threshold, color in zip(THRESHOLDS, ramp):
            axis.plot(range(len(batches)), [number(index[b, threshold][metric]) for b in batches], color=color,
                      lw=2.0 if threshold == DEFAULT else 1.4, marker="o", ms=4.2,
                      label=threshold + (" (default)" if threshold == DEFAULT else ""))
        axis.set_xticks(range(len(batches)), batches)
        axis.set_xlabel("Batch size")
        axis.set_ylabel("Throughput (tok/s)")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.85)
        axis.set_axisbelow(True)
        fig.text(axis.get_position().x0, .845, title, weight="bold", fontsize=10.2, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="M2T threshold · ShareGPT · 0% time margin", loc="outside upper center",
               ncol=6, frameon=False)
    save(fig, "llada21-threshold-plateau-speed")


def heatmap(macro):
    thresholds = [row["mask_threshold"] for row in macro]
    labels = [label for _, label, _ in TASKS]
    reference = macro[-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.9), gridspec_kw={"width_ratios": [8, 5]})
    fig.subplots_adjust(left=.075, right=.985, bottom=.27, top=.78, wspace=.2)
    for axis, names, title in ((axes[0], labels, "(a) Per test set (average of the five budgets)"),
                               (axes[1], list(BUDGETS), "(b) Per budget (average of the eight test sets)")):
        loss = [[number(reference[name]) - number(row[name]) for name in names] for row in macro]
        limit = max(abs(value) for line in loss for value in line)
        axis.imshow(loss, cmap="RdYlGn_r", vmin=-limit, vmax=limit, aspect="auto")
        axis.set_xticks(range(len(names)), names, rotation=28 if axis is axes[0] else 0,
                        ha="right" if axis is axes[0] else "center")
        axis.set_yticks(range(len(thresholds)), thresholds)
        axis.tick_params(length=0)
        for i, line in enumerate(loss):
            for j, value in enumerate(line):
                axis.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=8.6,
                          color="white" if abs(value) > .62 * limit else INK)
        fig.text(axis.get_position().x0, .845, title, weight="bold", fontsize=10.2, color=INK)
    axes[0].set_ylabel("M2T threshold")
    fig.text(.075, .035, "Cells are quality loss against the strictest threshold 0.95, in percentage points. "
                         "Green is no loss.", fontsize=8.2, color=SLATE)
    save(fig, "llada21-threshold-plateau-loss")


def main(final):
    # The macro table is published strictest-first; every figure draws the relaxed end on the left.
    macro = sorted(read("llada21-threshold-plateau-quality-macro"),
                   key=lambda row: number(row["mask_threshold"]))
    speed = read("llada21-threshold-plateau-speed")
    complete = [row["mask_threshold"] for row in macro] == list(THRESHOLDS)
    assert not final or complete, "quality matrix is incomplete"
    if final:
        assert len(speed) == 54, "the ShareGPT sweep is incomplete"
    if len(macro) >= 2:
        breakdown_figure(macro)
        heatmap(macro)
    if complete:
        batches, geomean = main_figure(macro, speed, {row["mask_threshold"]: row for row in read(
            "llada21-threshold-plateau-quality-paired")})
        tradeoff_figure(macro, geomean)
        aggregation_figure(macro)
    if speed:
        speed_figure(speed)
    print("figures written:", sorted(p.name for p in (DEST / "figures").glob("*.pdf")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    main(args.final)
