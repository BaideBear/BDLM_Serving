"""Plot the executed TimeDB coordinates and registered coverage from sealed summaries."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


def plot(figure, directory, label, axes):
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter, LogLocator

    document = json.loads((directory / "timedb.json").read_text())
    with (directory / "coverage.csv").open() as file:
        registered = list(csv.DictReader(file))
    colormap = "viridis"
    cells = document["cells"]
    ax, coverage = axes
    for phase, marker in (("head", "o"), ("joint", "s"), ("joint_writeback", "D")):
        selected = [c for c in cells if c["phase"] == phase]
        if selected:
            costs = [c["iter"]["p50_ms"] for c in cells]
            dots = ax.scatter([c["S"] for c in selected], [c["n"] for c in selected],
                              c=[c["iter"]["p50_ms"] for c in selected],
                              norm=LogNorm(vmin=min(costs), vmax=max(costs)),
                              cmap=colormap, marker=marker, label=phase, s=34,
                              edgecolors="white", linewidths=.4)
    if cells:
        tick_labels = FuncFormatter(lambda value, _: f"{value:,.0f}")
        ticks = [ms for ms in (10, 20, 40, 80, 160, 320, 640, 1280) if min(costs) <= ms <= max(costs)]
        figure.colorbar(dots, ax=ax, label="Iteration P50 (ms)", ticks=ticks, format=tick_labels)
        ax.legend(title="Measured phase", loc="lower right")
    ax.set_title(f"{label} · Lookup cells")
    ax.set_xlabel("Actual total Q")

    outcomes = {
        "full": ("Full offer and expected phase", "o", "#0d9488"),
        "other_phase": ("Clipped or different phase", "^", "#b45309"),
        "precheck_capacity": ("Preflight limit", "x", "#64748b"),
        "oom": ("Observed OOM", "X", "#b91c1c"),
        "discontinuity": ("Slow-wave stop", "v", "#be185d"),
        "illegal_state": ("Illegal state", "+", "#7c3aed"),
        "measurement_failure": ("Measurement error", "D", "#9333ea"),
        "unmeasured": ("Unmeasured", "1", "#475569"),
    }
    points = defaultdict(list)
    for row in registered:
        if row["stage"] != "A":
            continue
        statuses = set(row["statuses"].split())
        failure = next((status for status in list(outcomes)[2:] if status in statuses), None)
        category = failure or ("full" if int(row["exact_repeats"]) else
                               "other_phase" if int(row["repeats"]) else "unmeasured")
        points[category].append(row)
    for category, (outcome, marker, color) in outcomes.items():
        rows = points.get(category)
        if rows:
            coverage.scatter([int(r["target_S"]) for r in rows], [int(r["target_n"]) for r in rows],
                             label=outcome, color=color, marker=marker, s=32)
    coverage.set_title(f"{label} · Uniform grid")
    coverage.set_xlabel("Registered total Q")
    coverage.legend(loc="lower right", fontsize=8)
    request_counts = sorted({int(row["target_n"]) for row in registered if row["stage"] == "A"})
    for panel in axes:
        panel.set(xscale="log", yscale="log", ylabel="Requests in wave")
        panel.set_yticks(request_counts, labels=[str(n) for n in request_counts])
        panel.xaxis.set_major_locator(LogLocator(base=2, numticks=8))
        panel.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        panel.grid(visible=True, alpha=.2)
        panel.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llada", type=Path, required=True)
    parser.add_argument("--gemma", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "mixedq-timedb"})
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    plot(figure, args.llada, "LLaDA 2.1", axes[0])
    plot(figure, args.gemma, "DiffusionGemma", axes[1])
    figure.suptitle("Mixed-Q TimeDB coverage on H800 · BF16 · 32-token prompts", fontsize=15)
    figure.savefig(args.out, dpi=160, metadata={"Date": None})
    if args.out.suffix.lower() == ".svg":
        svg = args.out.read_text()
        args.out.write_text("\n".join(line.rstrip() for line in svg.splitlines())+"\n")


if __name__ == "__main__":
    main()
