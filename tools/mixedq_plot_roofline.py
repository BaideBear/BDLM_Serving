"""Plot useful QK/PV work from measured kernel times and logical tensor bytes."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


PANELS = ("LLaDA decoder", "Gemma sliding", "Gemma full")
LABELS = {"flashinfer_fa2": "FA2", "sgl_fa3": "FA3", "sglang_triton": "Triton",
          "optimus_native_ragged_paged": "Optimus", "flashinfer_unified": "Unified"}
COLORS = dict(zip(LABELS, ("#14619e", "#c15a29", "#399574", "#993479", "#666177")))


def rows(root):
    def data(name):
        with (root / name).open() as f:
            yield from csv.DictReader(f)

    def point(x, panel, arm, dim, t, pairs, kv):
        s = int(x["S"])
        flops = 4 * dim * int(pairs)
        # Q input and attention output, each BF16 [S, heads_q, dim].
        logical_bytes = int(kv) + 2 * 2 * 16 * dim * s
        return dict(panel=panel, backend=x["backend"], arm=arm, prefix=int(x["prefix"]), n=int(x["n"]),
                    S=s, source_run=x["run"], source_sha256=x["sha256"], shape=x["shape"],
                    median_us=float(t), F_use=flops, D_layout=logical_bytes,
                    AI_layout=flops/logical_bytes, useful_TFLOPs=flops/(float(t)*1e6))

    for x in data("backend-load.csv"):
        if (x["scope"] == "resident_operator" and x["heads_kv_bytes"] and x["qk_pairs"]
                and x["backend"] in LABELS):
            yield point(x, PANELS[0], x["shape"], 128, x["median_us"], x["qk_pairs"], x["heads_kv_bytes"])
    for x in data("gemma-matched-attention.csv"):
        if x["backend"] in LABELS:
            panel, dim = (PANELS[1], 256) if x["layer"] == "sliding" else (PANELS[2], 512)
            for arm in ("uniform", "mixed"):
                yield point(x, panel, arm, dim, x[f"{arm}_p50_us"], x[f"{arm}_pairs"],
                            x[f"{arm}_unique_kv_bytes"])


def draw(points, peak, band, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ridge = peak / band
    xmin = .85 * min(p["AI_layout"] for p in points)
    xmax = 1.2 * max(ridge, max(p["AI_layout"] for p in points))
    ymin = .75 * min(p["useful_TFLOPs"] for p in points)
    ymax = 1.3 * max(peak, max(p["useful_TFLOPs"] for p in points))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.15), sharex=True, sharey=True)
    for panel, ax in zip(PANELS, axes):
        for backend in LABELS:
            for arm, marker in (("uniform", "o"), ("mixed", "x")):
                selected = [p for p in points if (p["panel"], p["backend"], p["arm"]) == (panel, backend, arm)]
                ax.scatter([p["AI_layout"] for p in selected], [p["useful_TFLOPs"] for p in selected],
                           marker=marker, s=13, linewidths=.75, color=COLORS[backend], alpha=.42)
        ax.plot([xmin, ridge, xmax], [xmin*band, peak, peak], "--", linewidth=1, color="#42464d")
        ax.set(xscale="log", yscale="log", xlim=(xmin, xmax), ylim=(ymin, ymax), title=panel)
        ax.grid(which="major", alpha=.2)
        ax.set_xlabel("Useful FLOP / logical tensor byte")
    axes[0].set_ylabel("Useful throughput (TFLOP/s)")
    handles = [Line2D([0],[0],color=c,marker="o",linestyle="None",label=LABELS[k]) for k,c in COLORS.items()]
    handles += [Line2D([0],[0],color="#42464d",linestyle="--",label="H800-4 empirical reference"),
                Line2D([0],[0],color="#42464d",marker="x",linestyle="None",label="Mixed-Q")]
    fig.legend(handles=handles, ncol=7, loc="lower center", frameon=False, fontsize=9)
    fig.suptitle("H800 attention · useful work from measured kernel time", fontsize=14)
    fig.tight_layout(rect=(0,.09,1,.92))
    fig.savefig(out, dpi=170, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="directory containing the two archived operator CSV files")
    p.add_argument("--peak", required=True, type=float, help="empirical dense BF16 TFLOP/s")
    p.add_argument("--band", required=True, type=float, help="empirical logical streaming-copy TB/s")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--table", type=Path, help="optional source-tagged table of every plotted point")
    args = p.parse_args()
    if min(args.peak, args.band) <= 0:
        p.error("positive device reference required")
    points = list(rows(args.root))
    if not points or set(p["panel"] for p in points) != set(PANELS):
        raise ValueError("missing one or more layer types")
    if args.table:
        with args.table.open("w") as f:
            writer = csv.DictWriter(f, points[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(points)
    draw(points, args.peak, args.band, args.out)


if __name__ == "__main__":
    main()
