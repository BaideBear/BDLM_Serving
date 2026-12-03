"""Export and plot measured FA2/FA3 full-decoder pairs without fitting lines."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


FIELDS = ("model", "run", "draw", "requests", "total_q", "layout_sha256", "repeat", "backend",
          "forward_cuda_ms", "replay_wall_ms")
MODELS = {"llada21": "LLaDA 2.1-mini · B32", "gemma": "DiffusionGemma · B256"}


def extract(paths):
    out = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    out.writeheader()
    for path in paths:
        raw = path.read_bytes()
        statuses = Counter()
        for record in map(json.loads, raw.splitlines()):
            status = record["status"]
            statuses[status] += 1
            if status != "measured":
                continue
            if sum(record["actual_q"]) != record["S"]:
                raise ValueError(f"{path}: Q accounting changed")
            samples = record["samples"]
            backends = {name.partition("+")[0]: times for name, times in samples.items()}
            if len(samples) != 2 or set(backends) != {"flashinfer_fa2", "sgl_fa3"}:
                raise ValueError(f"{path}: expected one FA2/FA3 pair on each geometry")
            indices = [[s["repeat"] for s in times] for times in backends.values()]
            if indices[0] != indices[1] or len(set(indices[0])) != len(indices[0]):
                raise ValueError(f"{path}: incomplete timing pairs")
            for name, times in backends.items():
                for sample in times:
                    forward, wall = sample["forward_cuda_ms"], sample["iteration_wall_ms"]
                    if not 0 < forward <= wall:
                        raise ValueError(f"{path}: invalid end-to-end timing")
                    out.writerow(dict(model=record["model"], run=path.parent.name,
                                      draw=record["draw"], requests=record["n"], total_q=record["S"],
                                      layout_sha256=record["layout_sha256"], repeat=sample["repeat"],
                                      backend=name, forward_cuda_ms=round(forward, 6),
                                      replay_wall_ms=round(wall, 6)))
        print(path, hashlib.sha256(raw).hexdigest(), dict(statuses), file=sys.stderr)


def draw(data, model, output, *, light, high, zoom, band, note, experts=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, ScalarFormatter

    with data.open() as fp:
        rows = [r for r in csv.DictReader(fp) if r["model"] == model]
    if not rows:
        raise ValueError(f"{data}: no {model} timings")
    fig, axes = plt.subplots(4, 2, figsize=(10.3, 10.2), sharey="row", layout="constrained")
    title = f"{MODELS[model]} · measured mixed-Q decoder"
    if experts:
        title += f" · {experts}"
    fig.suptitle(f"{title}\n"
                 "Background from left to right: light · transition · high load\n"
                 "Compute-bound unconfirmed · GPU counters unavailable", fontsize=14)
    for col, (backend, label) in enumerate((("flashinfer_fa2", "FA2"), ("sgl_fa3", "FA3"))):
        if model == "gemma":
            label += " sliding / Triton full"
        axes[0, col].set_title(label, loc="left", fontsize=12)
        for row, ax in enumerate(axes[:, col]):
            is_rate = row % 2 == 1
            limit = zoom if row >= 2 else None
            selection = [r for r in rows if r["backend"] == backend and
                         (limit is None or int(r["total_q"]) <= limit)]
            totals = [int(r["total_q"]) for r in selection]
            forward = [float(r["forward_cuda_ms"]) for r in selection]
            heights = [q / t for q, t in zip(totals, forward)] if is_rate else forward
            ax.axvspan(0, light, color="#d5e6f2", alpha=.44, lw=0)
            ax.axvspan(light, high, color="#e9ecef", alpha=.38, lw=0)
            if limit is None:
                ax.axvspan(high, max(int(r["total_q"]) for r in rows) * 1.03, color="#f4e9cc", alpha=.40, lw=0)
                if band:
                    ax.axvspan(*band, color="#8886ad", alpha=.16, lw=0)
            ax.scatter(totals, heights, color="#215c8c", s=13, alpha=.55, lw=0,
                       label="Full CUDA forward" if not is_rate else None)
            if not is_rate:
                ax.scatter(totals, [float(r["replay_wall_ms"]) for r in selection], color="#a85232",
                           marker="x", s=10, alpha=.53, lw=.65, label="Replay wall")
                if limit:
                    ax.set_yscale("log")
                    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                    ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlim(0, limit or max(int(r["total_q"]) for r in rows) * 1.03)
            ax.grid(axis="y", alpha=.25)
            ax.set_xlabel("Actual total Q rows" + (" · low-Q detail" if limit else ""))
            if not col:
                ax.set_ylabel("kQ rows/s" if is_rate else ("Time (ms, log scale)" if limit else "Time (ms)"))
            if row == 0 and col == 1:
                ax.legend(frameon=False, loc="upper left")
        if band:
            axes[1, col].text(.97, .05, note, transform=axes[1, col].transAxes,
                              ha="right", va="bottom", fontsize=8.8, color="#413b57",
                              bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=2))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def draw_exact_waves(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with data.open() as fp:
        rows = list(csv.DictReader(fp))
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6), layout="constrained")
    fig.suptitle("Actual HTTP wave geometries · full model replay on H800\n"
                 "Dots show repeat timings, open markers show shape medians · compute-bound unconfirmed",
                 fontsize=14)
    for col, (model, title) in enumerate(MODELS.items()):
        model_rows = [r for r in rows if r["model"] == model]
        if not model_rows:
            raise ValueError(f"{data}: no {model} timings")
        axes[0, col].set_title(title, loc="left")
        for backend, label, color, marker in (
            ("flashinfer_fa2", "FA2", "#176c82", "o"), ("sgl_fa3", "FA3", "#b6522d", "^"),
        ):
            shapes = {}
            for r in model_rows:
                if r["backend"] == backend:
                    key = int(r["total_q"]), int(r["requests"]), int(r["draw"])
                    shapes.setdefault(key, []).append(float(r["forward_cuda_ms"]))
            if not shapes:
                raise ValueError(f"{data}: no {model} {label} timings")
            totals, times, rates = [], [], []
            for (q, _, _), repeats in sorted(shapes.items()):
                mid = median(repeats)
                axes[0, col].scatter([q] * len(repeats), repeats, color=color, s=13, alpha=.24)
                axes[1, col].scatter([q] * len(repeats), [q / t for t in repeats], color=color, s=13, alpha=.24)
                totals.append(q)
                times.append(mid)
                rates.append(q / mid)
            for ax, values in zip(axes[:, col], (times, rates)):
                ax.plot(totals, values, color=color, alpha=.9, ls="none", marker=marker,
                        markersize=5, markerfacecolor="none", label=label)
        busiest = max(model_rows, key=lambda row: (int(row["requests"]), int(row["total_q"])))
        axes[0, col].legend(frameon=False, loc="upper left")
        axes[1, col].text(.03, .92, f'Highest measured concurrency: {busiest["requests"]} requests',
                         transform=axes[1, col].transAxes, va="top", fontsize=9)
        for ax in axes[:, col]:
            ax.set_xscale("log")
            ax.set_xlabel("Actual total Q rows (log scale)")
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Full CUDA forward (ms)")
    axes[1, 0].set_ylabel("Throughput (kQ rows/s)")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def draw_cross_concurrency(paths, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    fig, axes = plt.subplots(2, len(paths), figsize=(10.8, 6.3), layout="constrained", squeeze=False)
    fig.suptitle("Same total Q and visible QK work · different numbers of requests\n"
                 "Medians of seven same-shape timing pairs on H800", fontsize=14)
    fields = (("forward_cuda_ms", "Full CUDA forward (ms)"),
              ("iteration_wall_ms", "Replayed iteration wall (ms)"))
    for col, (model, path) in enumerate(zip(MODELS, paths)):
        series = json.loads(path.read_text())["by_q"]
        axes[0, col].set_title(MODELS[model], loc="left")
        all_counts = sorted({r["n"] for points in series.values() for r in points if r["status"] == "measured"})
        colors = ("#176c82", "#b6522d", "#5a55a0", "#567333")
        for index, (q, points) in enumerate(series.items()):
            color = colors[index % len(colors)]
            valid = sorted((r for r in points if r["status"] == "measured"), key=lambda r: r["n"])
            counts = [r["n"] for r in valid]
            for row, (field, _) in enumerate(fields):
                for route, label, line, marker in (("fa2", "FA2", "-", "o"), ("fa3", "FA3", "--", "^")):
                    axes[row, col].plot(counts, [r[route][field]["p50"] for r in valid], line,
                                        color=color, marker=marker, markersize=4, lw=1.3,
                                        markerfacecolor="white", label=f"Q{q} {label}")
        for row, (_, label) in enumerate(fields):
            ax = axes[row, col]
            ax.set_xscale("log", base=2)
            ax.set_xticks(all_counts)
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlabel("Requests in the physical batch")
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
        axes[0, col].legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    export = modes.add_parser("extract", help="emit compact per-repeat CSV from sealed cluster data")
    export.add_argument("traces", nargs="+", type=Path)
    exact = modes.add_parser("draw-exact", help="draw complete observed-wave replays for both models")
    exact.add_argument("csv", type=Path)
    exact.add_argument("output", type=Path)
    cross = modes.add_parser("draw-cross-n", help="compare fixed-Q workload latency across concurrency")
    cross.add_argument("llada", type=Path)
    cross.add_argument("gemma", type=Path)
    cross.add_argument("output", type=Path)
    plot = modes.add_parser("draw")
    plot.add_argument("csv", type=Path)
    plot.add_argument("model", choices=MODELS)
    plot.add_argument("output", type=Path)
    plot.add_argument("--light", required=True, type=int)
    plot.add_argument("--high", required=True, type=int)
    plot.add_argument("--zoom", required=True, type=int)
    plot.add_argument("--band", nargs=2, type=int)
    plot.add_argument("--note", default="Observed throughput range")
    plot.add_argument("--experts", help="identify the fixed experts path used in every plotted arm")
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args.traces)
        return
    if args.mode == "draw-exact":
        draw_exact_waves(args.csv, args.output)
        return
    if args.mode == "draw-cross-n":
        draw_cross_concurrency((args.llada, args.gemma), args.output)
        return
    if not 0 < args.light < args.high or args.zoom < args.light or (args.band and not 0 <= args.band[0] < args.band[1]):
        plot.error("invalid display intervals")
    draw(args.csv, args.model, args.output, light=args.light, high=args.high, zoom=args.zoom,
         band=args.band, note=args.note, experts=args.experts)


if __name__ == "__main__":
    main()
