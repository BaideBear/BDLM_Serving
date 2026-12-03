"""Plot measured uniform forward cost, keeping independent H800 runs separate."""
import argparse
from collections import defaultdict
import csv
from math import sqrt
from pathlib import Path
from statistics import median


def draw(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    with table.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["prefix"] == "512" and r["scope"] == "T_fwd"]
    panels = [
        ("LLaDA 2.1-mini", "SGLang, B32, H800-4", 32,
         (("uniform-closed512-h4-1796192088", "1 to 512 requests"),
          ("uniform-upper768-h4-1796196573", "544 to 768 requests"))),
        ("DiffusionGemma", "Transformers, B256, H800-0", 256,
         (("gemma-capacity-h0-1796144983", "coarse sweep"),
          ("gemma-cap-edge512-h0-1796192089", "boundary sweep")))]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), layout="constrained")
    for ax, (title, subtitle, block, runs) in zip(axes, panels):
        for (run, label), color, marker in zip(runs, ("#126768", "#a04913"), ("o", "s")):
            part = [r for r in rows if r["run"] == run]
            values = sorted((int(r["actual_Q"]), float(r["value"])) for r in part
                            if r["metric"] == "median_ms")
            if not values:
                raise ValueError(f"Missing completed timing rows for {run}")
            x, y = zip(*values)
            # A boundary sweep can carry a small smoke batch for independence.
            # Do not interpolate across unsampled space from that batch to the edge.
            split = next((i for i in range(1,len(x)) if x[i] > 3*x[i-1]), len(x))
            ax.plot(x[:split], y[:split], marker=marker, ms=3, lw=1.4, color=color, label=label)
            if split < len(x):
                ax.plot(x[split:], y[split:], marker=marker, ms=3, lw=1.4, color=color)
            for r in part:
                if r["metric"] == "status" and r["value"] == "oom":
                    ax.axvline(block*int(r["n"]), ls=":", lw=1.3, color=color)
        ax.set(xscale="log", yscale="log", xlabel="Physical Q rows per forward",
               ylabel="Median decoder forward (ms)")
        ax.set_title(title+"\n"+subtitle, loc="left", fontsize=11)
        ax.grid(True, alpha=.23, which="major")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Uniform full-block cost at a 512-token resident prefix", fontsize=14)
    fig.supxlabel("Separate runs, private KV, full vocabulary logits. Dotted vertical lines: OOM (no latency).",
                  fontsize=9)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def draw_mixed(table, out, *, ragged=False, inlet=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ragged = ragged or inlet
    prefix = "ragged" if ragged else "512"
    with table.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["prefix"] == prefix and r["status"] == "measured"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.7), layout="constrained", sharex="col",
                             gridspec_kw=dict(height_ratios=(1.15, 1)))
    gemma_gpu = "H800-4" if ragged else "H800-0"
    llada_gpu = "H800-0" if inlet else "H800-4"
    for i, (model, title) in enumerate((("llada21", f"LLaDA 2.1 · {llada_gpu}"),
                                        ("gemma", f"DiffusionGemma · {gemma_gpu}"))):
        source = [r for r in rows if r["model"] == model and r["match"] == "strict"]
        labels = {"flashinfer_fa2": "FA2", "sgl_fa3": "FA3", "sglang_triton": "Triton",
                  "optimus_native_ragged_paged": "Optimus"}
        ragged_colors = {"flashinfer_fa2": "#2468a1", "sgl_fa3": "#ca6d3e",
                         "optimus_native_ragged_paged": "#309279"}
        for j, route in enumerate(sorted({r["route"] for r in source})):
            color = (ragged_colors[route.partition("+")[0]] if ragged
                     else ("#2468a1", "#309279", "#ca6d3e", "#923881")[j])
            tag = " + ".join(labels[k] for k in route.partition("@")[0].split("+"))
            broad = "broad" if ragged else "mixed"
            for arm, marker in (("uniform", "o"), (broad, "^"), ("one_big", "x")):
                part = sorted([r for r in source if (r["route"], r["arm"]) == (route, arm)],
                              key=lambda r: int(r["S"]))
                if not part:
                    continue
                xs = [int(r["S"]) for r in part]
                if ragged or arm != "one_big":
                    axes[0,i].plot(xs, [float(r["median_ms"]) for r in part],
                                   linestyle="-" if arm == "uniform" and not ragged else "None", marker=marker,
                                   lw=1, color=color, ms=4, label=tag if arm == "uniform" else None)
                    if arm == "uniform":
                        axes[0,i].vlines(xs, [float(r["median_ms"]) for r in part],
                                         [float(r["p95_ms"]) for r in part], color=color, alpha=.32)
                if arm != "uniform":
                    axes[1,i].scatter(xs, [float(r["over_own_uniform"]) for r in part],
                                      marker=marker, color=color, s=22, linewidths=1.0)
        axes[0,i].set(xscale="log", yscale="log", title=title, ylabel="Median decoder (ms)")
        axes[1,i].set(xscale="log", ylabel="Mixed / own uniform", xlabel="Physical Q per forward")
        axes[1,i].axhline(1, lw=1, color="0.48")
        axes[1,i].axhline(1.10, lw=1, color="0.65", linestyle="--")
        for ax in axes[:,i]:
            ax.grid(True, alpha=.2)
        axes[0,i].legend(frameon=False, loc="upper left", fontsize=8)
        if inlet:
            span = (6144, 8192) if i == 0 else (1536, 2048)
            for ax in axes[:,i]:
                ax.axvspan(*span, color="#e4cc9e", alpha=.42, zorder=0)
    title = ("Full decoder cost on short, unequal resident prefixes" if ragged
             else "Full decoder cost at a 512-token resident prefix")
    fig.suptitle(title, fontsize=14)
    key = "Circle: uniform (bar to P95)   Triangle: broad mix   Cross: one big request   Dashed: 1.10×"
    fig.supxlabel(key + ("   Shaded: measured 2B inlet reference" if inlet else ""), fontsize=9)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def draw_dense(table, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def q_cv(row):
        average = int(row["S"]) / int(row["n"])
        histogram = [tuple(map(int, item.split("x"))) for item in row["Q_hist"].split()]
        return sqrt(sum(count * (q - average)**2 for q, count in histogram) / int(row["n"])) / average

    with table.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["match"] == "strict" and r["status"] == "measured"]
    backends = {"flashinfer_fa2": ("FA2", "#2468a1"), "sgl_fa3": ("FA3", "#b55836"),
                "optimus_native_ragged_paged": ("Optimus", "#368565")}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.2), sharex="col", layout="constrained")
    for col, (model, label) in enumerate((("llada21", "LLaDA 2.1-mini"), ("gemma", "DiffusionGemma"))):
        source = [r for r in rows if r["model"] == model]
        extents = {(r["n"], int(r["S"])) for r in source}
        if len(extents) != 1:
            raise ValueError(f"{label}: dense plot needs one measured anchor")
        (n, total), = extents
        top, bottom = axes[:, col]
        for route, (name, color) in backends.items():
            part = [r for r in source if r["route"].partition("+")[0] == route and r["over_own_uniform"]]
            if not part:
                continue
            x = [q_cv(r) for r in part]
            times = [float(r["median_ms"]) for r in part]
            top.scatter(x, times, label=name, color=color, s=14)
            top.vlines(x, times, [float(r["p95_ms"]) for r in part], colors=color, alpha=.17)
            bottom.scatter(x, [float(r["over_own_uniform"]) for r in part], color=color, s=14, alpha=.78)
        for threshold, style in ((1.0, "-"), (1.05, ":"), (1.10, "--")):
            bottom.axhline(threshold, color="0.52", ls=style, lw=.8)
        top.set(title=f"{label} · {n} requests · {total:,} Q rows", ylabel="Full forward (ms)")
        top.legend(frameon=False)
        bottom.set(xlabel="Coefficient of variation of actual request Q", ylabel="Mixed / own uniform")
        for ax in (top, bottom):
            ax.grid(alpha=.2)
    fig.suptitle("Dense strict mixed-Q comparison on short, unequal resident prefixes", fontsize=14)
    fig.supxlabel("Each marker is one histogram. Upper bars extend to within-shape P95.", fontsize=9)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def draw_attention_path(table, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with table.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["own_uniform_paired_ratio"]]
    routes = {"sglang_triton": ("Direct", "#a74831"),
              "sglang_triton_bucketed": ("Q buckets", "#82723b"),
              "sglang_triton_compact": ("Single-launch tiles", "#166985")}
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.8), layout="constrained", sharex="col", sharey="row")
    for col, (run, title) in enumerate((("p512", "Prefix family P512"), ("p2048", "Prefix family P2048"))):
        axes[0, col].set_title(title, loc="left")
        for row, (scope, label) in enumerate((("attn", "Attention GPU"), ("rebuild", "Build + write + attention"))):
            ax = axes[row, col]
            for backend, (route, color) in routes.items():
                for dist, marker in (("broad", "o"), ("skew", "x")):
                    part = [r for r in rows if (r["run"], r["scope"], r["backend"], r["distribution"]) ==
                            (run, scope, backend, dist)]
                    ax.scatter([int(r["actual_S"]) for r in part],
                               [float(r["own_uniform_paired_ratio"]) for r in part], color=color,
                               marker=marker, s=21, lw=0.7, alpha=.82, label=route if dist == "broad" else None)
            ax.axhline(1, color="#999999", lw=.7)
            ax.axhline(1.10, color="#777777", lw=.9, ls="--")
            ax.set(xscale="log")
            ax.grid(axis="y", alpha=.2)
            if not col:
                ax.set_ylabel(label + "\nMixed / own uniform")
            if row:
                ticks = (512, 1024, 2048, 4096, 6144)
                ax.set_xticks(ticks, [f"{q:,}" for q in ticks])
                ax.set_xlabel("Actual total Q rows")
    axes[0, 1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Gemma full attention · strictly matched on H800-4", fontsize=14)
    fig.supxlabel("Circle: broad mix    Cross: skew    Dashed: 1.10 screening bound", fontsize=9)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def draw_plateau(table, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter, MaxNLocator

    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    panels = (("llada21", "default", "LLaDA 2.1 · Q64 · H800-0", (6144, 8192)),
              ("gemma", "default", "DiffusionGemma · Q512 · H800-4", None),
              ("gemma", "reuse_and_share", "DiffusionGemma · host reuse · H800-4", (1536, 2048)))
    fig, axes = plt.subplots(2, len(panels), figsize=(13.4, 6.5), layout="constrained", sharex="col")
    for col, (model, host, title, inlet) in enumerate(panels):
        axes[0, col].set_title(title, loc="left", fontsize=11)
        for route, label, color, marker in (("flashinfer_fa2", "FA2", "#2468a1", "o"),
                                            ("sgl_fa3", "FA3", "#ba532c", "x")):
            cells = defaultdict(list)
            for row in rows:
                if (row["model"], row["host_path"]) == (model, host) and row["route"].startswith(route):
                    cells[int(row["actual_S"])].append(float(row["forward_ms"]))
            if not cells:
                raise ValueError(f"Missing {model}/{host}/{route} observations")
            xs = sorted(cells)
            for rank, s in enumerate(xs):
                samples = cells[s]
                axes[0, col].scatter([s]*len(samples), samples, color=color, s=18, marker=marker,
                                     alpha=.26, label=label if rank == 0 else None)
                axes[1, col].scatter([s]*len(samples), [s/t for t in samples], color=color,
                                     s=18, marker=marker, alpha=.26)
            medians = [median(cells[s]) for s in xs]
            axes[0, col].plot(xs, medians, color=color, marker=marker, ms=5, lw=1.25)
            axes[1, col].plot(xs, [s/t for s, t in zip(xs, medians)], color=color, marker=marker, ms=5, lw=1.25)
        axes[0, col].legend(frameon=False, loc="upper left")
        axes[1, col].set_xlabel("Actual total Q rows")
        axes[1, col].xaxis.set_major_locator(MaxNLocator(5))
        axes[1, col].xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        for ax in axes[:, col]:
            ax.grid(axis="y", alpha=.25)
        if inlet:
            axes[1, col].axvspan(*inlet, color="#e4cc9e", alpha=.55, zorder=0)
            axes[1, col].text(.97, .05, f"90% entry: {inlet[0]:,}–{inlet[1]:,} Q",
                              transform=axes[1, col].transAxes, ha="right", fontsize=8)
    axes[0, 0].set_ylabel("Full forward · CUDA-event ms")
    axes[1, 0].set_ylabel("Throughput · thousand Q rows/s")
    fig.suptitle("Two-block uniform decoder forward at a 512-token resident prefix", fontsize=15)
    fig.supxlabel("Faint markers are individual timings. Lines connect shape medians. Compute-bound is unconfirmed.",
                  fontsize=9)
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mixed", action="store_true", help="plot the strict decoder-matched CSV schema")
    mode.add_argument("--ragged", action="store_true", help="plot strict matched cases with trace-derived uneven prefixes")
    mode.add_argument("--inlet", action="store_true", help="show strict matched points near the measured 2B inlet")
    mode.add_argument("--dense", action="store_true", help="compare one dense strict histogram sweep per model")
    mode.add_argument("--attention-path", action="store_true", help="plot the three Triton tile routes on both prefix families")
    mode.add_argument("--plateau", action="store_true", help="plot repeated two-block timings and measured Q throughput")
    args = parser.parse_args()
    if args.attention_path:
        draw_attention_path(args.table, args.out)
    elif args.dense:
        draw_dense(args.table, args.out)
    elif args.plateau:
        draw_plateau(args.table, args.out)
    elif args.mixed or args.ragged or args.inlet:
        draw_mixed(args.table, args.out, ragged=args.ragged, inlet=args.inlet)
    else:
        draw(args.table, args.out)
