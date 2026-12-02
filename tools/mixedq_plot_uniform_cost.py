"""Plot measured uniform forward cost, keeping independent H800 runs separate."""
import argparse
import csv
from pathlib import Path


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draw(args.table, args.out)
