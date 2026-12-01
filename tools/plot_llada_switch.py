"""Plot the four measured switch arms and two historical cap-512 references."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def render(summary, reference, output):
    arms = summary["sections"]["full90"]["arms"]
    assert summary["schema"] == "llada-switch-summary-v1" and all(
        arms[k]["questions"] == 90 for k in ("fixed16", "fixed32", "blind", "debt"))
    rows = [(label, arms[k]["correct"], arms[k]["macro_TPF"], arms[k]["TE"] * 100)
            for k, label in (("fixed16", "Fixed Q16"), ("fixed32", "Fixed Q32"),
                             ("blind", "Blind switch"), ("debt", "Debt switch"))]
    for name, label in (("native", "Native Q32"), ("flow_w2", "FlowBlock W2")):
        r = reference[name]
        assert r["completed"] == 90
        rows.append((label, r["correct"], r["request_mean_tpf"], 100 * r["N"] / r["Q"]))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
    colors = ["#697981", "#697981", "#33778A", "#1D6545", "#9C8A70", "#9C8A70"]
    for i, (ax, title, fmt) in enumerate(zip(axes, ("Correct / 90", "Mean request TPF",
                                                       "Token efficiency (%)"), (".0f", ".2f", ".2f")), 1):
        vals = [r[i] for r in rows]
        ax.barh(range(6), vals, color=colors, height=.55)
        for j, v in enumerate(vals):
            ax.annotate(format(v, fmt), (v, j), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9)
        ax.axhline(3.5, ls="--", lw=.8, color="#667078")
        ax.set(title=title, xlim=(0, 90 if i == 1 else max(vals) * 1.2))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(6), [r[0] for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle("LLaDA 2.1: fixed and tail-switch paths (H800); historical references below line (A800)")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "reference", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    render(json.loads(args.summary.read_bytes()), json.loads(args.reference.read_bytes()), args.output)
