"""Plot each intervention against its own 90-case parent and historical IBS."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(source, label, subtitle, filename):
    root = Path(__file__).resolve().parent
    rows = json.loads((root/source).read_bytes())["cohorts"]["all-0-89"]
    keys = ("strict", "treatment", "IBS")
    assert all(rows[k]["n"] == 90 for k in keys)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.7), layout="constrained")
    for ax, (field, title, scale) in zip(axes, (("correct", "Correct / 90", 1),
                                              ("TPF", "Tokens per forward", 1),
                                              ("TE", "Token efficiency (%)", 100))):
        values = [rows[k][field]*scale for k in keys]
        bars = ax.bar(range(3), values, color=["#4B769D", "#BF6B40", "#747D76"], width=.64)
        ax.set_xticks(range(3), ["Strict", label, "IBS*"])
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_ylim(0, 100 if field == "correct" else max(values)*1.2)
        ax.bar_label(bars, labels=[str(int(v)) if field == "correct" else f"{v:.{3 if field == 'TPF' else 2}f}"
                                   for v in values], padding=3)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(subtitle, fontsize=14, fontweight="bold")
    fig.supxlabel("* Capped Optimus IBS: historical run on the same requests and seeds.", fontsize=9)
    fig.savefig(root/filename, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw("q32-deferred-frozen90.json", "Defer", "DiffusionGemma  |  Fixed Q32, same 90 requests", "q32-frozen90.png")
    draw("q128-retained-frozen90.json", "Retain ID", "DiffusionGemma  |  Retain one rejected ID, fixed Q128",
         "q128-retained-frozen90.png")
