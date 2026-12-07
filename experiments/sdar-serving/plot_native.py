"""Plot only audited SDAR native FIFO receipts; terminal OOM has no y value."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[2] / "archive/sdar-serving-fifo"
    batches = (16, 32, 64, 128, 256)
    data = [json.loads((root / f"native-bs{b}.json").read_text()) for b in batches]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), layout="constrained")
    fig.suptitle("SDAR B32 | Native SGLang, one H800, 2,048 measured requests")
    for ax, (key, label) in zip(axes, (("TPF", "M2T / decoder forward"),
                                      ("tokens_per_second", "Delivered tokens / second"),
                                      ("mean_q", "Q / active request / forward"))):
        values = [float("nan") if r.get("status") == "oom" else r[key] for r in data]
        ax.plot(range(len(batches)), values, "-o", color="#146a83")
        ax.set(xticks=range(len(batches)), xticklabels=batches, xlabel="Max active requests",
               title=label, xlim=(-0.35, 4.4), ylim=(0, max(x for x in values if x == x) * 1.22))
        ax.grid(axis="y", alpha=.2)
        for i, r in enumerate(data):
            if r.get("status") == "oom":
                ax.text(i, .54, "OOM", transform=ax.get_xaxis_transform(),
                        ha="center", color="#a04024")
            else:
                ax.annotate(f"{r[key]:.2f}", (i, r[key]), xytext=(0, 6),
                            textcoords="offset points", ha="center", fontsize=8)
    fig.savefig(root / "native.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
