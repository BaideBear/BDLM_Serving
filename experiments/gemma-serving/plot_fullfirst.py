"""Render paired first-block results from the archived compact receipts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    archive = Path(__file__).resolve().parents[2] / "archive/gemma-serving-fifo"
    sizes = [2, 4, 8, 16, 32]
    data = {b: json.loads(p.read_text()) for b in sizes
            if (p := archive / f"fullfirst-bs{b}.json").exists()}
    for b, rec in data.items():
        p = archive / f"fullfirst-answers-bs{b}.json"
        grade = json.loads(p.read_text()) if p.exists() else {}
        for arm in ("old", "first_B"):
            rec[arm]["quality90"] = grade.get(arm, {}).get("quality90", float("nan"))
    with (archive / "figures/matrix.csv").open() as f:
        historical = {(row["method"], int(row["batch_size"])): float(row["tokens_per_second"])
                      for row in csv.DictReader(f) if row["status"] == "measured"
                      and row["method"] in ("native", "optimus")}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (key, title) in zip(axes.flat, [
        ("tokens_s", "Delivered tokens per second"),
        ("tpf", "Mask-to-token updates per batch forward"),
        ("q_per_token", "Actual decoder Q per delivered token"),
        ("quality90", "Correct answers out of 90")]):
        for arm, name, style, color, dy in [
            ("old", "Original Mixed-Q", "o--", "#67645c", -13),
            ("first_B", "First block forward at Q256", "s-", "#087f70", 7)]:
            values = [data[b][arm][key] if b in data else float("nan") for b in sizes]
            ax.plot(range(len(sizes)), values, style, color=color, label=name)
            for i, b in enumerate(sizes):
                if b in data:
                    ax.annotate(format(values[i], ".0f" if key == "quality90" else ".2f"),
                                (i, values[i]), (0, dy), textcoords="offset points",
                                ha="center", fontsize=8, color=color)
        if key == "tokens_s":
            for method, name, line, color in [
                ("native", "SGLang native", ":", "#526da3"),
                ("optimus", "Optimus IBS", "-.", "#ae7722")]:
                ax.plot(range(len(sizes)), [historical.get((method, b), float("nan")) for b in sizes],
                        line, color=color, label=name, linewidth=1.3)
        ax.set(xticks=range(len(sizes)), xticklabels=sizes, xlabel="Maximum active requests", title=title)
        ax.margins(.12, .32)
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(.5, .94))
    fig.suptitle("DiffusionGemma | First-block ablation at 30% time headroom")
    fig.tight_layout(rect=(0, 0, 1, .89))
    fig.savefig(archive / "figures/fullfirst.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
