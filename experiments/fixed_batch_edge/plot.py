"""Plot complete, matched frozen-queue receipts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


base = Path(__file__).resolve().parent
batches = [16, 32, 64, 128, 256]
points = {}
for r in csv.DictReader((base/"comparison.csv").open()):
    points[r["experiment"], r["arm"], int(r["batch"])] = [
        float(r[k]) for k in ("TPF", "delivered_token_per_s", "Q_per_forward")]
source = base.parents[1]/"docs/mixedq/serving-speed-matrix.jsonl"
for line in source.open():
    r = json.loads(line)
    if r["method"] == "flowblock":
        points["flowblock", "", r["batch"]] = (
            [r["tpf"], r["output_tokens_per_s"],
             r["native_packed_projected_q_rows"] / r["native_decoder_forwards"]]
            if r["status"] == "complete" else [None] * 3)
    elif r["method"] in ("optimus", "native-llada"):
        points[r["method"], "", r["batch"]] = [
            r["tpf"], r["output_tokens_per_s"],
            (r["actual_q"]/r["decoder_forwards"] if r.get("actual_q") else None)]

curves = [
    ("fixed-batch-edge-r2", "control", "Mixed-Q: new baseline", "-", "o", "#007c75"),
    ("fixed-batch-edge-r2", "include-zero", "Mixed-Q: +10% time allowance", "-", "^", "#c05217"),
    ("optimus", "", "Optimus IBS + T2T", "--", "D", "#294a9a"),
    ("native-llada", "", "SGLang native", "--", "v", "#944677"),
    ("flowblock", "", "FlowBlock W2 (static)", "--", "s", "#59616c")]
with (base/"comparison-five-methods.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "concurrency", "TPF", "delivered_token_per_s",
                     "actual_Q_per_forward", "status"])
    for tag, arm, label, *_ in curves:
        for n in batches:
            writer.writerow([label, n, *points[tag, arm, n],
                             "warmup OOM" if tag == "flowblock" and n == 256 else "complete"])
fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
fig.subplots_adjust(left=.058, right=.985, top=.68, bottom=.21, wspace=.26)
fig.text(.058, .91, "LLaDA 2.1-mini | Serving at five concurrency limits", fontsize=20, weight="bold")
fig.text(.058, .855, "H800  |  2,048 measured requests per completed run, warmup excluded  |  Equal request limits, not equal actual Q", fontsize=11)
for i, (ax, title) in enumerate(zip(axes, ["TPF (MASK-to-token / forward)", "Delivered tokens / second", "Actual decoder Q / forward"])):
    ax.set_title(title, loc="left", fontsize=12)
    for tag, arm, label, ls, marker, color in curves:
        ax.plot(range(5), [points[tag, arm, n][i] for n in batches], ls=ls, marker=marker,
                label=label, color=color, lw=1.8, ms=5)
    ax.set_xticks(range(5), batches)
    ax.set_xlabel("Max active requests")
    if i == 2:
        ax.set_yscale("log", base=2)
        ticks = [128, 256, 512, 1024, 2048, 4096, 8192]
        ax.set_yticks(ticks, [f"{x:,}" for x in ticks])
    else:
        ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(.052,.775),
           ncol=5, fontsize=10, frameon=False)
fig.text(.058, .080, "FlowBlock W2 uses static batches: Q includes padding; concurrency 256 ran out of memory during warmup. SGLang native reports throughput only.", fontsize=9)
fig.text(.058, .038, "+10% is headroom on predicted round time, not on Q. Zero predicted token gain is allowed. The Q panel uses a log scale.", fontsize=9)
fig.savefig(base/"comparison.png", dpi=160)
