"""Plot archived native-only and matched SDAR FIFO receipts; no imputed scores."""
from pathlib import Path
import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BATCHES = (16, 32, 64, 128, 256)
METRICS = (("TPF", "M2T / decoder forward"),
           ("tokens_per_second", "Delivered tokens / second"),
           ("mean_q", "Q / active request / forward"))
METHODS = (("native", "sglang_native", "SGLang native", "o--"),
           ("optimus", "optimus_ibs", "Optimus IBS", "s--"),
           ("mixedq-h10", "mixedq", "Mixed-Q 10%", "D-"))


def comparison(root):
    rows = []
    for prefix, method, label, style in METHODS:
        for bs in BATCHES:
            path = root / f"{prefix}-bs{bs}.json"
            row = dict(method=method, batch=bs, status="missing")
            if path.exists():
                r = json.loads(path.read_bytes())
                if r["method"] != method or r["batch"] != bs:
                    raise ValueError(f"receipt identity mismatch: {path}")
                if r.get("status") == "oom":
                    if not r.get("run_log_sha256"):
                        raise ValueError(f"missing OOM evidence: {path}")
                    row["status"] = "oom"
                else:
                    if r["measured_requests"] != 2048 or min(r["F"], r["wall_seconds"], r["request_participations"]) <= 0:
                        raise ValueError(f"incomplete FIFO measurement: {path}")
                    for (key, _), value in zip(METRICS, (r["M2T"]/r["F"], r["delivered"]/r["wall_seconds"],
                                                          r["Q"]/r["request_participations"])):
                        if not math.isfinite(value) or value < 0 or not math.isclose(value, r[key]):
                            raise ValueError(f"invalid {key}: {path}")
                        row[key] = r[key]
                    row["status"] = "measured"
            rows.append(row)
    with (root/"comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "batch", "status", *(k for k, _ in METRICS)],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    fig.suptitle("SDAR B32 | Matched FIFO workload, 2,048 timed requests per point")
    for ax, (key, title) in zip(axes, METRICS):
        for _, method, label, style in METHODS:
            cells = [r for r in rows if r["method"] == method]
            values = [r.get(key, math.nan) for r in cells]
            if not any(map(math.isfinite, values)):
                continue
            line, = ax.plot(range(len(cells)), values, style, label=label)
            for x, value in enumerate(values):
                if math.isfinite(value):
                    offset = {"sglang_native": 6, "optimus_ibs": -13, "mixedq": 10}[method]
                    ax.annotate(f"{value:.2f}", (x, value), (0, offset), textcoords="offset points",
                                ha="center", fontsize=8, color=line.get_color())
        ax.set(xticks=range(len(BATCHES)), xticklabels=BATCHES, title=title, xlabel="Maximum active requests")
        ax.set_xlim(-.4, len(BATCHES)-.6)
        ax.set_ylim(0, ax.get_ylim()[1]*1.15)
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(root/"comparison.png", dpi=160)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2] / "archive/sdar-serving-fifo"
    batches = BATCHES
    data = [json.loads((root / f"native-bs{b}.json").read_text()) for b in batches]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), layout="constrained")
    fig.suptitle("SDAR B32 | Native SGLang, one H800, 2,048 measured requests")
    for ax, (key, label) in zip(axes, METRICS):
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
    comparison(root)


if __name__ == "__main__":
    main()
