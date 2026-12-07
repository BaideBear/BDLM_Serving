"""Report end-to-end FIFO metrics separately from Optimus decoder occupancy."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path


BATCHES = (16, 32, 64, 128, 256)
METHODS = {"sglang_native": ("SGLang native", "o--", "#526273"),
           "optimus_ibs": ("Optimus IBS", "^--", "#245da1"),
           "mixedq": ("Mixed-Q +10%", "D-", "#ad461d")}


def breakdown(runtime, receipts):
    out = []
    for r in receipts:
        if r["method"] != "optimus_ibs":
            continue
        raw = (runtime/r["run"]/"optimus.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["result_sha256"]:
            raise ValueError("source differs from audited run")
        p = json.loads(raw)["phase"]
        groups = {}
        for w in p["waves"]:
            stage = "unsubmitted" if w["work_remaining_after"] > 0 else "all_submitted"
            kind = "prefill_and_decode" if w["is_prefill"] else "decode"
            s = groups.setdefault((stage, kind), Counter())
            s.update(F=1, M2T=w["m2t"], Q=w["q"], participations=w["active"],
                     full=int(w["active"] == r["batch"]))
        for k in ("F", "M2T", "Q", "participations"):
            expected = r["request_participations" if k == "participations" else k]
            if sum(s[k] for s in groups.values()) != expected:
                raise ValueError(f"{k} is not conserved across windows")
        for (stage, kind), s in sorted(groups.items()):
            out.append(dict(batch=r["batch"], stage=stage, kind=kind, **s))
    return out


def plot(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    whole = [json.loads(l) for l in (root/"verified.jsonl").read_text().splitlines()]
    rows = {(r["method"], r["batch"]): r for r in whole}
    if len(rows) != len(whole):
        raise ValueError("duplicate measurement")
    for r in whole:
        if not (r["measured_requests"] == 2048 and
                isclose(r["M2T"]/r["F"], r["TPF"]) and
                isclose(r["delivered"]/r["wall_seconds"], r["tokens_per_second"]) and
                isclose(r["Q"]/r["F"], r["q_per_forward"])):
            raise ValueError("inconsistent metrics")
    partitions = json.loads((root/"optimus-windows.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(top=.84, bottom=.12, hspace=.42, wspace=.23)
    fig.suptitle("SDAR B32  |  Serving performance by maximum active requests", x=.07, ha="left", fontsize=17)
    for ax, metric, title in zip(axes.flat, ("TPF", "tokens_per_second", "q_per_forward"),
                                ("Whole-run M2T / decoder forward", "Delivered tokens / wall second",
                                 "Actual decoder Q / forward")):
        for method, (label, marker, color) in METHODS.items():
            values = [rows.get((method, n), {}).get(metric, float("nan")) for n in BATCHES]
            if not any(v == v for v in values):
                continue
            ax.plot(range(5), values, marker, color=color, label=label)
            for i,v in enumerate(values):
                if v == v:
                    shift = -11 if method == "sglang_native" and metric != "tokens_per_second" else 7
                    ax.annotate(f"{v:,.1f}", (i,v), xytext=(0,shift), textcoords="offset points",
                                ha="center", fontsize=8, color=color)
        ax.set_title(title, loc="left", fontsize=12)
        ax.margins(y=.2)
    ax = axes.flat[3]
    steady = {s["batch"]: s for s in partitions if (s["stage"],s["kind"]) == ("unsubmitted","decode")}
    for i, (field, label, color) in enumerate((("TPF", "Whole run", "#526273"),
                                               ("steady", "Pure decode, requests still waiting to submit", "#08735f"))):
        vals = [rows["optimus_ibs", n]["TPF"] if field=="TPF" else steady[n]["M2T"]/steady[n]["F"] for n in BATCHES]
        ax.plot(range(5), vals, ("o--","s-")[i], label=label, color=color)
        for j,v in enumerate(vals):
            offset = ((17, -3) if j == 0 else (0, -12)) if not i else (0, 7)
            ax.annotate(f"{v:.1f}", (j,v), xytext=offset, textcoords="offset points",
                        ha="center", fontsize=8, color=color)
    ax.set_title("Optimus IBS: TPF by measurement window", loc="left", fontsize=12)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for a in axes.flat:
        a.spines[["top","right"]].set_visible(False)
        a.set_xticks(range(5), BATCHES)
        a.set_xlim(-.22,4.22)
        a.set_ylim(bottom=0)
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.grid(axis="y", alpha=.2)
        a.set_xlabel("Maximum active requests")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.06,.94),
               frameon=False, ncol=3)
    fig.text(.07,.025,"256 warmup + 2,048 measured requests per run. Missing and OOM are not plotted; see the run table.")
    fig.savefig(root/"comparison.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--runtime", type=Path, help="Print per-window aggregates on the cluster instead of plotting")
    args = cli.parse_args()
    if args.runtime:
        receipts = [json.loads(l) for l in (args.archive/"verified.jsonl").read_text().splitlines()]
        print(json.dumps(breakdown(args.runtime, receipts), indent=2, sort_keys=True))
    else:
        plot(args.archive)
