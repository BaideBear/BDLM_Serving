"""Plot verified fixed-offer files only. Run from any directory."""
import argparse
import json
from pathlib import Path
from math import isclose

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_budget(sources, output):
    """Only compare stock EOS with the same extra-vote rule, never splice cohorts."""
    offers = {}
    for source in sources:
        d = json.loads(source.read_bytes())
        q = d["q"]
        if (q in offers or q not in (32, 64, 128) or d["n"] != 90
                or d["schema"] != f"gemma-q{q}-stock-ibs-agreement-confirm84-v1"):
            raise ValueError(f"Not a distinct, complete stock-EOS confirmation: {source}")
        group = d["cohorts"]["all90"]
        if group["n"] != 90 or group["stock"] != group["observer"]:
            raise ValueError("Incomplete cohort or observer changed stock")
        for a in ("stock", "apply"):
            v = group[a]
            if v["F"] != v["D"] + v["E"] or not isclose(v["decoder_te"], v["N"]/v["Q"]):
                raise ValueError("Unreconciled forward or token accounting")
        offers[q] = group
    qs = sorted(offers)
    if len(qs) < 2:
        raise ValueError("At least two fixed budgets are required")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.6))
    fig.subplots_adjust(left=.085, right=.98, top=.72, bottom=.34, wspace=.38)
    for ax, (key, title, factor) in zip(axes, (("correct", "Correct answers / 90", 1),
                                               ("macro_tpf", "Tokens per forward", 1),
                                               ("decoder_te", "Token efficiency (%)", 100))):
        table = []
        for arm, label, style, color in (("stock", "Stock IBS", "--", "#46576a"),
                                         ("apply", "Two-vote admission", "-", "#007966")):
            ys = [offers[q][arm][key] * factor for q in qs]
            ax.plot(qs, ys, style, c=color, marker="o", label=label)
            table.append([f"{v:g}" if key=="correct" else
                          f"{v:.3f}" if key=="macro_tpf" else f"{v:.2f}" for v in ys])
        ax.set_xticks(qs, [f"Q{q}" for q in qs])
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        t = ax.table(cellText=table, colLabels=[f"Q{q}" for q in qs],
                     rowLabels=["IBS", "+ vote"] if ax is axes[0] else None,
                     cellLoc="center", bbox=[0,-.57,1,.34])
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
    fig.suptitle("DiffusionGemma: fixed decoder budgets on the same 90 requests", fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.92),
               ncol=2, frameon=False)
    fig.text(.5,.035,"Same-device pairs within each offer. IBS stock EOS in both arms. Lines connect independent fixed-budget runs.",
             ha="center", fontsize=9)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot(sources, output):
    fig, axes = plt.subplots(len(sources), 3, figsize=(11, 1.3+2.65*len(sources)), squeeze=False)
    splits = ("original30", "new60", "frozen90")
    for axrow, source in zip(axes, sources):
        doc = json.loads(source.read_bytes())
        baseline = "Paid IBS"
        if doc.get("schema") in {f"gemma-q{q}-stock-ibs-agreement-confirm84-v1" for q in (32, 64, 128)}:
            q = doc["q"]
            assert doc["n"] == 90 and doc["schema"] == f"gemma-q{q}-stock-ibs-agreement-confirm84-v1"
            baseline = "Stock IBS (native close)"
            converted = {}
            for label, group in (("original30", "original30"), ("new60", "new60"), ("frozen90", "all90")):
                r = doc["cohorts"][group]
                assert r["stock"] == r["observer"]
                converted[label] = {"requests": r["n"], **{
                    k: dict(correct=r[k]["correct"], tpf=r[k]["macro_tpf"], te=r[k]["decoder_te"])
                    for k in ("stock", "apply")}}
            doc = dict(model="gemma", fixed_q=q, cohorts=converted)
        model = {"llada":"LLaDA 2.1", "gemma":"DiffusionGemma"}[doc["model"]]
        vals = [doc["cohorts"][s] for s in splits]
        for col, (key, title) in enumerate((("correct","Correct / total"), ("tpf","Tokens per forward"),
                                          ("te","Token efficiency"))):
            ax = axrow[col]
            for name, label, color, style, offset in (("stock",baseline,"#46576a","--",-9),
                                                      ("apply","Repeat agreement","#007966","-",7)):
                def value(v):
                    return 100*v[name][key]/v["requests"] if key=="correct" else v[name][key]*(100 if key=="te" else 1)
                y = [value(v) for v in vals]
                ax.plot(range(3), y, linestyle=style, marker="o", color=color, label=label)
                for i, (v, point) in enumerate(zip(vals, y)):
                    text = f'{v[name][key]}/{v["requests"]}' if key=="correct" else (
                        f"{point:.2f}%" if key=="te" else f"{point:.3f}")
                    ax.annotate(text, (i,point), xytext=(0,offset), textcoords="offset points",
                                va="top" if offset<0 else "bottom", ha="center", color=color, fontsize=9)
            ax.set_xticks(range(3), ["Original 30","Additional 60","All 90"])
            ax.set_xlim(-.32,2.32)
            ax.margins(y=.34)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_title(title)
        axrow[0].set_ylabel(f"{model} Q{doc['fixed_q']}\nAccuracy (%)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper right", frameon=False, ncol=2)
    fig.suptitle("Fixed budget, matched stopping rule", x=.06, ha="left", fontweight="bold")
    fig.text(.065,.035,"Same-device pairs. All 90 includes both cohorts; horizontal categories are not budgets.", fontsize=9)
    fig.tight_layout(rect=(.01,.09,1,.92))
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--by-budget", action="store_true", help="Plot formal stock-EOS runs against fixed Q")
    a = p.parse_args()
    (plot_budget if a.by_budget else plot)(a.inputs, a.out)
