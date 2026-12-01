"""Export sealed S-only cohorts without copying raw requests; plot from CSV."""
import argparse
import csv
import json
from pathlib import Path
import sys

P = ("0", "1/8", "1/4", "3/8")
COLS = "model,q,method,p,cohort,n,correct,macro_TPF,pooled_TE".split(",")
HOME = Path(__file__).resolve().parents[1]
BASELINES = HOME/"experiments/t2t/serving_slots/controls/coverage-profile-search/fixed-share-comparison.csv"


def compact(data):
    if data["schema"] != "ordered-fixed-p-evidence-v1" or data["selection_arms"] != ["S"]:
        raise ValueError("Expected frozen S-only evidence")
    writer = csv.DictWriter(sys.stdout, fieldnames=COLS, lineterminator="\n")
    writer.writeheader()
    for p in P:
        for q, cohorts in sorted(data["grid"][p].items(), key=lambda x: int(x[0])):
            for k, v in cohorts.items():
                if k in ("all90", "original30", "new60"):
                    writer.writerow(dict(model=data["model"], q=q, method="S", p=p, cohort=k,
                                         n=v["cases"], correct=v["correct"], macro_TPF=v["macro_TPF"],
                                         pooled_TE=v["pooled_TE"]))


def report(table, png, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with table.open() as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if r["cohort"] == "all90"]
    model, = {r["model"] for r in rows}
    offers = sorted({int(r["q"]) for r in rows})
    if len(rows) != 12 or len(offers) != 3 or not all(int(r["n"]) == 90 for r in rows):
        raise ValueError("Not a complete small-budget grid")
    with BASELINES.open() as f:
        bases = [r for r in csv.DictReader(f) if r["model"] == model and r["cohort"] == "frozen90"]
    ibs = {int(r["q_offer"]): r for r in bases if r["method"] == "IBS capped"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 7.2))
    styles = ("#8a8f98", "#178966", "#1767aa", "#b25c19")
    for ax, (field,bfield,title,scale) in zip(axes, (
        ("correct","correct","Correct out of 90",1),
        ("macro_TPF","macro_TPF","Tokens per forward",1),
        ("pooled_TE","token_efficiency","Token efficiency (%)",100),
    )):
        for p, color in zip(P, styles):
            d = {int(r["q"]):r for r in rows if r["p"] == p}
            series = [float(d[q][field])*scale for q in offers]
            chosen = p == selected
            ax.plot(range(3), series, marker="o", lw=2.5 if chosen else 1.3,
                    color=color, label=f"p={p}"+(" (selected)" if chosen else ""),
                    alpha=1 if chosen else .85)
        ax.plot(range(3), [float(ibs[q][bfield])*scale for q in offers], ls="--", marker="s",
                lw=1.6, color="#2f3338", label="Optimus IBS capped")
        ax.set(xticks=range(3), xticklabels=offers, title=title, xlabel="Fixed decoder Q")
        ax.margins(x=.12,y=.19)
        ax.grid(axis="y",alpha=.22)
        ax.spines[["right","top"]].set_visible(False)
    name = "DiffusionGemma" if model == "gemma" else "LLaDA 2.1"
    fig.suptitle(f"{name}  |  No early opening, frozen 90", weight="bold")
    fig.subplots_adjust(left=.07,right=.98,top=.88,bottom=.53,wspace=.30)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.5,.46),ncol=5,frameon=False)
    def cell(r, candidate):
        te = float(r["pooled_TE" if candidate else "token_efficiency"])*100
        return f"{r['correct']}/90  |  {float(r['macro_TPF']):.3f}  |  {te:.2f}%"
    grid = {(r["p"],int(r["q"])):r for r in rows}
    table = [[f"S   p={p}" + ("  *" if selected==p else ""), *[cell(grid[p,q],True) for q in offers]]
             for p in P]
    table.append(["IBS capped", *[cell(ibs[q],False) for q in offers]])
    tax = fig.add_axes([.07,.135,.91,.235])
    tax.set_axis_off()
    t = tax.table(cellText=table,colLabels=["Accuracy | TPF | TE",*[f"Q{q}" for q in offers]],
                  loc="center",cellLoc="center",bbox=[0,0,1,1])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    for (i,j), c in t.get_celld().items():
        c.set_edgecolor("#d4d7d9")
        c.set_linewidth(.5)
        if i == 0 or i==P.index(selected)+1:
            c.set_facecolor("#eef1f2")
            c.set_text_props(weight="bold")
    higher = []
    for method in ("Native", "Flow W1", "Flow W2"):
        r, = [r for r in bases if r["method"]==method]
        higher.append(f"{method} Q{r['q_offer']}:  {cell(r,False)}")
    fig.text(.525,.064,"     ".join(higher),ha="center",fontsize=9)
    fig.text(.525,.031,"Full-block references use their own budgets, not the smaller offers on the x-axis.",
             ha="center",fontsize=9,color="#505458")
    fig.savefig(png,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    c = sub.add_parser("compact")
    c.add_argument("evidence",type=Path)
    p = sub.add_parser("plot")
    p.add_argument("table",type=Path)
    p.add_argument("png",type=Path)
    p.add_argument("--selected",required=True,choices=P)
    a = ap.parse_args()
    if a.action == "compact":
        compact(json.loads(a.evidence.read_bytes()))
    else:
        report(a.table,a.png,a.selected)
