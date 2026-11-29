"""Plot only complete 90-case grids with historical single-budget references."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "experiments/t2t/serving_slots/controls"
GRID = CONTROL / "coverage-profile-search"
PANELS = [
    ("llada21", 4, "llada-q4", "MASK threshold"), ("llada21", 8, "llada-q8", "MASK threshold"),
    ("llada21", 16, "llada-q16", "MASK threshold"), ("llada21", 32, "llada-q32", "MASK threshold"),
    ("llada21", 64, "llada-q64", "Open threshold"),
    ("gemma", 32, "gemma-q32", "Warm prefix"), ("gemma", 64, "gemma-q64", "Warm prefix"),
    ("gemma", 128, "gemma-q128", "Warm prefix"), ("gemma", 256, "gemma-q256", "Paired equivalence"),
    ("gemma", 512, "gemma-q512", "Open threshold"),
]


def load_panels():
    with (CONTROL / "quality-first-shortlist/numbers.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["cohort"] == "frozen90"]
    panels = []
    for model, q, stem, title in PANELS:
        path = GRID / (stem + ".json")
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        group = result["cohorts"]["all90"]
        if result.get("kind") == "paired_equivalence":
            assert q == 256 and result["exact_same_device"] == 90
            rows = []
            for k, label in (("fit", "Public full block"), ("native", "Same-card native"), ("historical", "Historical native")):
                r = group[k]
                assert r["cases"] == 90
                rows.append((label, None if k == "historical" else False, r["correct"],
                             r["macro_TPF"], r["pooled_decoder_TE"]))
            for r in refs:
                if r["model"] == model and r["role"] in ("ibs", "flow") and int(r["q"]) == q:
                    rows.append((r["label"], None, int(r["correct"]), float(r["macro_TPF"]), float(r["TE"])))
            panels.append(("DiffusionGemma   Q256", title, rows))
            continue
        variants = [k for k, r in group.items() if isinstance(r, dict) and k != "native_q256"]
        assert len(variants) == 3 and result["winner"] in variants
        if "/" in variants[0]:
            from fractions import Fraction
            variants.sort(key=Fraction)
        else:
            variants.sort(key=float)
        rows = []
        for arm in variants:
            r = group[arm]
            assert r.get("n", group.get("pairs")) == 90
            num = arm if "/" in arm else f"{float(arm)/(100 if float(arm)>1 else 1):.2f}"
            rows.append((num, arm == result["winner"], r["correct"], r["macro_TPF"], r["pooled_TE"]))
        for name, role in (("IBS", "ibs"), ("Flow W2", "flow"), ("Native", "native")):
            matches = [r for r in refs if r["model"] == model and r["role"] == role
                       and (role == "native" or int(r["q"]) == q)]
            for r in matches:
                label = r["label"] if role == "flow" else name + (f" Q{r['q']}" if role == "native" else "")
                if role == "ibs" and q == (64 if model == "llada21" else 512):
                    label += " (nominal)"
                rows.append((label, None, int(r["correct"]), float(r["macro_TPF"]), float(r["TE"])))
        panels.append((f"{'LLaDA 2.1' if model=='llada21' else 'DiffusionGemma'}   Q{q}", title, rows))
    return panels


def main():
    panels = load_panels()
    fig, axes = plt.subplots(len(panels), 3, figsize=(10.5, 2.1*len(panels)+1.0),
                             squeeze=False, layout="constrained")
    colors = {True: "#16715c", False: "#5089b3", None: "#7a7e86"}
    for axisrow, (title, factor, rows) in zip(axes, panels):
        for col, (ax, metric) in enumerate(zip(axisrow, ("Correct / 90", "Macro TPF", "Token efficiency"))):
            vals = [x[col+2]*(100 if col == 2 else 1) for x in rows]
            spread = max(max(vals)-min(vals), max(vals)*0.12, 1)
            for i, ((label, selected, *_), val) in enumerate(zip(rows, vals)):
                ax.scatter(val, i, color=colors[selected], s=31 if selected else 21,
                           marker="D" if selected else ("|" if selected is None else "o"), zorder=3)
                ax.annotate(f"{val:.0f}" if col == 0 else (f"{val:.2f}%" if col == 2 else f"{val:.3f}"),
                            (val, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
            ax.set(xlim=(min(vals)-spread*.1, max(vals)+spread*.53), ylim=(len(rows)-.6,-.6))
            ax.set_yticks(range(len(rows)), [x[0] for x in rows] if col == 0 else [])
            ax.axhline(next(i for i, r in enumerate(rows) if r[1] is None)-.5,
                       color="#a7aeb4", lw=.7, ls="--")
            ax.grid(axis="x", color="#edeeef"); ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=8)
            ax.set_title(f"{title}  |  {factor}" if col==0 else metric, loc="left", fontsize=10)
            if col==0:
                ax.set_xlabel(metric, fontsize=8)
    fig.suptitle("Fixed-budget local search and Q256 equivalence  |  90 paired cases per arm\n"
                 "Diamond: quality-first choice. Below dashed line: historical references.",
                 fontsize=12)
    fig.savefig(GRID / "paired-grids.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_large_request(data, output):
    """Do not join the independently implemented small tiers to these endpoints."""
    tiers = json.loads(Path(data).read_text())["tiers"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.8), layout="constrained")
    for ax, (key, title, fmt, scale) in zip(axes, (
            ("correct", "Correct / 90", ".0f", 1), ("macro_TPF", "Macro TPF", ".3f", 1),
            ("pooled_TE", "Token efficiency (%)", ".2f", 100))):
        for i, q in enumerate(("32", "64")):
            a = tiers[q]["all90"]["arms"]
            for arm, dx, col, shape in (
                    ("actual", -.15, "#176e72", "o"), ("flow", .15, "#8c5328", "s")):
                y = a[arm][key]*scale
                ax.scatter(i+dx, y, marker=shape, color=col, s=45, zorder=4,
                           label=("Shared request" if arm == "actual" else "Flow reference") if i == 0 else None)
                ax.annotate(format(y, fmt), (i+dx, y), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=9, color=col)
        native = tiers["32"]["all90"]["arms"]["native"][key]*scale
        ax.axhline(native, ls="--", lw=1.25, color="#666b74", label="Default native Q32")
        ax.annotate(f"Native {native:{fmt}}", (.98, native), xycoords=("axes fraction","data"),
                    xytext=(0, -10), textcoords="offset points", ha="right", color="#545861", fontsize=8)
        ax.set(xticks=(0,1), xticklabels=("Q32","Q64"), xlim=(-.45,1.45), title=title)
        ax.margins(y=.23)
        ax.grid(axis="y", lw=.6, alpha=.23); ax.spines[["top","right"]].set_visible(False)
    axes[0].set_xlabel("Fixed request budget")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("LLaDA 2.1  |  One request executor vs historical same-task references\n"
                 "90 tasks per point; Flow = W1 at Q32 and compact W2 at Q64", fontsize=12)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def plot_fixed_shares(files, output):
    """Compare static ratios within one model; inputs can also be joined zero grids."""
    from fractions import Fraction
    grids, models = [], set()
    for path in files:
        data = json.loads(Path(path).read_text())
        if "tiers" not in data:
            if "verified_sha256" not in data or "closing_enabled" not in data:
                raise ValueError("Expected a sealed static-dose grid")
            models.add("gemma")
            grids.append(data)
            continue
        models.add(data["model"])
        for q,v in data["tiers"].items():
            arms = v["cohorts"]["all90"]["arms"]
            if not all(a["n"] == 90 for a in arms.values()) or "0" not in arms:
                raise ValueError("Expected a complete zero-inclusive static dose grid")
            grids.append(dict(q=int(q),order=list(arms),cohorts={"all90":dict(arms,pairs=90)}))
    if len(models) != 1 or not models <= {"gemma","llada21"}:
        raise ValueError("Give fixed-share grids for exactly one model")
    model, = models
    block = 256 if model=="gemma" else 32
    points = {}
    for g in grids:
        q = g["q"]
        scores = g["cohorts"]["all90"]
        if scores["pairs"] != 90:
            raise ValueError("One sealed 90-case grid per point required")
        current = {a:scores[a] for a in g["order"]}
        if q in points and ("0" not in current or points[q].get("0") != current["0"]):
            raise ValueError("Overlapping grids must share the same zero control")
        table = points.setdefault(q,{})
        for a,v in current.items():
            if a in table and table[a] != v:
                raise ValueError(f"Inconsistent control at Q{q}, ratio {a}")
            table[a] = v
    qs = sorted(points)
    arms = sorted(set().union(*(p.keys() for p in points.values())),key=Fraction)
    with (CONTROL/"quality-first-shortlist/numbers.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["cohort"]=="frozen90" and r["model"]==model]
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(1,3,figsize=(12.8,5.1))
    fig.subplots_adjust(left=.075,right=.985,bottom=.34,top=.82,wspace=.38)
    keys = (("correct","Correct / 90",1,".0f"),("macro_TPF","Macro TPF",1,".3f"),
            ("pooled_TE","Token efficiency (%)",100,".2f"))
    for ax,(key,label,scale,fmt) in zip(axes,keys):
        cells, row_names, row_colors = [], [], []
        def series(name, values, color, style, marker):
            ax.plot(qs,values,linestyle=style,marker=marker,color=color,lw=1.6,ms=4,label=name)
            cells.append([format(v,fmt) if v is not None else "-" for v in values])
            row_names.append(name)
            row_colors.append(color)
        for n,a in enumerate(arms):
            series(a,[points[q][a][key]*scale if a in points[q] else None for q in qs],colors[n],"-","o")
        for role,name,color in (("ibs","IBS","#5a5962"),("native",f"Native Q{block}","#997229")):
            values = []
            for q in qs:
                r, = [x for x in refs if x["role"]==role and (role=="native" or int(x["q"])==q)]
                if int(r["n"]) != 90:
                    raise ValueError("Reference not frozen90")
                values.append(float(r["TE" if key=="pooled_TE" else key])*scale)
            series(name,values,color,"--","s" if role=="ibs" else None)
        ax.set(xscale="log",xticks=qs,xticklabels=[str(q) for q in qs],xlabel="Fixed Q budget",title=label)
        ax.minorticks_off(); ax.grid(axis="y",alpha=.22); ax.spines[["top","right"]].set_visible(False)
        table = ax.table(cellText=cells,rowLabels=row_names,colLabels=[f"Q{q}" for q in qs],
                         bbox=[.11,-.65,.89,.45],cellLoc="right")
        table.auto_set_font_size(False);table.set_fontsize(8)
        for (i,j),cell in table.get_celld().items():
            cell.set_edgecolor("#dddddd");cell.set_linewidth(.4)
            if i>0 and j==-1:
                cell.get_text().set_color(row_colors[i-1])
    name = "DiffusionGemma" if model=="gemma" else "LLaDA 2.1"
    fig.suptitle(f"{name}: fixed optional prefix share after mandatory KV writes",fontsize=14,y=.96)
    fig.text(.5,.89,"90 tasks per point. Within each Q, only the fraction changes. Dashed lines: historical references.",
             ha="center",fontsize=9)
    fig.savefig(output,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def plot_feedback90(files, output):
    with (CONTROL/"quality-first-shortlist/numbers.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["cohort"] == "frozen90"]
    panels = []
    for path in files:
        for q, groups in json.loads(Path(path).read_text())["tiers"].items():
            arms = groups["all90"]["arms"]
            gemma = "carry" in arms
            model = "gemma" if gemma else "llada21"
            name = "DiffusionGemma" if gemma else "LLaDA 2.1"
            current, control = ("carry","eighth" if "eighth" in arms else "quarter") if gemma else ("feedback","zero")
            rows = [(f"{'Carry' if gemma else 'Strict'} feedback", arms[current], "#146e75", "o"),
                    ({"eighth":"Fixed 1/8","quarter":"Fixed 1/4","zero":"Zero optional"}[control],
                     arms[control], "#526b98", "s")]
            for role,label in (("ibs","IBS"),("native","Default native"),("flow","Flow")):
                for r in refs:
                    if r["model"] == model and r["role"] == role and (r["q"] == q or role == "native"):
                        v = {"n":int(r["n"]),"correct":int(r["correct"]),"macro_TPF":float(r["macro_TPF"]),
                             "pooled_TE":float(r["TE"])}
                        rows.append((label+f" Q{r['q']}",v,"#777777","|"))
            if not all(v["n"] == 90 for _,v,_,_ in rows):
                raise ValueError("This chart requires a complete frozen90 for every point")
            panels.append((name,int(q),rows))
    fig,axes = plt.subplots(len(panels),3,figsize=(10,2.25*len(panels)+.6),
                            squeeze=False,layout="constrained")
    for row,(name,q,points) in zip(axes,panels):
        for ax,(key,scale,fmt,label) in zip(row,(("correct",1,".0f","Correct / 90"),
                ("macro_TPF",1,".3f","Macro TPF"),("pooled_TE",100,".2f","Token efficiency (%)"))):
            vals = [v[key]*scale for _,v,_,_ in points]
            delta = max(max(vals)-min(vals),max(vals)*.15,1)
            for i,((_,v,color,marker),y) in enumerate(zip(points,vals)):
                ax.scatter(y,i,color=color,marker=marker,s=42,zorder=3)
                ax.annotate(format(y,fmt),(y,i),xytext=(5,0),textcoords="offset points",va="center",fontsize=9)
            ax.axhline(1.5,ls="--",lw=.7,color="#b4b4b4")
            ax.set(xlim=(min(vals)-delta*.12,max(vals)+delta*.5),ylim=(len(points)-.65,-.65))
            ax.set_yticks(range(len(points)),[x[0] for x in points] if key=="correct" else [])
            ax.set_title(f"{name} Q{q}   |   {label}" if key=="correct" else label,loc="left",fontsize=10)
            ax.grid(axis="x",alpha=.22); ax.spines[:].set_visible(False); ax.tick_params(length=0,labelsize=8)
    fig.suptitle("Fixed budgets: measured feedback vs matched control and historical references\n"
                 "90 frozen tasks per point; different feedback lifetime in the two model trials",
                 fontsize=12)
    fig.savefig(output,dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large-request", nargs=2, metavar=("COMPACT_JSON","FIGURE"))
    parser.add_argument("--feedback90", nargs="+", metavar="COMPACT_JSON")
    parser.add_argument("--fixed-shares", nargs="+", metavar="DOSE_GRID_JSON")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fixed_shares:
        if not args.output or args.feedback90 or args.large_request:
            parser.error("--fixed-shares requires --output and no other chart mode")
        plot_fixed_shares(args.fixed_shares,args.output)
    elif args.feedback90:
        if not args.output or args.large_request:
            parser.error("--feedback90 requires --output and is independent of --large-request")
        plot_feedback90(args.feedback90,args.output)
    elif args.large_request:
        plot_large_request(*args.large_request)
    else:
        main()
