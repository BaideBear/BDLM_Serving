"""Plot historical frozen90 parent results; connect only the sparse family."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "experiments/t2t/serving_slots/controls"
S = C / "coverage-profile-search"
OUT = S / "strong-parents"
Q = (4, 8, 16, 32, 64)


def load(p):
    return json.loads(p.read_bytes())


def values(r):
    return int(r["correct"]), float(r["macro_TPF"]), 100 * float(r["pooled_TE"])


def collect():
    sparse = load(S / "ordinary-fixed90.json")["llada21"]["tiers"]
    w1 = load(S / "llada-q32.json")
    dense = load(C / "fixed-step-endpoints/llada-q64.json")["llada_q64"]["all90"]
    series = {"Strong parent": {q: values(sparse[str(q)]["all90"]) for q in Q[:3]},
              "Later r=0": {}, "IBS capped": {}, "IBS nominal": {}, "Native": {}, "FlowBlock": {}}
    series["Strong parent"].update({32: values(w1["cohorts"]["all90"][w1["winner"]]), 64: values(dense)})
    for file in ("llada-q4-q8-fixed90.json", "llada-q16-fixed-shares.json"):
        for q, t in load(S / file)["tiers"].items():
            series["Later r=0"][int(q)] = values(t["cohorts"]["all90"]["arms"]["0"])
    with (C / "quality-first-shortlist/numbers.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["model"], r["cohort"]) != ("llada21", "frozen90") or r["role"] not in ("ibs","native","flow"):
                continue
            assert int(r["n"]) == 90
            assert hashlib.sha256((ROOT / r["source"]).read_bytes()).hexdigest() == r["source_sha256"]
            q = int(r["q"])
            name = {"ibs": "IBS nominal" if q == 64 else "IBS capped", "native":"Native","flow":"FlowBlock"}[r["role"]]
            series[name][q] = values({**r,"pooled_TE":r["TE"]})
    assert [set(r) for r in series.values()] == [set(Q),set(Q[:3]),set(Q[:4]),{64},{32},set(Q[3:])]
    return series


def plot():
    s = collect()
    colors = dict(zip(s, ("#086655","#9b4274","#4c6482","#4c6482","#84620d","#b95122")))
    fig = plt.figure(figsize=(14.7, 7.3), facecolor="white")
    grid = fig.add_gridspec(2,3,left=.057,right=.983,top=.805,bottom=.10,height_ratios=(1.35,.93),
                            wspace=.20,hspace=.28)
    fig.text(.052,.95,"LLaDA 2.1  |  Historical quality-first parents",fontsize=21,weight="bold",color="#152e32")
    fig.text(.053,.904,"Frozen 90 requests per point   /   Fixed budget   /   Only Q4-Q16 share a sparse implementation",
             fontsize=11,color="#455a62")
    for j,(title,fmt) in enumerate((("Correct out of 90",".0f"),("Tokens per forward",".3f"),("Token efficiency (%)",".2f"))):
        ax=fig.add_subplot(grid[0,j])
        for name,d in s.items():
            c=colors[name]; xs=sorted(d)
            def draw(keys,style,marker,**kw):
                ax.plot(keys,[d[q][j] for q in keys],ls=style,marker=marker,color=c,**kw)
            if name=="Strong parent":
                draw(xs[:3],"-","o",lw=2.6,ms=7,zorder=5)
                draw([32],"None","D",ms=8,zorder=5)
                draw([64],"None","^",ms=9,zorder=5)
            elif name=="Native":
                ax.axhline(d[32][j],ls="--",lw=1,alpha=.65,color=c)
                draw(xs,"None","*",ms=12)
            elif name=="IBS nominal":
                draw(xs,"None","s",ms=6,mfc="white")
            else:
                draw(xs,"-." if name=="Later r=0" else "--",{"Later r=0":"x","IBS capped":"s","FlowBlock":"P"}[name],lw=1.5,ms=6)
        ax.set_xscale("log",base=2); ax.set_xticks(Q,[f"Q{q}" for q in Q])
        ax.set_xlim(3.5,74); ax.minorticks_off(); ax.grid(axis="y",alpha=.18)
        ax.set_title(title,loc="left",weight="bold",fontsize=13); ax.spines[["top","right"]].set_visible(False)
        ax=fig.add_subplot(grid[1,j]); ax.axis("off")
        vals=[[name]+[format(d[q][j],fmt) if q in d else "-" for q in Q] for name,d in s.items()]
        tab=ax.table(cellText=vals,colLabels=["",*(f"Q{q}" for q in Q)],cellLoc="center",
                     colWidths=[.30,.14,.14,.14,.14,.14],bbox=(0,0,1,1))
        tab.auto_set_font_size(False); tab.set_fontsize(9)
        for (i,k),cell in tab.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#e4eeeb" if i in (0,1) else ("#f2f5f5" if i%2 else "white"))
            if i and k==0: cell.set_text_props(color=colors[list(s)[i-1]],weight="bold",ha="left")
    handles=[Line2D([],[],color=colors["Strong parent"],marker=m,ls=l,label=n) for m,l,n in
             (("o","-","Sparse Frontier"),("D","None","W1, MASK .45"),("^","None","Compact W2"))]
    handles += [Line2D([],[],color=colors[n],label=n,marker=m,ls=ls,mfc=face or colors[n])
                for n,m,ls,face in (("Later r=0","x","-.",None),("IBS capped","s","--",None),
                    ("IBS nominal","s","None","white"),("Native","*","--",None),("FlowBlock","P","--",None))]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.047,.889),ncol=8,frameon=False,fontsize=9)
    fig.text(.055,.048,"Native was measured only at Q32. FlowBlock: W1 at Q32; W2 at Q64. Nominal IBS at Q64 uses one block. "
             "Later r=0: MASK threshold .50, no optional prefix.",fontsize=9,color="#455a62")
    OUT.mkdir(exist_ok=True); fig.savefig(OUT/"llada-historical-parents90.png",dpi=145); plt.close(fig)


if __name__=="__main__":
    plot()
