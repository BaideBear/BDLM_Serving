"""Render an editorial fixed-offer shortlist, not the curve of a single algorithm."""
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
OUT = C / "quality-first-shortlist"
MODELS = {"llada21": (32, "LLaDA 2.1"), "gemma": (256, "DiffusionGemma 26B")}
COHORTS = {"frozen90": ("full", 90), "original30": ("original30", 30), "new60": ("new60", 60)}
INK, BLUE, GRAY, NATIVE, FLOW, ALT = "#192b36", "#08655e", "#657580", "#98522d", "#4a5890", "#16887e"


def collect():
    with (C / "native-budget-targets/points.csv").open() as f:
        rows = {(r["model"], int(r["budget"]), r["cohort"], r["method"]): r for r in csv.DictReader(f)}
    result = []

    def add(model, q, role, label, config, method=None, receipt=None, arm=None):
        for cohort, (k, n) in COHORTS.items():
            if method is not None:
                r = rows[model, q, cohort, method]
                src = ROOT / r["source_repo_relative"]
                sha = hashlib.sha256(src.read_bytes()).hexdigest()
                assert r["source_sha256"] == sha and int(r["cohort_n"]) == n
                a, t, e = int(r["correct"]), float(r["macro_TPF"]), float(r["TE"])
            else:
                src = C / "frontier-window" / receipt
                blob = src.read_bytes()
                sha = hashlib.sha256(blob).hexdigest()
                r = json.loads(blob)["cohorts"][k][arm]
                assert r.get("n", r.get("requests")) == n
                a, t, e = r["correct"], r["macro_TPF"], r["pooled_TE"]
                assert abs(e - r["N"] / r.get("Q", r.get("D_Q"))) < 1e-10
            result.append(dict(model=model, q=q, cohort=cohort, n=n, role=role, label=label,
                               config=config, correct=a, macro_TPF=t, TE=e,
                               source=src.relative_to(ROOT).as_posix(), source_arm=method or arm,
                               source_sha256=sha))

    def frontier(q, cutoff, file, arm, role):
        add("llada21", q, role, f"Frontier >{cutoff}",
            f"width={q}; MASK>{cutoff}; no optional prefix; no early successor",
            receipt=file, arm=arm)

    frontier(4, ".80", "llada-q4-admission-content90.json", "treatment", "focus")
    frontier(8, ".90", "llada-q8-admission90.json", "control", "focus")
    frontier(8, ".80", "llada-q8-admission90.json", "treatment", "alternative")
    add("llada21", 16, "focus", "Frontier >.90", "width=16; MASK>.90; no optional prefix; no early successor",
        method="Full candidate window")
    frontier(16, ".85", "llada-q16-midpoint90.json", "treatment", "alternative")
    add("llada21", 32, "focus", "Live v1", "resident head; contiguous extra admissions above .5",
        method="Live profile")
    add("llada21", 64, "focus", "Compact W2", "B=32; W=2; open at .8; project only opened blocks",
        method="Compact W2")
    for q, label, method in [(32, "Prefix 1/8", "Live profile"), (64, "Prefix 1/4", "Live prefix 1/4"),
                             (128, "1/4 + close", "Close-prefix partial90"),
                             (256, "Native", "Native"), (512, "W2 + EOS", "EOS open guard")]:
        conf = {32: "verified EOS; spare prefix share 1/8", 64: "verified EOS; spare prefix share 1/4",
                128: "spare prefix share 1/4; final writeback also verifies a contiguous prefix",
                256: "stock B256", 512: "B=256; W=2; open at .8 unless head EOS already accepted"}
        add("gemma", q, "focus", label, conf[q], method=method)
    add("gemma", 256, "alternative", "Writeback control", "keep partial writeback calls; do not fill the head",
        receipt="gemma-q256-fill90.json", arm="paid_full")
    for m, (b, _) in MODELS.items():
        for i in (b//8, b//4, b//2, b, 2*b):
            add(m, i, "ibs", "Optimus IBS", "hard cap" if i <= b else "nominal 2B; single-block saturation",
                method="IBS capped" if i <= b else "IBS nominal")
        add(m, b, "native", "Native", f"default B={b}", method="Native")
        for w in (1, 2):
            add(m, b*w, "flow", f"Flow W{w}", f"archived original FlowBlock W={w}", method=f"Flow W{w}")
    return result


def draw(rows, path):
    fig = plt.figure(figsize=(11.25, 12.1), facecolor="white")
    fig.text(.046, .971, "Single-request methods worth keeping", size=23, weight="bold", color=INK)
    fig.text(.047, .945, "Frozen 90  /  fixed decoder-Q offers  /  quality first, then tokens per forward",
             size=12, color=GRAY)
    handles = [
        Line2D([], [], color=BLUE, marker="o", ls="", label="Featured configuration"),
        Line2D([], [], color=ALT, marker="o", markerfacecolor="white", ls="", label="Alternative"),
        Line2D([], [], color=GRAY, marker="s", markersize=4, ls="--", label="Optimus IBS"),
        Line2D([], [], color=NATIVE, ls="--", label="Default-native TPF"),
        Line2D([], [], color=FLOW, marker="_", markersize=13, ls="", label="Original FlowBlock"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.039,.936), ncol=5, frameon=False,
               fontsize=9.5, handlelength=1.45, columnspacing=1.65)
    for i, (model, (b, title)) in enumerate(MODELS.items()):
        subset = {(r["q"], r["role"]):r for r in rows if r["model"] == model and r["cohort"] == "frozen90"}
        qs = [b//8, b//4, b//2, b, 2*b]
        native = subset[b,"native"]
        y = .886 - .42*i
        fig.text(.047,y,title,fontsize=17,weight="bold",color=INK)
        fig.text(.41,y, f"Native Q{b}:  {native['correct']}/90 correct   |   "
                 f"{native['macro_TPF']:.3f} TPF   |   {100*native['TE']:.2f}% TE",
                 fontsize=11, color=NATIVE)
        left, width = .198, .768
        ax = fig.add_axes([left, y-.154, width, .132])
        ax.set_xlim(-.5,4.5)
        ax.set_ylim(0,11.6 if i==0 else 30)
        ax.set_yticks((0,5,10) if i==0 else (0,10,20,30))
        ax.set_ylabel("Macro TPF",color=INK)
        ax.set_xticks([])
        ax.tick_params(axis="y",color="#c0c9c8", labelcolor=GRAY)
        ax.spines[["top","right","bottom"]].set_visible(False)
        ax.spines["left"].set_color("#c0c9c8")
        ax.grid(axis="y",color="#e5eceb",zorder=0)
        ax.axhline(native["macro_TPF"], color=NATIVE, ls=(0,(5,4)), lw=1.45, zorder=2)
        # The nominal 2B IBS run did not actually use 2B. Do not extend the capped line.
        ax.plot(range(4),[subset[q,"ibs"]["macro_TPF"] for q in qs[:4]], "s--", color=GRAY, lw=1.1, ms=4)
        ax.plot(4,subset[2*b,"ibs"]["macro_TPF"], "s",color=GRAY,mfc="white",ms=5)
        for j,q in enumerate(qs):
            p = subset[q,"focus"]
            if (q,"flow") in subset:
                ax.plot(j+.06,subset[q,"flow"]["macro_TPF"],"_",color=FLOW,ms=15,mew=2.5,zorder=4)
            if (q,"alternative") in subset:
                ax.plot(j+.095,subset[q,"alternative"]["macro_TPF"],"o",color=ALT,mfc="white",ms=6,zorder=4)
            ax.plot(j,p["macro_TPF"],"o",color=BLUE,ms=7,zorder=5)
        # A chart and its table use exactly the same five column centers.
        tab=fig.add_axes([0,y-.389,1,.224])
        tab.set_axis_off()
        centers=[left+(j+.5)*width/5 for j in range(5)]
        labels=("Fixed Q","Configuration","Correct / 90","Macro TPF","TPF / native","Token efficiency",
                "IBS:  correct | TPF","Flow:  correct | TPF")
        for k,key in enumerate(labels):
            yy=.955-.119*k
            tab.text(.047,yy,key,transform=tab.transAxes,va="center",size=10,
                     weight="bold" if k in (0,2,3) else "normal", color=INK if k<=5 else GRAY)
            if k in (0,5):
                tab.plot([.047,.965],[yy-.057]*2,color="#ccd7d5",lw=.8,transform=tab.transAxes)
            for x,q in zip(centers,qs):
                d=subset[q,"focus"]
                def pair(role):
                    v=subset.get((q,role))
                    return f'{v["correct"]} | {v["macro_TPF"]:.3f}' if v else "·"
                vals=(f"Q{q}",d["label"],str(d["correct"]),f'{d["macro_TPF"]:.3f}',
                      f'{d["macro_TPF"]/native["macro_TPF"]:.1%}',
                      f'{100*d["TE"]:.2f}%',pair("ibs")+("*" if q==2*b else ""),pair("flow"))
                tab.text(x,yy,vals[k],transform=tab.transAxes,ha="center",va="center",
                         size=11 if k<=4 else 10, weight="bold" if k in (0,2,3) else "normal",
                         color=BLUE if 0<k<6 else (INK if k==0 else GRAY))
        note = ("Alternatives (correct | TPF | TE):  Q8 >.80: {0}     Q16 >.85: {1}." if i==0
                else "Alternative (correct | TPF | TE):  Q256 partial writeback: {0}.")
        alts=[subset[q,"alternative"] for q in qs if (q,"alternative") in subset]
        fig.text(.047,y-.388,note.format(*[f"{r['correct']} | {r['macro_TPF']:.3f} | {100*r['TE']:.2f}%"
                                            for r in alts]), fontsize=9.4,color=INK)
    fig.text(.047,.041,"Dots are independent configurations, not one policy.  * IBS at 2B is nominal and uses one block.",
             size=9.5,color=GRAY)
    fig.text(.047,.025,"LLaDA Q8 >.90 scored 75 here and 71 in a separate 90-case control. Native is measured at B only.",
             size=9.5,color=GRAY)
    fig.text(.047,.009,"Equal scores need not mean identical answers. TPF is not wall-clock speed.",
             size=9.5,color=GRAY)
    fig.savefig(path,dpi=180,facecolor="white")
    plt.close(fig)


def main():
    out=collect()
    for r in out:
        splits=[s for s in out if (s["model"],s["q"],s["role"])==(r["model"],r["q"],r["role"])
                and s["cohort"]!="frozen90"]
        if r["cohort"]=="frozen90":
            assert len(splits)==2 and r["correct"]==sum(s["correct"] for s in splits)
            # Archived Live macro values are exported to six decimal places.
            assert abs(r["macro_TPF"]-sum(s["macro_TPF"]*s["n"]/90 for s in splits)) <= 1e-6
    OUT.mkdir(exist_ok=True)
    with (OUT/"numbers.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0],lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    draw(out,OUT/"fixed90.png")


if __name__ == "__main__":
    main()
