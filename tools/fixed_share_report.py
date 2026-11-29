"""Publish the registered fixed-share matrix only after all 24 arms pass frozen90."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "experiments/t2t/serving_slots/controls"
REFS = CONTROL / "quality-first-shortlist/numbers.csv"
MODELS = {"llada21": ("LLaDA 2.1", 32), "gemma": ("DiffusionGemma", 256)}
COHORTS = {"all90": ("frozen90", 90), "original30": ("original30", 30), "new60": ("new60", 60)}
SHARES = {
    "llada21": {4: ("0", "1/8", "1/4"), 8: ("0", "1/8", "1/4"), 16: ("0", "1/16", "1/8", "1/4")},
    "gemma": {32: ("0", "1/8", "3/16", "1/4"), 64: ("0", "1/8", "3/16", "1/4", "5/16"),
              128: ("0", "1/8", "3/16", "1/4", "5/16")},
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_rows(files):
    data = {}
    for path in files:
        doc = json.loads(path.read_bytes())
        model = doc["model"]
        for q_str, tier in doc["tiers"].items():
            q = int(q_str)
            for group, (cohort, size) in COHORTS.items():
                for share, arm in tier["cohorts"][group]["arms"].items():
                    key = (model, q, "Request", share, cohort)
                    values = (arm["n"], arm["correct"], arm["macro_TPF"], arm["pooled_TE"])
                    check(share in SHARES[model][q] and arm["n"] == size and
                          0 <= arm["correct"] <= size and arm["macro_TPF"] >= 0 and
                          arm["decoder_Q"] > 0 and arm["N"] / arm["decoder_Q"] == arm["pooled_TE"],
                          f"invalid study point: {key}")
                    if key in data:
                        check(share == "0" and data[key][:4] == values, f"conflicting repeat: {key}")
                    else:
                        data[key] = (*values, path.name)
    expected = {(m,q,"Request",s,c) for m,tiers in SHARES.items() for q,shares in tiers.items()
                for s in shares for c,_ in COHORTS.values()}
    check(data.keys() == expected, f"registered configurations not complete: {sorted(expected - data.keys())}")
    with REFS.open() as f:
        for r in csv.DictReader(f):
            if r["role"] not in {"ibs", "native", "flow"}:
                continue
            m, q, c, role = r["model"], int(r["q"]), r["cohort"], r["role"]
            check(digest(ROOT / r["source"]) == r["source_sha256"], f"baseline source changed: {r['source']}")
            label = {"ibs": "IBS nominal" if q == 2*MODELS[m][1] else "IBS capped",
                     "native": "Native", "flow": r["label"]}[role]
            key = (m, q, label, "", c)
            check(key not in data and int(r["n"]) == dict(COHORTS.values())[c], f"invalid reference {key}")
            data[key] = (int(r["n"]), int(r["correct"]), float(r["macro_TPF"]), float(r["TE"]), r["source"])
    for m, (_, b) in MODELS.items():
        for c,_ in COHORTS.values():
            for q in (b//8,b//4,b//2,b,2*b):
                ibs = "IBS nominal" if q == 2*b else "IBS capped"
                check((m,q,ibs,"",c) in data, f"missing {m} Q{q} {ibs}")
            for q, method in ((b,"Native"),(b,"Flow W1"),(2*b,"Flow W2")):
                check((m,q,method,"",c) in data, f"missing {m} {method}")
    return data


def ordered(data, cohort):
    def order(key):
        m,q,method,share,_ = key
        return (list(MODELS).index(m), q, method != "Request", method, Fraction(share or "0"))
    return sorted((k for k in data if k[-1] == cohort), key=order)


def tables(data, out):
    md = ["# Fixed KV refresh share: 24 configurations on the same 90 requests", "",
          "![All configurations and references](fixed-share-comparison.png)", "",
          "Ratios are shares of the slots **remaining after mandatory writes**, not fractions of all Q. "
          "Each Request point is an independent fixed-budget run. Only the share changes within a given tier. "
          "Lines join identical shares, not a trajectory or a causal estimate of changing budget: for example, "
          "Gemma uses closing off at Q32, on at Q64/Q128. "
          "The fraction sweep concerns Q<B; B and 2B are shown for reference, not extrapolated Request results.", "",
          "Quality counts exact scorer passes; TPF is the mean of per-request delivered tokens / generation forwards "
          "(including generation encoder and verification; prefill excluded). Token efficiency is pooled delivered "
          "non-special tokens / actual decoder Q reading historical KV. Native is measured only at B. "
          "IBS at 2B is a nominal single-block window, not a measured 2B update. Flow W1/W2 use nominal B/2B; "
          "the denominator is measured, not inferred from the window.", "",
          "[Numeric CSV, including sources](fixed-share-comparison.csv)", ""]
    with (out/"fixed-share-comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","q_offer","method","optional_share","cohort","n","correct",
                    "macro_TPF","token_efficiency","source"])
        for c,_ in COHORTS.values():
            md.extend([f"## {c}", "", "| Model | Q | Method | Optional share | Correct | TPF | Token efficiency |",
                       "|---|---:|---|---:|---:|---:|---:|"])
            for key in ordered(data,c):
                m,q,method,share,_ = key
                n,correct,tpf,te,src = data[key]
                w.writerow([*key,n,correct,tpf,te,src])
                md.append(f"| {MODELS[m][0]} | {q} | {method} | {share or '-'} | {correct}/{n} | "
                          f"{tpf:.3f} | {te:.2%} |")
            md.append("")
    (out/"fixed-share-comparison.md").write_text("\n".join(md)+"\n")


def plot(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {"0":"#222222", "1/16":"#ae4c27", "1/8":"#18714b", "3/16":"#7443a1",
              "1/4":"#1c6aa1", "5/16":"#b03b62"}
    markers = dict(zip(colors, ("o","p","s","^","D","v")))
    native, ibs, flow = "#947118", "#586479", "#af5021"
    fig, axes = plt.subplots(2,3,figsize=(15,8.7))
    fig.subplots_adjust(left=.075,right=.985,bottom=.13,top=.85,hspace=.38,wspace=.22)
    for row,(m,(name,b)) in zip(axes,MODELS.items()):
        qs = [b//8,b//4,b//2,b,2*b]
        for ax,idx,title,scale in zip(row,(1,2,3),("Correct / 90","TPF","Token efficiency (%)"),(1,1,100)):
            def value(q,method,share=""):
                r = data.get((m,q,method,share,"frozen90"))
                return float("nan") if r is None else r[idx]*scale
            for s,color in colors.items():
                ax.plot(qs,[value(q,"Request",s) for q in qs],color=color,marker=markers[s],ls="-",ms=5)
            ax.axhline(value(b,"Native"),color=native,ls="--",lw=1.6)
            ax.scatter([b],[value(b,"Native")],color=native,marker="*",s=125,zorder=5)
            ax.plot(qs[:-1],[value(q,"IBS capped") for q in qs[:-1]],"--s",color=ibs,ms=5)
            ax.scatter([2*b],[value(2*b,"IBS nominal")],edgecolors=ibs,facecolors="none",marker="s",zorder=5)
            ax.plot([b,2*b],[value(b,"Flow W1"),value(2*b,"Flow W2")],"--P",color=flow,ms=8)
            ax.set_xscale("log",base=2)
            ax.set_xticks(qs,[str(q) for q in qs]); ax.minorticks_off()
            ax.set_title(f"{name}   |   {title}",loc="left",fontsize=12)
            ax.set_xlabel("Fixed Q budget"); ax.grid(axis="y",alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
    handles = [Line2D([],[],color=color,marker=markers[s],label=s) for s,color in colors.items()]
    labels = [("Native at B",native,"*"),("IBS capped",ibs,"s"),("Flow W1/W2",flow,"P")]
    handles.extend(Line2D([],[],color=col,marker=mk,ls="--",label=label) for label,col,mk in labels)
    handles.append(Line2D([],[],color=ibs,marker="s",markerfacecolor="none",ls="None",label="IBS nominal (2B)"))
    fig.suptitle("Fixed KV refresh share across Q budgets",y=.976,fontsize=19)
    fig.text(.5,.917,"Same 90 requests per point. Solid lines: same optional share. "
             "Dashed references: Native is measured only at the star; Flow is measured only at B and 2B.",
             ha="center",fontsize=10)
    fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False)
    fig.savefig(out/"fixed-share-comparison.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="+",help="Verified compact per-ratio exports from the results host")
    parser.add_argument("--out",type=Path,required=True)
    a = parser.parse_args()
    rows = load_rows(a.files)
    a.out.mkdir(parents=True,exist_ok=True)
    tables(rows,a.out)
    plot(rows,a.out)
