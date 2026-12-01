"""Publish the registered exploration (24) or uniform matrix (40) after frozen90."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from math import isclose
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
UNIFORM_LAWS = ("0", "1/8", "1/4", "3/8")
UNIFORM = {m:{q:UNIFORM_LAWS for q in (b//8,b//4,b//2,b,2*b)} for m,(_,b) in MODELS.items()}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def reconcile_splits(tier, shares):
    groups = tier["cohorts"]
    for share in shares:
        full, original, new = (groups[key]["arms"][share] for key in COHORTS)
        for field in ("n", "correct", "N", "F", "decoder_Q"):
            check(full[field] == original[field] + new[field],
                  f"cohort totals differ: {share} {field}")
        check(isclose(full["macro_TPF"] * full["n"],
                      original["macro_TPF"] * original["n"] + new["macro_TPF"] * new["n"],
                      rel_tol=1e-12, abs_tol=1e-12), f"cohort macro TPF differs: {share}")


def load_rows(files, matrix=SHARES):
    data = {}
    for path in files:
        doc = json.loads(path.read_bytes())
        model = doc["model"]
        for q_str, tier in doc["tiers"].items():
            q = int(q_str)
            arm_names = set(tier["cohorts"]["all90"]["arms"])
            for group, (cohort, size) in COHORTS.items():
                check(set(tier["cohorts"][group]["arms"]) == arm_names,
                      f"cohort shares differ: {model} Q{q}")
                for share, arm in tier["cohorts"][group]["arms"].items():
                    if matrix is UNIFORM and share not in UNIFORM_LAWS:
                        check(share in SHARES.get(model,{}).get(q,()), "unexpected unregistered historical arm")
                        continue
                    key = (model, q, "Request", share, cohort)
                    values = (arm["n"], arm["correct"], arm["macro_TPF"], arm["pooled_TE"])
                    check(share in matrix[model][q] and arm["n"] == size and arm["F"] >= size and
                          0 <= arm["correct"] <= size and arm["macro_TPF"] >= 0 and
                          arm["decoder_Q"] > 0 and arm["N"] / arm["decoder_Q"] == arm["pooled_TE"],
                          f"invalid study point: {key}")
                    if key in data:
                        check(share == "0" and data[key][:4] == values, f"conflicting repeat: {key}")
                    else:
                        data[key] = (*values, path.name)
            reconcile_splits(tier, arm_names.intersection(matrix[model][q]))
    expected = {(m,q,"Request",s,c) for m,tiers in matrix.items() for q,shares in tiers.items()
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


def tables(data, out, matrix=SHARES):
    uniform = matrix is UNIFORM
    count = sum(len(x) for tiers in matrix.values() for x in tiers.values())
    md = [f"# Fixed KV refresh share: {count} configurations on the same 90 requests", "",
          "![All configurations and references](fixed-share-comparison.png)", "",
          "![Values: correct cases, macro TPF and token efficiency](fixed-share-values.png)", "",
          "Ratios are shares of the slots **remaining after mandatory writes**, not fractions of all Q. "
          "Each Request point is an independent fixed-budget run. Only the share changes within a given tier. "
          "Lines join identical shares, not a trajectory or a causal estimate of changing budget: for example, "
          "Gemma uses closing off at Q32, on at Q64/Q128. " +
          ("Every offer includes separate runs at the same four shares; a fully covered step may not consume "
           "the share parameter." if uniform else
           "The fraction sweep concerns Q<B; B and 2B are shown for reference, not extrapolated Request results."), "",
          "Quality counts exact scorer passes; TPF is the mean of per-request delivered tokens / generation forwards "
          "(including generation encoder and verification; prefill excluded). Token efficiency is pooled delivered "
          "non-special tokens / actual decoder Q reading historical KV. Native is measured only at B. "
          "IBS at 2B is a nominal single-block window, not a measured 2B update. Flow W1/W2 use nominal B/2B; "
          "the denominator is measured, not inferred from the window.", "",
          "[Numeric CSV, including sources](fixed-share-comparison.csv)", "",
          "## Quality-first readings " + ("at all ten budgets" if uniform else "at the six sparse budgets"), "",
          "Rank on the same 90 requests by correct count, then macro TPF. Tied values on all three "
          "metrics are listed together. These are descriptive, in-sample selections, not held-out gains. "
          "Quality differences count questions; TE differences are percentage points.", "",
          "| Model | Q | Share | Correct | TPF | TE | Correct vs control | TPF vs control | TE vs control |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for model,tiers in matrix.items():
        for q,shares in tiers.items():
            candidates = {s:data[(model,q,"Request",s,"frozen90")] for s in shares}
            best = max(candidates.values(), key=lambda v:(v[1],v[2],v[3]))
            tied = ", ".join(s for s,v in candidates.items() if v[1:4] == best[1:4])
            comparator = "Flow W2" if q == 2*MODELS[model][1] else "IBS capped"
            ibs = data[(model,q,comparator,"","frozen90")]
            md.append(f"| {MODELS[model][0]} | {q} | {tied} | {best[1]}/90 | {best[2]:.3f} | "
                      f"{best[3]:.2%} | {best[1]-ibs[1]:+d} | {best[2]-ibs[2]:+.3f} | "
                      f"{100*(best[3]-ibs[3]):+.2f} |")
    md += ["", "Primary control: capped IBS up to B, Flow W2 at 2B. Native and available Flow references "
               "are also listed in the full tables.", ""]
    with (out/"fixed-share-comparison.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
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
    (out/"fixed-share-comparison.md").write_text("\n".join(md).rstrip()+"\n")


def plot(data, out, matrix=SHARES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {"0":"#222222", "1/16":"#ae4c27", "1/8":"#18714b", "3/16":"#7443a1",
              "1/4":"#1c6aa1", "5/16":"#b03b62", "3/8":"#aa4167"}
    markers = dict(zip(colors, ("o","p","s","^","D","v","X")))
    colors = {s:c for s,c in colors.items() if any(s in arms for tiers in matrix.values() for arms in tiers.values())}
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

    fig, axes = plt.subplots(2, 3, figsize=(16, 7.8))
    fig.subplots_adjust(left=.035, right=.995, bottom=.065, top=.87, hspace=.32, wspace=.14)
    for axisrow, (m, (name, b)) in zip(axes, MODELS.items()):
        qs = [b//8,b//4,b//2,b,2*b]
        rows = [(f"r = {s}","Request",s,colors[s]) for s in colors if any(s in a for a in matrix[m].values())]
        rows += [(n,method,"",c) for n,method,c in (("IBS capped","IBS capped",ibs),
                 ("IBS nominal","IBS nominal",ibs),("Native","Native",native),("Flow W1","Flow W1",flow),
                 ("Flow W2","Flow W2",flow))]
        for ax,(idx,title,fmt) in zip(axisrow,((1,"Correct / 90",".0f"),(2,"TPF",".3f"),(3,"Token efficiency",".2%"))):
            ax.set_axis_off()
            ax.set_title(f"{name}    |    {title}",loc="left", fontsize=12, pad=5)
            contents = []
            for label,method,s,_ in rows:
                vals = [data.get((m,q,method,s,"frozen90")) for q in qs]
                contents.append([label]+[format(v[idx],fmt) if v is not None else "-" for v in vals])
            table = ax.table(cellText=contents, colLabels=["",*(f"Q{q}" for q in qs)],
                             colWidths=[.27,.146,.146,.146,.146,.146], cellLoc="center",bbox=(0,0,1,.96))
            table.auto_set_font_size(False); table.set_fontsize(9)
            for (i,j),cell in table.get_celld().items():
                cell.set_edgecolor("white")
                cell.set_facecolor("#e4e9ed" if i==0 else ("#f1f4f5" if i%2 else "white"))
                if j == 0 and i:
                    cell.set_text_props(color=rows[i-1][3],weight="bold",ha="left")
    fig.suptitle("Frozen90 | measured values at fixed Q budgets",y=.97,fontsize=18)
    fig.text(.5,.92,"Dash means no applicable measurement. Native is listed once, at B. "
             "IBS nominal is distinct from capped IBS. Flow W is a block window.",ha="center",fontsize=10)
    fig.savefig(out/"fixed-share-values.png",dpi=170,facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="+",help="Verified compact per-ratio exports from the results host")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--uniform",action="store_true",help="Require all four fixed shares at all ten offers")
    a = parser.parse_args()
    matrix = UNIFORM if a.uniform else SHARES
    rows = load_rows(a.files,matrix)
    a.out.mkdir(parents=True,exist_ok=True)
    tables(rows,a.out,matrix)
    plot(rows,a.out,matrix)
