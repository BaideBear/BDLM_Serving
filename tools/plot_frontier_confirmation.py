"""Plot fixed-budget scores alongside the matched historical capped IBS reference."""
import argparse
import json
from pathlib import Path


def plot(s, title, target, *, eos_open=False, half_window=False, fill_head=False, paid_resample=False, admission=False, dirty_edit=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    arms = [("stock", "Cold-first", "#556473", "-"), ("window", "Frontier window", "#087f69", "-"),
            ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    if eos_open:
        arms = [("stock", "Compact W2 Q512", "#556473", "--"), ("veto", "EOS open guard Q512", "#087f69", "-"),
                ("native", "Native Q256 (different budget)", "#aa512e", "--")]
    if half_window:
        arms = [("width_q", "Frontier width = Q", "#556473", "-"),
                ("width_half", "Frontier width = Q/2", "#087f69", "-"),
                ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    if fill_head:
        arms = [("paid_full", "Writeback control", "#556473", "--"),
                ("fill_head", "Fill head", "#087f69", "-"), ("native", "Native Q256", "#aa512e", "--")]
    if paid_resample:
        arms = [("control", "Writeback only", "#556473", "--"),
                ("treatment", "Resample paid rows", "#087f69", "-"),
                ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    if admission:
        arms = [("control", "MASK threshold 0.9 (parent)", "#556473", "--"),
                ("treatment", f"MASK threshold {s.get('candidate_admission', .8):g}", "#087f69", "-"),
                ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    if dirty_edit:
        arms = [("control", "Refresh only", "#556473", "--"), ("edit", "Refresh + allow edit", "#087f69", "-"),
                ("ibs", "Capped IBS (historical)", "#aa512e", "--")]
    for ax, (k, heading) in zip(axs, [("correct", "Correct answers (%)"), ("macro_TPF", "Tokens per forward"),
                                       ("pooled_TE", "Token efficiency (%)")]):
        for j, (arm, label, color, line) in enumerate(arms):
            for i, cohort in enumerate(("full", "original30", "new60", "external84")):
                r = s["cohorts"][cohort][arm]
                count = r.get("n", r.get("requests"))
                v = r[k] * (100/count if k == "correct" else 100 if k == "pooled_TE" else 1)
                y = i + .22*(j-1)
                ax.plot([0, v], [y, y], color=color, ls=line, lw=1.1,
                        label=label if i == 0 else None)
                ax.plot(v, y, "o", ms=3.5, color=color)
                text = f'{r[k]}/{count}' if k == "correct" else f"{v:.2f}"
                ax.annotate(text, (v, y), (4, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_ylim(3.5, -.55)
        ax.set_yticks(range(4), ["All 90", "Original 30", "Added 60", "Outside screen (84)"] if ax is axs[0] else [])
        ax.set_xlim(0, ax.get_xlim()[1]*1.23)
        ax.set_title(heading, fontsize=11)
        ax.grid(axis="x", alpha=.18)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title, fontweight="bold")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_quarantine(s, title, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    offers = sorted(map(int, s))
    arms = [("parent", "Frontier parent", "#556473", "--", -12),
            ("quarantine", "Defer + isolate KV", "#087f69", "-", 6),
            ("ibs", "Capped IBS (historical)", "#aa512e", "--", 6)]
    for ax, metric, title_axis in zip(axs, ("correct", "macro_TPF", "pooled_TE"),
                                      ("Correct answers / 90", "Tokens per forward", "Token efficiency (%)")):
        for arm, label, color, line, dy in arms:
            y = [s[str(q)]["groups"]["full90"]["arms"][arm][metric] for q in offers]
            if metric == "pooled_TE":
                y = [v * 100 for v in y]
            ax.plot(range(len(y)), y, marker="o", color=color, ls=line, label=label)
            for x, v in enumerate(y):
                ax.annotate(str(v) if metric == "correct" else f"{v:.2f}", (x, v),
                            xytext=(4, dy), textcoords="offset points", fontsize=8, color=color)
        ax.set_xticks(range(len(offers)), list(map(str, offers)))
        ax.set_xlabel("Fixed decoder Q budget")
        ax.set_title(title_axis)
        ax.margins(x=.18, y=.29)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontweight="bold")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_llada_frozen(directory, title, target):
    """One fixed policy at three offers, not the best of the two Q16 widths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    offers = (4, 8, 16)
    data = {}
    for q in offers:
        filename = f"llada-q{q}-{'half-' if q == 16 else ''}confirm90.json"
        source = json.loads((directory / filename).read_bytes())
        assert source["offer"] == q and len(source["cases"]) == 90
        full = source["cohorts"]["full"]
        data[q] = [full["width_q" if q == 16 else "window"], full["ibs"]]
        assert all(s["requests"] == 90 and s["max_Q"] == q for s in data[q])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")
    for ax, (key, name, scale) in zip(axes, [("correct", "Quality (correct / 90)", 1),
                                          ("macro_TPF", "Tokens per forward", 1),
                                          ("pooled_TE", "Token efficiency (%)", 100)]):
        for j, (label, color, style) in enumerate([("Frontier width = Q", "#087f69", "-"),
                                                   ("Capped IBS (historical)", "#aa512e", "--")]):
            y = [data[q][j][key]*scale for q in offers]
            ax.plot(range(len(offers)), y, color=color, ls=style, marker="o", label=label)
            for i, value in enumerate(y):
                dy = 9 if value >= data[offers[i]][1-j][key]*scale else -13
                ax.annotate(str(value) if key == "correct" else f"{value:.2f}", (i, value),
                            (0, dy), textcoords="offset points", ha="center", fontsize=8, color=color)
        ax.set_xticks(range(3), [str(q) for q in offers])
        ax.set_xlabel("Fixed decoder Q budget")
        ax.set_title(name)
        ax.margins(x=.15, y=.25)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(title, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_admission_family(directory, title, target):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    offers = [4, 8, 16, 32, 64]
    rows = {}
    labels = ["Frontier 0.9", "Frontier 0.8", "Optimus IBS*", "Flow W1/W2", "Native", "Compact W2"]
    for q in offers[:-1]:
        suffix = "-content90" if q == 4 else "90"
        data = json.loads((directory/f"llada-q{q}-admission{suffix}.json").read_bytes())
        if q == 32:
            d = data["cohorts"]["frozen90"]
            rows[q] = [d[k] for k in ("Frontier .9","Frontier .8","IBS capped","Flow W1","Native")] + [None]
        else:
            assert data["offer"] == q and data.get("candidate_admission", .8) == .8
            d = data["cohorts"]["full"]
            rows[q] = [d[k] for k in ("control","treatment","ibs")] + [None,None,None]
        assert all(v is None or v["n"] == 90 for v in rows[q])
    full = json.loads((directory/"llada-q64-admission90.json").read_bytes())["cohorts"]["all90"]
    arms = full["arms"]
    ibs = json.loads((directory/"llada-ibs64-width90.json").read_bytes())
    assert ibs["max_generation_Q"] == 32 and not ibs["hard_cap_enabled"] and ibs["cohorts"]["frozen90"]["n"] == 90
    with (directory.parent/"fixed-request-comparison"/"metrics.csv").open() as stream:
        w2, = (r for r in csv.DictReader(stream) if (r["model"],r["budget"],r["cohort"],r["method"],r["n"])
               == ("llada21","64","frozen90","Flow W2","90"))
    rows[64] = [arms["admission09"], arms["admission08"], ibs["cohorts"]["frozen90"],
                dict(correct=int(w2["correct"]), macro_TPF=float(w2["macro_TPF"]),
                     pooled_TE=float(w2["token_efficiency"])), None, full["historical_compact_flow_w2"]]
    assert all(v["requests"] == 90 and v["peak"] == 64 and v["dual_F"] > 0 for v in arms.values())
    colors = ["#56677a","#067965","#ad532a","#763c82","#27313f","#286b9b"]
    fig, axes = plt.subplots(1,3,figsize=(15.5,6.5))
    fig.subplots_adjust(left=.088,right=.985,top=.79,bottom=.43,wspace=.40)
    for ax, (k,name) in zip(axes,[("correct","Correct answers / 90"),("macro_TPF","Tokens per forward"),("pooled_TE","Token efficiency (%)")]):
        text = []
        for j,label in enumerate(labels):
            idx = [i for i,q in enumerate(offers) if rows[q][j] is not None]
            ys = [rows[offers[i]][j][k] * (100 if k=="pooled_TE" else 1) for i in idx]
            ax.plot(idx,ys,label=label,color=colors[j],ls="-" if j==1 else "--",
                    marker=("o","o","s","^","D","v")[j],ms=5,lw=2 if j==1 else 1.3)
            fmt = (lambda v: f"{v:.0f}") if k=="correct" else (lambda v: f"{v:.2f}")
            text.append([fmt(ys[idx.index(i)]) if i in idx else "-" for i in range(len(offers))])
        ax.set_xticks(range(len(offers)),[f"Q{q}" for q in offers])
        ax.set_xlim(-.2,len(offers)-.8)
        ax.margins(y=.12)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_title(name)
        t=ax.table(cellText=text,rowLabels=labels if ax==axes[0] else None,
                   colLabels=[f"Q{q}" for q in offers],cellLoc="center",bbox=[0,-.89,1,.7])
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        for (r,c),cell in t.get_celld().items():
            cell.set_edgecolor("#dfe4e8")
            if r:
                cell.get_text().set_color(colors[r-1])
    fig.suptitle(title,fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.94),ncol=6,frameon=False)
    fig.text(.5,.035,"Fixed budgets, not a switching trajectory. At Q64 the frontier uses two causal B32 blocks. "
             "*IBS is capped at Q4-Q32; original C64 IBS never exceeds 32 measured rows.\n"
             "Flow W1/W2 are different window sizes; all external baselines are historical. "
             "Q4: two shard exits missing; receipt content verified.",ha="center",fontsize=9)
    fig.savefig(target,dpi=150,bbox_inches="tight")
    plt.close(fig)


def plot_paid_family(directory, title, target, *, residency=False):
    """Use only complete fixed-offer cohorts; do not interpolate serving states."""
    import csv
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    offers = (32, 64, 128)
    points = {}
    for q in offers:
        if residency:
            s = json.loads((directory/f"gemma-q{q}-residency90.json").read_bytes())[str(q)]
            cohort = s["cohorts"]["full"]
            if s["offer"] != q or s["status"] != "frozen90" or cohort["n"] != 90:
                raise ValueError("incomplete residency confirmation")
            points[q] = dict(cohort["arms"], ibs=cohort["historical_ibs"])
            continue
        s = json.loads((directory/f"gemma-q{q}-paid-resample90.json").read_bytes())
        cohort = s["cohorts"]["full"]
        if s["offer"] != q or any(cohort[a]["requests"] != 90 for a in ("control", "treatment", "ibs")):
            raise ValueError("incomplete or mismatched offer")
        points[q] = cohort
    with (directory.parent/"shared-request"/"formal90"/"metrics.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["model"] == "gemma" and r["cohort"] == "frozen90"]
    def reference(q, method):
        row, = [r for r in refs if int(r["budget"]) == q and r["method"] == method]
        if int(row["n"]) != 90:
            raise ValueError("incomplete reference")
        return dict(correct=int(row["correct"]), macro_TPF=float(row["macro_TPF"]),
                    pooled_TE=float(row["token_efficiency"]))
    for q in offers:
        points[q]["live"] = reference(q, "Live profile")
        if residency and not all(math.isclose(points[q]["ibs"][k], v, rel_tol=1e-10)
                                 for k, v in reference(q, "IBS capped").items()):
            raise ValueError(f"Historical IBS aggregate disagrees with the joined Q{q} ledger")
    native = reference(256, "Native")
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.4))
    arms = [("control", "Full head only" if residency else "Writeback only", "#485a70", "--"),
            ("treatment", "Allow partial head" if residency else "Sample paid rows", "#117358", "-"),
            ("ibs", "Capped IBS", "#ac582a", "--"),
            ("live", "Live profile", "#7158a6", "--")]
    for ax, (key, label, scale) in zip(axes, (("correct", "Correct / 90", 1),
                                              ("macro_TPF", "Tokens per forward", 1),
                                              ("pooled_TE", "Token efficiency (%)", 100))):
        vals = [[points[q][a][key]*scale for q in offers] for a, *_ in arms]
        for (_, name, col, line), values in zip(arms, vals):
            ax.plot(range(3), values, ls=line, marker="o", color=col, label=name)
        # Separate the printed measurements from the lines: several scores tie.
        table = ax.table(cellText=[[name, *(str(v) if key == "correct" else f"{v:.2f}" for v in vs)]
                                  for (_, name, _, _), vs in zip(arms, vals)],
                         colLabels=["Method", *(f"Q{q}" for q in offers)], colWidths=[.43,.19,.19,.19],
                         bbox=[0, -.78, 1, .50], cellLoc="center", edges="open")
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for r, (_, _, col, _) in enumerate(arms, 1):
            table[r, 0].get_text().set_color(col)
        ax.set_xticks(range(3), list(map(str, offers)))
        ax.set_xlabel("Fixed decoder Q budget")
        ax.set_title(label)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
        ax.margins(x=.19, y=.28)
    fig.suptitle(title, fontweight="bold")
    fig.subplots_adjust(left=.06, right=.98, top=.78, bottom=.43, wspace=.26)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.928),
               ncol=4, frameon=False)
    fig.text(.5,.035, f"Historical references: capped IBS and Live. Native at Q256 (different budget): "
             f"{native['correct']}/90, {native['macro_TPF']:.3f} TPF, {100*native['pooled_TE']:.2f}% efficiency.",
             ha="center", fontsize=9)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summary", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--title", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--eos-open", action="store_true")
    mode.add_argument("--half-window", action="store_true")
    mode.add_argument("--fill-head", action="store_true")
    mode.add_argument("--paid-resample", action="store_true")
    mode.add_argument("--admission", action="store_true", help="Plot two MASK admission thresholds and matched IBS")
    mode.add_argument("--dirty-edit", action="store_true", help="Plot already-paid edits vs refresh only and archived IBS")
    mode.add_argument("--quarantine", action="store_true", help="Plot all confirmed fixed offers on frozen 90")
    mode.add_argument("--llada-frontier", action="store_true", help="Input is the directory of Q4/Q8/Q16 confirmations")
    mode.add_argument("--admission-family", action="store_true", help="Five fixed LLaDA offers; requires validated Q64 two-block receipts")
    mode.add_argument("--paid-family", action="store_true", help="Input is the directory of Q32/Q64/Q128 paid-row confirmations")
    mode.add_argument("--residency-family", action="store_true", help="Full or partial residence; needs all three frozen-90 results")
    args = ap.parse_args()
    if args.admission_family:
        plot_admission_family(args.summary,args.title,args.output)
    elif args.llada_frontier:
        plot_llada_frozen(args.summary, args.title, args.output)
    elif args.paid_family or args.residency_family:
        plot_paid_family(args.summary, args.title, args.output, residency=args.residency_family)
    else:
        data = json.loads(args.summary.read_bytes())
        if args.quarantine:
            plot_quarantine(data, args.title, args.output)
        else:
            if args.dirty_edit:
                ref = args.summary.with_name(f"llada-q{data['q']}-admission90.json")
                ibs = json.loads(ref.read_bytes())["cohorts"]
                mapping = dict(full="all90", original30="original30", new60="new60", external84="outside84")
                paired = {k: {**data["cohorts"][v]["arms"], "ibs": ibs[k]["ibs"]} for k, v in mapping.items()}
                assert all(r["control"]["requests"] == r["edit"]["requests"] == r["ibs"]["n"] for r in paired.values())
                data = {"cohorts": paired}
            plot(data, args.title, args.output, eos_open=args.eos_open, half_window=args.half_window,
                 fill_head=args.fill_head, paid_resample=args.paid_resample, admission=args.admission,
                 dirty_edit=args.dirty_edit)
