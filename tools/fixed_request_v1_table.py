"""Make the fixed-release comparison from formal receipts, never from pilots."""
import csv
import json
from math import isclose
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[1] / "experiments/t2t/serving_slots/ordered_p"
RESULTS = BASE / "fixed_request_v1_results"
OFFERS = {"llada21": (4,8,16,32,64), "gemma": (32,64,128,256,512)}
NAMES = {"llada21": "LLaDA 2.1", "gemma": "DiffusionGemma"}
GROUPS = {"all90": 90, "original30": 30, "new60": 60}
GEMMA = "79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655"
LLADA = "a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8"
PANEL = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def release_rows(folder):
    points = {}
    for p in sorted(folder.glob("*-complete.json")):
        data = json.loads(p.read_bytes())
        if data.get("schema") == "gemma-combined-h4-complete-v1":
            q = data["q"]
            need(q in (256,512) and data["formal"] is True and len(set(data["cases"])) == 90
                 and data["version"]["request_sha256"] == GEMMA
                 and data["version"]["samples_sha256"] == PANEL, p.name)
            tables = {("gemma",q): {g:x["combined"] for g,x in data["cohorts"].items()}}
        elif data.get("protocol") == "llada-fixed-small-eos-release90-v1":
            need(data["formal"] is True and data["candidate"] == LLADA and data["samples_sha256"] == PANEL
                 and set(data["tiers"]) == {"4","8","16"}, p.name)
            tables = {("llada21",int(q)): t for q,t in data["tiers"].items()}
        elif data.get("protocol") in ("llada-combined-a800-v1", "llada-combined-mixed-device-v1"):
            # The reducer emits small probes as well. Only its two full tiers are eligible.
            if data["protocol"] == "llada-combined-mixed-device-v1":
                counts = {f"{lane}/Q{q}": n for q in (32,64)
                          for lane,n in (("A0",17),("A1",23),("A2",22),("A3",22),("H4",6))}
                counts.update({k:1 for k in ("A0/Q4","A0/Q8","A1/Q4","A1/Q8","A2/Q16","A3/Q16")})
                need(data["scope"] == "all" and data["candidate"] == LLADA
                     and data["samples_sha256"] == PANEL and data["by_device_offer"] == counts
                     and (data["case_count"], data["large_case_count"], data["small_probe_count"]) == (186,180,6)
                     and bool(re.fullmatch(r"[0-9a-f]{64}", data["audit_sha256"]))
                     and set(data["tiers"]) == {"4","8","16","32","64"}, p.name)
            tables = {("llada21",q): {g:dict(x["pairs"]["fixed:combined"]["candidate"],
                       cases=x["pairs"]["fixed:combined"]["cases"]) for g,x in data["tiers"][str(q)].items()}
                      for q in (32,64)}
        elif data.get("protocol") == "gemma-combined-sparse-q128-h0-standalone-v1":
            need(data["q"] == 128 and data["gpu"] == "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb"
                 and data["measured_cases"] == 90 and data["pairs"] == 0
                 and data["equality_to_parent"] == "not tested"
                 and data["registration_sha256"] == "e54b33988c2c3632281a949a4f60aeb2802f59a9ba10b6988f8b5d25644ee1e0"
                 and data["sources"] == "8afddb07a53906f8006575703ebf4343e400975d73fd7571a784df3a4a7e5c8a"
                 and set(data["cases_sha256"]) == {str(i) for i in range(90)}
                 and len(set(data["cases_sha256"].values())) == 90, p.name)
            tables = {("gemma",128): data["cohorts"]}
        elif "pairs_sha256" in data and "source_manifest" in data:
            q = data["q"]
            need(q in (32,64,128) and len(data["pairs_sha256"]) == 64 and data["gpu"] ==
                 "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb" and data["source_manifest"] ==
                 "a322af01e7bd6e107f8e61a936a938c02951d725c6860e953ebbdf6e710b8b8b", p.name)
            tables = {("gemma",q): data["cohorts"]}
        else:
            raise ValueError("Unrecognized formal protocol: "+p.name)
        for (model,q), table in tables.items():
            need(set(table) == set(GROUPS), p.name)
            for g,x in table.items():
                n, rows = GROUPS[g], x.get("decoder_Q", x.get("Q"))
                eff = x.get("decoder_TE", x.get("TE"))
                tpf = x.get("macro_TPF", x.get("TPF"))
                key = model, q, g
                need(key not in points and x.get("cases", x.get("n")) == n and 0 <= x["correct"] <= n
                     and 0 < tpf <= q and rows > 0 and x["F"] > 0 and isclose(eff,x["N"]/rows), p.name)
                df = x["decoder_F"] if model == "gemma" else x["F"]
                ef = x["encoder_F"] if model == "gemma" else 0
                need(df > 0 and ef >= 0 and df+ef == x["F"] and df <= rows <= q*df, p.name)
                points[key] = dict(n=n, correct=x["correct"], tpf=tpf, te=eff, source=p.name,
                                   N=x["N"], F=x["F"], decoder_F=df, encoder_F=ef, decoder_Q=rows)
    return points


def baseline_rows(matrix):
    refs = {}
    with matrix.open() as f:
        for r in csv.DictReader(f):
            if r["method"] not in ("Native", "IBS nominal", "IBS capped", "Flow W1/W2"):
                continue
            key = r["model"], int(r["q_offer"]), r["cohort"], r["method"]
            need(key not in refs and int(r["n"]) == GROUPS[key[2]], f"invalid baseline: {key}")
            refs[key] = dict(correct=int(r["correct"]), n=int(r["n"]), tpf=float(r["macro_TPF"]),
                             te=float(r["pooled_decoder_TE"]))
    return refs


def large_contrasts(folder):
    files = [p for p in folder.glob("*-complete.json")
             if json.loads(p.read_bytes()).get("protocol") == "llada-combined-mixed-device-v1"]
    if not files:
        return []
    need(len(files) == 1, "ambiguous large-tier receipt")
    tiers = json.loads(files[0].read_bytes())["tiers"]
    lines = ["## LLaDA: paired EOS and writeback ablations", "",
             "All contrasts use all 90 questions. Quality flips are gains/losses; deltas "
             "are treatment minus control. TPF is a per-question macro mean; F and "
             "decoder Q are pooled counts. A token edited during writeback is not a new delivered token.", "",
             "| Q | Single change | Quality flips | Δ macro TPF | Δ decoder TE (pp) | Δ delivered N | Δ F | Δ decoder Q |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for q, key, label in ((32,"fixed:combined","Paid EOS"),
                          (64,"fixed:paid","Paid EOS, no writeback sampling"),
                          (64,"wb:combined","Paid EOS, writeback sampling on"),
                          (64,"fixed:wb","First writeback T2T, paid EOS off"),
                          (64,"paid:combined","First writeback T2T, paid EOS on")):
        v = tiers[str(q)]["all90"]["pairs"][key]
        a,b = v["control"],v["candidate"]
        wins,losses = len(v["rescued"]),len(v["lost"])
        need(v["cases"] == 90 and b["correct"]-a["correct"] == wins-losses and
             v["TPF_up"]+v["TPF_down"]+v["TPF_equal"] == 90 and
             isclose(b["macro_TPF"]-a["macro_TPF"], v["mean_delta_TPF"], abs_tol=1e-12),
             f"inconsistent paired contrast Q{q} {key}")
        lines.append(f"| {q} | {label} | {wins}/{losses} | {v['mean_delta_TPF']:+.3f} "
                     f"| {100*(b['decoder_TE']-a['decoder_TE']):+.2f} | {b['N']-a['N']:+,} "
                     f"| {b['F']-a['F']:+,} | {b['Q']-a['Q']:+,} |")
    return lines+["", f"[Full paired data and cohort splits]({files[0].name}).", ""]


def q64_baseline_contrasts(folder, pts, refs):
    path = folder / "llada-q64-paired-baselines.json"
    if not path.exists():
        return []
    evidence = json.loads(path.read_bytes())
    lines = ["## LLaDA Q64: what changes on the same requests?", "",
             "Fixed v1 vs each reference. Identical input token IDs and seeds, not necessarily "
             "identical hardware. Quality counts are questions that only one method got right.", "",
             "| Reference | Cohort | Only v1 / only reference | TPF higher / tied / lower |",
             "|---|---|---:|---:|"]
    for key, label, method in (("ibs_C64","Original IBS C64","IBS nominal"),
                               ("flow_W2","Original Flow W2","Flow W1/W2")):
        for g in GROUPS:
            p = evidence["comparisons"][key][g]
            rowkey = "llada21",64,g
            for arm, published in ((p["fixed"], pts[rowkey]), (p["reference"], refs[(*rowkey,method)])):
                need(arm["correct"] == published["correct"] and isclose(arm["macro_TPF"],published["tpf"])
                     and isclose(arm["pooled_TE"],published["te"]), f"Q64 {key} {g} disagrees with main table")
            need(p["TPF_up"] + p["TPF_tied"] + p["TPF_down"] == p["n"] == GROUPS[g] and
                 p["both_correct"] + p["only_v1"] == p["fixed"]["correct"] and
                 p["both_correct"] + p["only_reference"] == p["reference"]["correct"] and
                 sum(p[k] for k in ("both_correct","both_wrong","only_reference","only_v1")) == p["n"],
                 f"inconsistent outcome directions: Q64 {key} {g}")
            lines.append(f"| {label} | {g} | {p['only_v1']} / {p['only_reference']} "
                         f"| {p['TPF_up']} / {p['TPF_tied']} / {p['TPF_down']} |")
    panel = evidence["comparisons"]
    flow = panel["flow_W2"]["all90"]["reference"]
    fixed = panel["flow_W2"]["all90"]["fixed"]
    ibs = panel["ibs_C64"]["all90"]["reference"]
    h4 = panel["flow_W2"]["same_H4"]
    return lines+["", f"The two-block Flow reference used {flow['mean_Q_per_F']:.2f} decoder rows per forward, "
                  f"v1 used {fixed['mean_Q_per_F']:.2f}, and single-block IBS used {ibs['mean_Q_per_F']:.2f}. Thus the IBS comparison "
                  "matches an upper limit, not the actual work performed. Against Flow, v1 "
                  f"used {fixed['F']-flow['F']:,} more forwards while delivering {flow['N']-fixed['N']:,} fewer tokens. "
                  f"Only the {h4['n']} H4 Flow pairs are certified same-card (TPF: {h4['TPF_up']} higher, "
                  f"{h4['TPF_tied']} tied, {h4['TPF_down']} lower). "
                  f"[Sealed paired counts and bills]({path.name}).", ""]


def gemma_dense_contrasts(folder, pts, refs):
    path = folder / "gemma-dense-paired-baselines.json"
    if not path.exists():
        return []
    impact = json.loads(path.read_bytes())["comparisons"]
    lines = ["## Gemma: paired full-block and two-block comparisons", "",
             "Same frozen tasks, seeds and prefill lengths; not a hardware-controlled speed test. "
             "None of the three original references retained prompt IDs; the fixed arm's input "
             "digests match the reconstructed processor inputs. "
             "All differences are v1 minus reference. The length, decoder-F and encoder-F "
             "terms sum to the mean per-request TPF difference before rounding; they describe "
             "the bills and do not identify a causal change in the algorithm.", "",
             "| Offer | Reference | Only v1 / only ref correct | TPF higher / tied / lower | "
             "Median TPF difference | Mean TPF difference | Length / decoder-F / encoder-F terms |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    tail = []
    for q, key, label, method in ((256,"native","Native","Native"), (512,"flow_W2","Flow W2","Flow W1/W2"),
                                  (512,"ibs_C512","IBS (nominal)","IBS nominal")):
        contrast = impact[f"Q{q}_vs_{key}"]
        need(contrast["reference_prompt_ids_verified"] == 0 and
             contrast["task_seed_prefill_length_verified"] == 90,
             f"Gemma Q{q} {label} input evidence changed; update report wording")
        for cohort, size in GROUPS.items():
            d = contrast["cohorts"][cohort]
            release, ref = pts["gemma",q,cohort], refs["gemma",q,cohort,method]
            for arm, target in ((d["fixed"],release),(d["reference"],ref)):
                need(arm["correct"]==target["correct"] and isclose(arm["macro_TPF"],target["tpf"]) and
                     isclose(arm["pooled_TE"],target["te"]), f"Gemma Q{q} {label} {cohort} reference drift")
            delta = d["macro_delta"]
            need(sum(d[k] for k in ("TPF_up","TPF_down","TPF_tied"))==d["n"]==size and
                 d["only_fixed"]-d["only_reference"]==release["correct"]-ref["correct"] and
                 isclose(delta["total"],release["tpf"]-ref["tpf"],abs_tol=1e-10) and
                 isclose(delta["total"],sum(delta[k] for k in ("length","decoder","encoder")),abs_tol=1e-10),
                 f"inconsistent Gemma Q{q} paired accounting")
        d = contrast["cohorts"]["all90"]
        delta = d["macro_delta"]
        lines.append(f"| {q} | {label} | {d['only_fixed']} / {d['only_reference']} | {d['TPF_up']} / "
                     f"{d['TPF_tied']} / {d['TPF_down']} | {d['median_delta_TPF']:+.3f} | {delta['total']:+.3f} | "
                     f"{delta['length']:+.3f} / {delta['decoder']:+.3f} / {delta['encoder']:+.3f} |")
        longest = contrast["cohorts"]["longest_reference_23"]
        rest = contrast["cohorts"]["remaining_67"]
        share = contrast["longest_23_share_of_negative_delta"]
        frac = f"{share:.1%}" if share is not None else "no negative deltas"
        tail.append(f"| {q} | {label} | {longest['macro_delta']['total']:+.3f} | {rest['macro_delta']['total']:+.3f} | "
                    f"{rest['TPF_up']} / {rest['TPF_tied']} / {rest['TPF_down']} | {frac} |")
    flow_exact = impact["Q512_vs_flow_W2"]["cohorts"]["identical_output_ids"]
    return lines+["", "Length split uses the 23 longest *reference* outputs (N), breaking ties by frozen index. "
                  "The last column counts only deficits, not the net after gains on other requests.", "",
                  "| Offer | Reference | Mean difference, longest 23 | Mean difference, other 67 | "
                  "TPF higher / tied / lower, other 67 | Share of total deficits from longest 23 |",
                  "|---:|---|---:|---:|---:|---:|", *tail, "",
                  f"Fixed Q512 and Flow W2 produced identical output token IDs on {flow_exact['n']} requests. "
                  f"Even within these pairs, fixed Q512 had higher TPF on {flow_exact['TPF_up']}, "
                  f"tied on {flow_exact['TPF_tied']}, and had lower TPF on {flow_exact['TPF_down']} "
                  f"(mean difference {flow_exact['macro_delta']['total']:+.3f}).", "",
                  f"[Cohort counts, decoder and encoder bills, and input fingerprints]({path.name}).", ""]


def render(folder=RESULTS, matrix=BASE/"paired_results/matrix.csv"):
    pts = release_rows(folder)
    refs = baseline_rows(matrix)
    lines = ["# Fixed Request v1: frozen 90", "",
             "Each cell is **correct / cases · macro TPF · decoder token efficiency**. "
             "Pending means no formal release receipt is included, not zero or a reused parent score.",
             "", "IBS at 2B is the archived **nominal** IBS point. It is not a new hard-cap run. "
             "Native and Flow are shown only at their actual budgets. No wall-clock claims.", "",
             "For [Gemma IBS with offered Q512](gemma-ibs-q512-width-audit.json), all 1,481 "
             "measured decoder calls used 1–256 rows; none entered a second block. A ceiling of "
             "512 would not have intervened on this panel. For [original LLaDA IBS C64]"
             "(../../controls/frontier-window/llada-ibs64-width90.json), all 14,004 generation "
             "forwards used at most 32 rows in a single physical block. The run had no hard-cap "
             "flag, but a ceiling of 64 would not have clipped any observed call. The failed "
             "request (#75) remains in the denominator. This is independent of the "
             "[separate hard-capped Q32 run](../llada_ibs_2b_saturation_evidence.json).", "",
             "The new Gemma Q128 run measures the fixed candidate alone. Its earlier parent comparison "
             "stopped before candidate execution: the old driver asserted p=1/8, not the registered p=1/4. "
             "After correcting that audit assertion, the [unaltered parent closing module]"
             "(../gemma_combined_sparse_q128_parent.md) accepted only Q32 and Q64. It made no decoder calls "
             "at Q128. No parent equivalence is claimed for this tier.", "",
             "![Fixed-budget curves and exact values for the frozen 90 tasks](fixed-budget-90.png)", "",
             "Rebuild from the repository root: `python -m tools.fixed_request_v1_table --plot` "
             "(plotting requires matplotlib).", ""]
    if ("llada21",64,"all90") in pts and any(
            json.loads(path.read_bytes()).get("protocol") == "llada-combined-mixed-device-v1"
            for path in folder.glob("*-complete.json")):
        lines += ["LLaDA Q32 and Q64 each contain 84 A800 and 6 H800 requests. Every contrast "
                  "uses the same physical card for both arms of a given question. The six "
                  "additional small-tier probes do not enter either score.", ""]
    def fmt(x):
        return f"{x['correct']}/{x['n']} · {x['tpf']:.3f} · {100*x['te']:.2f}%"
    for group in GROUPS:
        lines.extend([f"## {group}", "", "| Model | Fixed Q | Release | Optimus IBS | Native | FlowBlock |",
                      "|---|---:|---|---|---|---|"])
        for model,qs in OFFERS.items():
            for q in qs:
                k = model,q,group
                row = pts.get(k)
                ref = lambda method: fmt(refs[(*k,method)]) if (*k,method) in refs else "—"
                ibs = "IBS nominal" if q == qs[-1] else "IBS capped"
                lines.append(f"| {NAMES[model]} | {q} | "
                             + (f"[{fmt(row)}]({row['source']})" if row else "Pending")
                             + f" | {ref(ibs)} | {ref('Native')} | {ref('Flow W1/W2')} |")
        lines.append("")
    lines.extend(["## Offered vs measured decoder work", "",
                  "All 90, excluding prompt prefill. Mean rows = actual decoder Q / decoder "
                  "forwards. Budget use is mean rows / offered Q, not token efficiency or GPU "
                  "utilization. Generation encoder calls enter TPF but not the decoder-row average.", "",
                  "| Model | Offered Q | Delivered N | Decoder forwards | Encoder forwards | Actual decoder Q | Mean rows | Budget use |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for model, slots in OFFERS.items():
        for q in slots:
            x = pts.get((model,q,"all90"))
            if x:
                mean_rows = x["decoder_Q"]/x["decoder_F"]
                lines.append(f"| {NAMES[model]} | {q} | {x['N']:,} | {x['decoder_F']:,} | "
                             f"{x['encoder_F']:,} | {x['decoder_Q']:,} | {mean_rows:.2f} | {mean_rows/q:.2%} |")
    lines.append("")
    lines.extend(q64_baseline_contrasts(folder, pts, refs))
    lines.extend(gemma_dense_contrasts(folder, pts, refs))
    lines.extend(large_contrasts(folder))
    return "\n".join(lines)


def plot(folder=RESULTS, matrix=BASE/"paired_results/matrix.csv"):
    """Adjacent measured slots only; a missing receipt breaks the line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pts, refs = release_rows(folder), baseline_rows(matrix)
    styles = (
        ("Release", "Fixed v1", "#087455", "o", "-"),
        ("IBS capped", "IBS (cap)", "#315ba6", "s", "--"),
        ("IBS nominal", "IBS (nom.)", "#315ba6", "s", "none"),
        ("Native", "Native", "#493654", "D", "none"),
        ("Flow W1/W2", "Flow W1/W2", "#bb5c13", "^", "--"),
    )
    metrics = (("correct", "Correct / 90", 1, ".0f"), ("tpf", "Tokens per forward", 1, ".2f"),
               ("te", "Decoder token efficiency (%)", 100, ".2f"))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.8))
    fig.subplots_adjust(top=.855, bottom=.205, hspace=.96, wspace=.34, left=.085, right=.98)
    fig.suptitle("Fixed Request v1  |  frozen 90", x=.085, y=.98, ha="left", fontsize=19)
    handles = [Line2D([], [], color=c, marker=m, ls=ls, markerfacecolor="white" if
                      name == "IBS nominal" else c, label=label) for name,label,c,m,ls in styles]
    fig.legend(handles=handles, ncol=5, loc="upper left", bbox_to_anchor=(.078,.945), frameon=False)
    for i, (model, slots) in enumerate(OFFERS.items()):
        for ax, (metric, title, scale, fmt) in zip(axes[i], metrics):
            cells = []
            for method, _, color, marker, ls in styles:
                values = []
                for q in slots:
                    r = pts.get((model,q,"all90")) if method == "Release" else refs.get((model,q,"all90",method))
                    if method == "IBS nominal" and q != slots[-1] or method == "IBS capped" and q == slots[-1]:
                        r = None
                    values.append(float("nan") if r is None else scale*r[metric])
                ax.plot(range(len(slots)), values, color=color, marker=marker, ls=ls,
                        markerfacecolor="white" if method == "IBS nominal" else color,
                        ms=7 if method == "Native" else 5, zorder=4 if method == "Release" else 2)
                cells.append(["-" if v != v else format(v,fmt) for v in values])
            ax.set_title(f"{NAMES[model]}  |  {title}", fontsize=10, loc="left")
            ax.set_xticks(range(len(slots)), [str(q) for q in slots])
            ax.set_xlim(-.5, len(slots)-.5)
            ax.grid(axis="y", alpha=.18)
            ax.spines[["right","top"]].set_visible(False)
            table = ax.table(cellText=cells, cellLoc="center", rowLabels=[s[1] for s in styles],
                             bbox=(0,-.62,1,.46))
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            for (row,col), cell in table.get_celld().items():
                cell.set_linewidth(0)
                if col == -1:
                    cell.get_text().set_color(styles[row][2])
    fig.text(.085,.022,"x: offered Q per request and forward. A dash means not measured or not applicable. "
             "IBS (nom.) at 2B is not hard-capped. Native is measured only at B.",fontsize=9)
    fig.savefig(folder/"fixed-budget-90.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="also regenerate the all90 budget figure")
    args = parser.parse_args()
    (RESULTS/"README.md").write_text(render(), encoding="utf-8")
    if args.plot:
        plot()
