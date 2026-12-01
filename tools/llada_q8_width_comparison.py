"""Compare the same frozen LLaDA Q8 requests across the three successor widths."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ROOT / "experiments/t2t/serving_slots/controls"
PARTS = {"original30": range(30), "new60": range(30, 90), "frozen90": range(90)}
WIDTHS = {"strict8": 8, "opening16": 16, "opening32": 32}
MANIFEST = ROOT / "benchmarks/frozen90/manifest.json"


def check(condition, why):
    if not condition:
        raise ValueError(why)


def summarize(rows):
    n, f, q, over = (sum(row[k] for row in rows) for k in ("N", "F", "Q", "over"))
    return dict(requests=len(rows), correct=sum(row["correct"] for row in rows),
                N=n, F=f, Q=q, macro_TPF=mean(row["N"]/row["F"] for row in rows),
                TE=n/q, mean_Q=q/f, peak=max(row["peak"] for row in rows), over=over)


def delta(base, trial, ids):
    gains, losses, per_case = [], [], {}
    for i in ids:
        a, b = base[i], trial[i]
        if a["correct"] < b["correct"]:
            gains.append(i)
        if a["correct"] > b["correct"]:
            losses.append(i)
        per_case[i] = {k: b[k]-a[k] for k in ("N", "F", "Q", "over")}
        per_case[i]["tpf"] = b["N"]/b["F"]-a["N"]/a["F"]
    return dict(gains=gains, losses=losses,
                fewer_F=sum(r["F"] < 0 for r in per_case.values()),
                fewer_Q=sum(r["Q"] < 0 for r in per_case.values()),
                delta={k: sum(r[k] for r in per_case.values()) for k in ("N", "F", "Q", "over")},
                macro_TPF_delta=mean(r["tpf"] for r in per_case.values()),
                TE_delta=summarize([trial[i] for i in ids])["TE"]-summarize([base[i] for i in ids])["TE"],
                per_case=per_case)


def compare(arms, tasks, part):
    ids = PARTS[part]
    check(set(arms) == set(WIDTHS) and len(tasks) == 90, "wrong registered arms or manifest")
    for name, rows in arms.items():
        for i in ids:
            check(i in rows, f"{name} missing {i}")
            r, t = rows[i], tasks[i]
            check((i, t["task_id"], t["seed"]) == (t["index"], r["task_id"], r["seed"]),
                  f"{name} frozen request mismatch {i}")
            check(type(r["correct"]) is bool and type(r["N"]) is int and r["N"] >= 0
                  and all(type(r[k]) is int and r[k] > 0 for k in ("F", "Q", "peak"))
                  and r["peak"] <= (8 if name == "strict8" else 8 + WIDTHS[name])
                  and r["F"] <= r["Q"] <= r["F"]*r["peak"]
                  and type(r["over"]) is int and 0 <= r["over"] <= r["Q"]
                  and (r["peak"] > 8) == (r["over"] > 0), f"invalid {name} bill {i}")
    return dict(
        metrics={name: summarize([r[i] for i in ids]) for name, r in arms.items()},
        paired={f"{b}_minus_{a}": delta(arms[a], arms[b], ids) for a, b in (
            ("strict8", "opening16"), ("opening16", "opening32"), ("strict8", "opening32"))})


def read_compact(path):
    obj = json.loads(path.read_bytes())
    return {int(i): r for i, r in obj["cases"].items()}


def compact_strict(path):
    data = path.read_bytes()
    audit = json.loads(data)
    check(audit["complete90"] and not audit["errors"] and not any(audit["missing"].values())
          and set(audit["cases"]) == {str(i) for i in range(90)}, "strict audit incomplete")
    cases = {}
    for index, r in audit["cases"].items():
        h = {int(k): v for k, v in r["widths"].items()}
        check(r["official_rescore_verified"] and r["native_prompt_verified"]
              and r["offer"] == 8 and r["mode"] == "strict" and 0 < min(h) <= max(h) == r["peak"] <= 8
              and sum(h.values()) == r["F"] and sum(k*v for k,v in h.items()) == r["Q"],
              f"strict history widths or rescore {index}")
        cases[index] = {k:r[k] for k in ("task_id","seed","N","F","Q","peak","correct","raw_sha256")}
        cases[index]["over"] = 0
    return dict(cases=cases, audit_sha256=sha256(data).hexdigest())


def baseline(part):
    with (CONTROLS/"fixed-family-references.csv").open() as src:
        entry, = [r for r in csv.DictReader(src) if
                  (r["model"], r["method"], r["budget"], r["cohort"]) == (
                      "llada21", "ibs", "8",
                      {"frozen90": "all-0-89", "original30": "original-0-29", "new60": "added-30-89"}[part])]
    return dict(requests=int(entry["requests"]), correct=int(entry["correct"]),
                macro_TPF=float(entry["macro_TPF"]), TE=float(entry["efficiency"]),
                N=int(entry["N"]), F=int(entry["F"]), Q=int(entry["decoder_Q"]),
                mean_Q=float(entry["mean_decoder_Q"]), peak=int(entry["max_decoder_Q"]))


def plot(doc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    main = doc["frozen90"]
    x = list(range(len(WIDTHS)))
    for ax, (metric, title, scale, fmt) in zip(axes, [
            ("correct", "Correct out of 90", 1, ".0f"),
            ("macro_TPF", "Mean request TPF", 1, ".3f"),
            ("TE", "Token efficiency (%)", 100, ".2f")]):
        values = [main["metrics"][arm][metric]*scale for arm in WIDTHS]
        ref = main["capped_ibs"][metric]*scale
        ax.plot(x, values, marker="o", color="#086e65", lw=2, label="Live")
        ax.axhline(ref, ls="--", color="#80552a", lw=1.4, label="Capped IBS: "+format(ref,fmt))
        for j, val in enumerate(values):
            ax.annotate(format(val,fmt), (j,val), ha="center",
                        xytext=(0,8), textcoords="offset points", fontsize=9, color="#064e49")
        ax.set(title=title, xticks=x, xticklabels=["8 (strict)", "16", "32"],
               xlabel="First-opening width", xlim=(-.2,2.2))
        ax.margins(y=.38)
        ax.grid(axis="y", alpha=.15)
        ax.legend(loc="lower center", bbox_to_anchor=(.5,-.45), ncol=2, fontsize=8, frameon=False)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("LLaDA 2.1  |  Rolling Q8, frozen 90 requests", fontsize=14)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("strict", type=Path)
    ap.add_argument("half", type=Path, nargs="?")
    ap.add_argument("--compact-strict", action="store_true", help="Export bills only from a sealed strict audit.")
    ap.add_argument("--cohort", choices=PARTS, default="frozen90")
    ap.add_argument("--plot", type=Path, help="Numeric frozen90 plot; requires --cohort frozen90.")
    args = ap.parse_args()
    if args.compact_strict:
        check(args.half is None and not args.plot, "compact only takes strict audit")
        print(json.dumps(compact_strict(args.strict), indent=2, allow_nan=False))
        ap.exit()
    check(args.half is not None, "comparison needs half-opening receipt")
    arms = dict(strict8=read_compact(args.strict), opening16=read_compact(args.half),
                opening32=read_compact(CONTROLS/"fixed-request-comparison/llada-full-admission-q8-frozen90.json"))
    tasks = json.loads(MANIFEST.read_bytes())["samples"]
    names = PARTS if args.cohort == "frozen90" else [args.cohort]
    doc = {p: {**compare(arms, tasks, p), "capped_ibs": baseline(p)} for p in names}
    if args.plot:
        check(args.cohort == "frozen90", "plot requires frozen90")
        plot(doc, args.plot)
    print(json.dumps(doc, indent=2, allow_nan=False))
