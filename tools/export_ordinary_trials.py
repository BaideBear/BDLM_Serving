"""Reduce sealed fixed-request trials on the results host without exporting answers."""
import argparse
from fractions import Fraction
from pathlib import Path

from export_coverage_grid import load, sha
import json


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


GROUPS = {"all90": range(90), "original30": range(30), "new60": range(30, 90)}


def metrics(rows, arm, qkey):
    x = [r[arm] for r in rows]
    n, f, q = (sum(a[k] for a in x) for k in ("N", "F", qkey))
    return dict(n=len(x), correct=sum(a["correct"] for a in x), N=n, F=f, decoder_Q=q,
                macro_TPF=float(sum(Fraction(a["N"], a["F"]) for a in x)/len(x)),
                pooled_TE=n/q)


def compare(rows, arm, reference):
    return {k: [r["index"] for r in rows if bool(r[arm]["correct"]) == good and
                bool(r[reference]["correct"]) != good] for k, good in (("gained", True), ("lost", False))}


def sealed_counts(agg, sealed, te_key):
    require(all(agg[k] == sealed[k] for k in ("correct", "N", "F")) and
            abs(agg["macro_TPF"]-sealed["macro_TPF"]) < 1e-11 and
            abs(agg["pooled_TE"]-sealed[te_key]) < 1e-12, "cohort aggregate drift")


def llada(root):
    p = root/"compact-verified.json"
    s = load(p)
    regs = {lane: load(root/lane/"registration.json") for lane in ("H0", "H4")}
    data = {}
    for q in (32, 64):
        tier = s["tiers"][str(q)]
        rows = sorted(tier["rows"], key=lambda r: r["index"])
        require([r["index"] for r in rows] == list(range(90)), "missing or duplicate case")
        datasets = {}
        for r in rows:
            i = r["index"]
            lane, = (k for k, reg in regs.items() if r["gpu"] == reg["gpu"] and
                     [q, i] in reg["gates"] + reg["confirm"])
            raw = root/lane/f"q{q}-{i:02d}.json"
            require(sha(raw) == r["sha"], "raw case digest drift")
            case = load(raw)
            x, trace = case["actual"], case["actual"]["trace"]
            datasets.setdefault(x["dataset"], []).append(r)
            require(case["native_sha"] == regs[lane]["baselines"]["native"][str(i)] and
                    all(x[k] == v for k, v in r["actual"].items()) and
                    x["index"] == i and x["q"] == q and
                    [e["actual_q"] for e in trace] == [len(e["absolute_positions"]) for e in trace] and
                    x["F"] == len(trace) and 0 < x["max_decoder_Q"] <= q and
                    x["decoder_Q"] == x["Q"] == sum(e["actual_q"] for e in trace) and
                    r["dual_F"] == sum(e["head_q"] > 0 and e["tail_q"] > 0 for e in trace),
                    "case identity or forward bill drift")
        groups = {}
        for label, ids in GROUPS.items():
            subset = [rows[i] for i in ids]
            arms = {a: metrics(subset, a, "Q") for a in ("actual", "flow", "native")}
            for a, v in arms.items():
                sealed = tier["cohorts"][label][a]
                sealed_counts(v, sealed, "pooled_TE")
                require(v["decoder_Q"] == sealed["Q"], "wrong decoder Q")
            groups[label] = dict(arms=arms,
                                 vs={a:compare(subset, "actual", a) for a in ("flow", "native")},
                                 trials_with_dual=sum(r["dual_F"] > 0 for r in subset),
                                 dual_F=sum(r["dual_F"] for r in subset),
                                 openings=sum(r["openings"] for r in subset),
                                 drains=sum(r["drains"] for r in subset),
                                 failures=[r["index"] for r in subset if r["actual"]["failure"]])
        require((groups["all90"]["dual_F"] > 0) == (q == 64), "incorrect joint exposure")
        require(set(datasets) == {"gsm8k", "math500", "humaneval"} and
                all(len(v) == 30 for v in datasets.values()), "dataset coverage drift")
        groups["by_dataset"] = {k:{a:metrics(v, a, "Q") for a in ("actual", "flow", "native")}
                                for k, v in datasets.items()}
        data[str(q)] = groups
    return dict(source=root.name, source_sha256=sha(p), fixed_budget_only=True,
                registrations={k:sha(root/k/"registration.json") for k in regs}, tiers=data)


def gemma_rng(root):
    p = root/"verified90.json"
    s = load(p)
    rows = sorted(s["rows"], key=lambda r: r["index"])
    require(s["physical_verified"] and s["registration"] == sha(root/"registration.json")
            and s["pairs"] == 90 and [r["index"] for r in rows] == list(range(90))
            and load(root/"registration.json")["q"] == 128, "incomplete RNG result")
    for r in rows:
        require(sha(root/r["raw"]) == r["raw_sha256"], "corrupt RNG pair")
        for a in ("seeded", "continuous"):
            v = r[a]
            require(v["F"] == v["decoder_F"] + v["encoder_F"] and
                    0 < v["decoder_Q"] <= 128*v["decoder_F"], "inconsistent RNG bill")
    groups = {}
    for label, ids in GROUPS.items():
        subset = [rows[i] for i in ids]
        sealed = s["cohorts"]["added60" if label == "new60" else label]
        arms = {a:metrics(subset, a, "decoder_Q") for a in ("seeded", "continuous")}
        for a, v in arms.items():
            sealed_counts(v, sealed[a], "TE")
        gains = compare(subset, "continuous", "seeded")
        require(gains == {"gained": sealed["rescued"], "lost": sealed["lost"]}, "RNG pair drift")
        groups[label] = dict(arms=arms, vs_seeded=gains, exposed=sealed["exposed"],
                             different_outputs=len(sealed["id_diff"]))
    return dict(source=root.name, source_sha256=sha(p), registration=s["registration"],
                selected=s["selected"], historical_exact=s["historical_exact"], cohorts=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", choices=("llada", "gemma_rng"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(json.dumps({"llada":llada, "gemma_rng":gemma_rng}[args.trial](args.root), indent=2))
