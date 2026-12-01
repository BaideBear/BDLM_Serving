"""Account for an observed macro-TPF gap, without simulating either sampler."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
SLOTS = ROOT / "experiments/t2t/serving_slots"
ORDERED = SLOTS / "ordered_p"
PANEL = ROOT / "benchmarks/frozen90/manifest.json"


def check(cond, why):
    if not cond:
        raise ValueError(why)


def indexed(rows):
    by = {r["index"]: r for r in rows}
    check(len(rows) == len(by) == 90 and set(by) == set(range(90)), "incomplete or duplicate panel")
    return by


def parts(a, b):
    """Split N_a/F_a - N_b/F_b symmetrically in N and reciprocal F."""
    for r in (a, b):
        check(type(r["N"]) is int and r["N"] >= 0 and type(r["F"]) is int and r["F"] > 0
              and type(r["correct"]) is bool, "invalid receipt")
    n, m = a["N"], b["N"]
    u, v = 1/a["F"], 1/b["F"]
    length, forwards = (n-m)*(u+v)/2, (u-v)*(n+m)/2
    check(isclose(length+forwards, n*u-m*v, abs_tol=1e-10), "TPF split does not reconcile")
    return length, forwards


def describe(pairs):
    if not pairs:
        return {"count": 0}
    ns, fs = zip(*(parts(a, b) for a, b in pairs))
    return dict(count=len(pairs), tpf_gap=mean(a["N"]/a["F"]-b["N"]/b["F"] for a,b in pairs),
                length_component=mean(ns), forward_component=mean(fs),
                correct=[sum(r[j]["correct"] for r in pairs) for j in (0,1)],
                more_f=sum(a["F"]>b["F"] for a,b in pairs),
                median_delta_f=median(a["F"]-b["F"] for a,b in pairs))


def groups(pairs):
    return {k: describe(group) for k, group in {
        "all90": pairs, "original30": pairs[:30], "new60": pairs[30:],
        "both_correct": [(a,b) for a,b in pairs if a["correct"] and b["correct"]],
        "not_both_correct": [(a,b) for a,b in pairs if not(a["correct"] and b["correct"])]
    }.items()}


def pointwise_row_floor(pairs, q):
    """Minimum row cuts for each request to match its reference TPF, not their mean."""
    counts = Counter(cases=0, decoder_Q=0, cases_needing_cuts=0, cuts=0,
                     jointly_correct_needing_cuts=0, impossible_at_fixed_N_E=0)
    for a, b, encodes in pairs:
        check(q > 0 and a["Q"] > 0 and 0 <= encodes < a["F"] and b["F"] > 0
              and min(a["N"], b["N"]) >= 0, "invalid single-request bill")
        counts.update(cases=1, decoder_Q=a["Q"])
        if not b["N"]:
            continue
        # One or more decoder calls remain. Use integer arithmetic at ties.
        max_decoder_calls = (a["N"] * b["F"]) // b["N"] - encodes
        if max_decoder_calls < 1:
            counts["impossible_at_fixed_N_E"] += 1
            continue
        cut = max(0, a["Q"] - q * max_decoder_calls)
        if cut:
            counts.update(cases_needing_cuts=1, cuts=cut,
                          jointly_correct_needing_cuts=int(a["correct"] and b["correct"]))
    return dict(counts)


def load(path):
    return json.loads(path.read_bytes())


def close_routes(root):
    """Read the sealed n164 sources. Return only per-case counts and provenance."""
    compact = load(ORDERED / "paired_results/gemma-closing-small.json")
    all_routes = {}
    hashes = {}
    for point in compact["points"]:
        q = point["q"]
        sealed = root / point["source"]
        raw = sealed.read_bytes()
        check(sha256(raw).hexdigest() == point["sha256"], "closing seal drift")
        data = json.loads(raw)
        data = data["lanes"]["A2"] if q == 64 else data
        rows = indexed(data["rows"] if q == 32 else list(data["pairs"].values()))
        closed = indexed(point["rows"])
        paths = {} if q == 32 else {i: Path(r["raw_path"]) for i,r in rows.items()}
        tapes = {}
        for file in sorted(set(paths.values())):
            digest = sha256()
            with file.open("rb") as f:
                for line in f:
                    digest.update(line)
                    if not line.startswith(b"{"):
                        continue
                    x = json.loads(line)
                    if x.get("kind") != "arm" or x["treatment"] is not True:
                        continue
                    i = x["index"]
                    if paths.get(i) != file:
                        continue
                    check(i not in tapes, "duplicate run")
                    tr = x["trace"] if q == 64 else x["raw"]
                    events = tr["steps"] if q == 64 else tr["events"]
                    bill = x["out"] if q == 64 else x["raw"]
                    counted = Counter(e["route"] for e in events)
                    check(all(bill["route_F"].get(k,0) == counted.get(k,0)
                              for k in set(bill["route_F"])|set(counted)), "route counts differ")
                    widths = [n for role,n in tr["physical"] if role=="decoder"]
                    check(widths == [e["q"] for e in events]
                          and sum(widths) == closed[i]["on"]["Q"], "projection bill differs")
                    nt = closed[i]["on"]
                    check(all(bill[k] == nt[k] for k in ("N","F","correct")), "closing totals differ")
                    tapes[i] = counted
            hashes[str(file.relative_to(root))] = digest.hexdigest()
        out = []
        for i, r in sorted(rows.items()):
            arm = r["on" if q==32 else "treatment"]
            counts = dict(arm["route_F"] if q==32 else tapes[i])
            counts["encoder"] = arm["E" if q==128 else "encoder_F"]
            check(all(type(n) is int and n >= 0 for n in counts.values())
                  and sum(counts.values()) == arm["F"] == closed[i]["on"]["F"], "forward bill differs")
            check(set(counts) <= {"encoder","sparse","drain","verify","verify_paid","verify_paid_prefix"},
                  "new route requires explicit semantics")
            out.append(dict(index=i, roles=counts))
        all_routes[str(q)] = out
    return dict(schema="gemma-fused-roles-v1", panel=compact["samples_sha256"],
                compact_sha256=sha256((ORDERED/"paired_results/gemma-closing-small.json").read_bytes()).hexdigest(),
                raw_sha256=hashes, tiers=all_routes)


def ceilings(rows, refs, bills, q):
    """Accounting ceilings only: delete calls in the denominator, hold N fixed."""
    roles = {name:sum(r["roles"].get(name,0) for r in bills.values())
             for name in ("sparse","drain","verify","verify_paid","verify_paid_prefix","encoder")}
    means = {}
    for label, erased in [("verify_only",("verify",)), ("drain_only",("drain",)),
                          ("drain_and_verify",("drain","verify"))]:
        diffs = []
        for i, r in rows.items():
            s, b, fs = r["on"], refs[i]["IBS"], bills[i]["roles"]
            check(sum(fs.values()) == s["F"], "route count drift")
            left = s["F"] - sum(fs.get(k,0) for k in erased)
            check(left>0,"no valid ceiling")
            diffs.append(s["N"]/left-b["N"]/b["F"])
        means[label] = mean(diffs)
    ideal = []
    for i, r in rows.items():
        s, b = r["on"], refs[i]["IBS"]
        fewest = (s["Q"]+q-1)//q + bills[i]["roles"].get("encoder",0)
        check(0 < fewest <= s["F"], "actual work does not fit the fixed Q budget")
        ideal.append(s["N"]/fewest-b["N"]/b["F"])
    return dict(total_calls=roles, residual_tpf_gap_if_free=means,
                residual_tpf_gap_perfect_pack=mean(ideal))


def run():
    panel = load(PANEL)
    ids = indexed(panel["samples"])
    cm = ORDERED / "paired_results/gemma-closing-small.json"
    ib = ORDERED / "gemma_ibs_gap_squarter_input.json"
    ll = ORDERED / "paired_results/llada-joint-fallback-q64.json"
    fl = SLOTS / "controls/llada-flow-active-w2/compact.ndjson"
    c, ibs, llada = load(cm), load(ib), load(ll)
    check(panel["samples_sha256"] == c["samples_sha256"] == llada["samples_sha256"]
          == ibs["panel"]["samples_sha256"], "different panel")
    keys = ("dataset", "seed", "task_id")

    def identity(r, i):
        check(all(r[k] == ids[i][k] for k in keys), "different task or seed")

    results = {}
    routes_path = ORDERED/"paired_results/gemma-fused-roles.json"
    routes = load(routes_path)
    check(routes["panel"] == panel["samples_sha256"]
          and routes["compact_sha256"] == sha256(cm.read_bytes()).hexdigest(), "route source mismatch")
    bounds, cuts = {}, {}
    check(sorted(x["q"] for x in c["points"]) == [32,64,128], "unexpected tiers")
    for point in c["points"]:
        q, obs = point["q"], indexed(point["rows"])
        check(point["p"] == [1,4], "wrong prefix profile")
        ref = indexed([r for r in ibs["cases"] if r["q"] == q])
        for i, r in ref.items():
            identity(r["identity"], i)
        results[f"gemma{q}_vs_IBS"] = groups([(obs[i]["on"], ref[i]["IBS"]) for i in range(90)])
        results[f"gemma{q}_vs_close_off"] = groups([(obs[i]["on"], obs[i]["off"]) for i in range(90)])
        bills = indexed(routes["tiers"][str(q)])
        bounds[str(q)] = ceilings(obs,ref,bills,q)
        cuts[f"gemma{q}_vs_IBS"] = pointwise_row_floor(
            ((obs[i]["on"], ref[i]["IBS"], bills[i]["roles"].get("encoder",0)) for i in range(90)), q)
    curr = indexed(llada["cases"])
    flow = indexed([json.loads(line) for line in fl.read_bytes().splitlines()])
    for i in range(90):
        identity(flow[i], i)
        identity(curr[i], i)
        check(flow[i]["fresh_matches_archive"] is True, "unmatched Flow W2")
    ll_pairs = [(curr[i]["single"],flow[i]["flow_w2"]) for i in range(90)]
    results["llada64_vs_FlowW2"] = groups(ll_pairs)
    results["llada64_vs_stock_fallback"] = groups([(curr[i]["single"],curr[i]["stock"]) for i in range(90)])
    check(all(0 < (s["Q"]+63)//64 <= s["F"] for s,_ in ll_pairs), "LLaDA bill infeasible")
    ll_ideal = mean(s["N"]/((s["Q"]+63)//64)-b["N"]/b["F"] for s,b in ll_pairs)
    cuts["llada64_vs_FlowW2"] = pointwise_row_floor(((s,b,0) for s,b in ll_pairs),64)
    return dict(sources={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
                         for p in (PANEL, cm, ib, ll, fl, routes_path)}, cohorts=results,
                gemma_accounting_only=bounds, llada64_residual_tpf_gap_perfect_pack=ll_ideal,
                pointwise_parity_minimum_decoder_row_cuts=cuts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-routes",type=Path,metavar="N164_RESULTS")
    args = parser.parse_args()
    print(json.dumps(close_routes(args.extract_routes) if args.extract_routes else run(),
                     indent=None if args.extract_routes else 2, allow_nan=False))
