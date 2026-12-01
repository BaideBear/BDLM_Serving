"""Reconcile the four on-policy arms and their frozen same-card controls."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from experiments.t2t.serving_slots.response90.gemma_switch_policy import ARMS, grant, quotes
from tools.response90_close_control import COHORTS, COUNTERS, ids_sha, load_panel, read
from tools.response90_head_control import IDENTITY, need
from tools.response90_m0_pair import fold, tpf


PARENT = "45293466734b1715a905f2770b96188909e9bfaf3cf1d9838b280b4a9d5609c5"
FLOW = "2143eb286d9285b477281a788fc0eb9f96021096335d78f4226cec562e6b9876"
TABLE = "f07cd907ebb4bbe789786ef6ec0a5fc2e63483285245b14c2d631e3bd04de2a5"
SOURCE = "9a1760e2f9d348bc9d6c21ae1e36a2db3055d9a27bdc840d9a6aad04858a2aca"


def check(arm, name, learned):
    sums, offsets, closes, highs = Counter(), Counter(), Counter(), Counter()
    geometry = Counter()
    for s in arm["steps"]:
        o, q = s["ordinal"], s["q"]
        need(q in (128, 256) and s["block_offset"] == offsets[o] and
             s["seen_close"] == closes[o] and s["used"] == bool(highs[o]), "incorrect local counters")
        plans, rates = quotes(learned, mode=s["mode"], m=s["M"], u=s["U"], warm=s["D"],
                              dirty=int(s["dirty_hex"],16), cursor=s["cursor"], rebuild=s["rebuild"])
        need(rates == s["quotes"] and q == grant(name, offset=offsets[o], seen_close=closes[o],
             used=bool(highs[o]), missing=s["M"], plans=plans, delta=rates[-1][0]), "wrong budget")
        geometry_q = grant("curve_close", offset=offsets[o], seen_close=closes[o],
                           used=bool(highs[o]), missing=s["M"], plans=plans, delta=1)
        if geometry_q == 256:
            geometry["eligible"] += 1
            delta, support, _ = rates[-1]
            geometry["positive" if delta is not None and delta > 0 else "blocked"] += 1
            geometry[f"support_{support}"] += 1
        if name == "curve_close" and geometry_q != q:
            geometry["changed_grants"] += 1
        need(0 < s["decoder_q"] <= q*s["decoder_f"] and s["encoder_q"] == 256*s["encoder_f"],
             "incorrect physical Q bill")
        p = plans[q]
        if p:
            need((s["decoder_q"], s["decoder_f"]) == (p.decoder_q, p.decoder_f) and
                 (p.delivered is None or p.delivered == s["dN"]), "incorrect close-plan bill")
        offsets[o] += 1
        closes[o] += s["M"] == 0
        highs[o] += q == 256
        sums.update({k:s[k] for k in COUNTERS})
    ids = arm["output_ids"]
    end = "eos" if set(ids).intersection(arm["eos_token_ids"]) else "cap"
    need(arm["path"] == name and arm["terminal"] and 0 < len(ids) <= 1024 and
         arm["reason"] == end and (end == "eos" or len(ids) == 1024) and
         ids_sha(ids) == arm["output_ids_sha256"] and sums == arm["mother_bill"] and
         sum(s["dN"] for s in arm["steps"]) == arm["final_non_special"] and
         max(highs.values()) <= 1, "invalid request receipt")
    return geometry


def usage(rows):
    steps = [s for row in rows for s in row["steps"] if s["q"] == 256]
    forwards_by_route = Counter()
    for row in rows:
        for s in row["steps"]:
            forwards_by_route[s["route"]] += s["decoder_f"]
    return dict(high=len(steps), high_questions=sum(any(s["q"] == 256 for s in r["steps"]) for r in rows),
                high_at_M0=sum(s["M"] == 0 for s in steps), high_routes=dict(Counter(s["route"] for s in steps)),
                high_dN=sum(s["dN"] for s in steps), high_Q=sum(s["decoder_q"] for s in steps),
                zero_gain_quote=sum(s["quotes"][2][0] == 0 for s in steps),
                forwards_by_route=forwards_by_route)


def matched_cost(x, y):
    qx, qy, nx, ny = x["decoder_q"], y["decoder_q"], x["N"], y["N"]
    return (100 * abs(qy - qx) <= 3 * qx and
            100 * abs(qy * nx - qx * ny) <= 3 * qx * ny)


def contrast(rows, ctrl):
    groups = defaultdict(Counter)
    a = [r["arms"][ctrl] for r in rows]
    b = [r["arms"]["curve_close"] for r in rows]
    for x,y in zip(a,b):
        for metric, v in (("score", int(y["score"])-int(x["score"])), ("TPF", tpf(y)-tpf(x)),
                          ("Q", y["mother_bill"]["decoder_q"]-x["mother_bill"]["decoder_q"])):
            groups[metric]["up" if v>0 else "down" if v<0 else "tie"] += 1
    x, y = fold(a), fold(b)
    dq, dqn = y["decoder_q"]/x["decoder_q"]-1, x["TE"]/y["TE"]-1
    return dict(signs=groups, same_output=sum(x["output_ids"] == y["output_ids"] for x,y in zip(a,b)),
                delta_Q_fraction=dq, delta_Q_per_N_fraction=dqn, matched=matched_cost(x, y),
                delta_macro_TPF=y["macro_TPF"]-x["macro_TPF"])


def first_close(rows):
    counts = Counter()
    for r in rows:
        a, b = (r["arms"][k] for k in ("fixed128", "curve_close"))
        ix = r["common_steps"]["curve_close"]
        if ix == len(b["steps"]):
            need(a["steps"] == b["steps"] and a["output_ids"] == b["output_ids"], "unexplained change")
            counts["no_intervention"] += 1
            continue
        need(a["steps"][:ix] == b["steps"][:ix], "unequal common history")
        x,y = a["steps"][ix], b["steps"][ix]
        o = y["ordinal"]
        need(x["q"] == 128 and y["q"] == 256 and x["M"] == y["M"] == 0 and
             all(x[k] == y[k] for k in ("ordinal","cursor","dirty_hex","quotes")), "wrong shared boundary")
        counts["questions"] += 1
        ax, bx = ([s for s in arm["steps"][ix:] if s["ordinal"] == o] for arm in (a,b))
        counts["same_block_ids"] += a["output_ids"][256*o:256*(o+1)] == b["output_ids"][256*o:256*(o+1)]
        for k in ("decoder_q","decoder_f","encoder_f","dN"):
            counts["fixed_"+k] += sum(s[k] for s in ax)
            counts["curve_"+k] += sum(s[k] for s in bx)
        need(y["route"] in ("verify", "verify_paid") and len(bx) == 1 and
             (ix+1 == len(b["steps"]) or b["steps"][ix+1]["ordinal"] == o+1),
             "curve did not finish the shared block in its first intervention")
        counts["curve_same_step_full_validation"] += 1
    return dict(counts)


def run(roots, ref_roots, ref, flow_ref, fold_path):
    learned, table_sha = read(fold_path)
    prev, psha = read(ref)
    flow, fsha = read(flow_ref)
    need(psha == PARENT and fsha == FLOW, "unregistered controls")
    rows, hashes, manifests = load_panel(roots, "gemma-switch-four-v1", ARMS)
    need(table_sha == TABLE and all(m["source_manifest_sha256"] == SOURCE for m in manifests.values()),
         "unregistered code or out-of-question table")
    old, _, parent_manifests = load_panel(ref_roots, "gemma-head-triple-v1", ("cap_m0","head_only","stock"),
                                          registered=prev["receipts"])
    for gpu, m in manifests.items():
        p = parent_manifests[gpu]
        need(m["folds_sha256"] == table_sha and all(m[k] == p[k] for k in
             ("uuid", "gpu", "tasks", "samples_sha256", "checkpoint")), "changed cohort or hardware")
    for i, r in rows.items():
        need(all(r[k] == old[i][k] for k in IDENTITY), "input or device mismatch")
        rank = manifests[r["gpu"]]["tasks"].index(i)
        need(tuple(r["order"]) == ARMS[rank%4:]+ARMS[:rank%4], "arm order mismatch")
        r["geometry"] = {}
        for k, a in r["arms"].items():
            r["geometry"][k] = check(a, k, learned["folds"][str(i)])
            need(a["initial"] == old[i]["arms"]["head_only"]["initial"], "different initial canvas")
        r["arms"].update({k:old[i]["arms"][k] for k in ("stock", "head_only")})
    out = {}
    for name, ix in COHORTS.items():
        cases = [rows[i] for i in ix]
        label = "original30" if name == "orig30" else name
        metrics = {k:fold([r["arms"][k] for r in cases]) for k in (*ARMS,"stock","head_only")}
        metrics["flow_w2_historical"] = flow["sections"][label]["arms"]["flow_w2"]
        geometry = {k: Counter(eligible=0, positive=0, blocked=0, changed_grants=0) for k in ARMS}
        for r in cases:
            for k in ARMS:
                geometry[k].update(r["geometry"][k])
        out[label] = dict(metrics=metrics, comparisons={k:contrast(cases,k) for k in
                          ("fixed128","blind_second","delayed_close","head_only","stock")},
                          usage={k:usage([r["arms"][k] for r in cases]) for k in ARMS},
                          first_shared_close=first_close(cases), geometry=geometry)
    return dict(schema="gemma-switch-report-v2", source_sha=manifests[0]["source_manifest_sha256"],
                fold_sha=table_sha, samples_sha=manifests[0]["samples_sha256"], parent_sha=psha,
                flow_reference_sha=fsha, receipts=hashes, manifests={g:m["manifest_sha256"] for g,m in manifests.items()},
                receipts_sha=sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                sections=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","parent-root"):
        p.add_argument("--"+k, type=Path, action="append", required=True)
    for k in ("reference","flow-reference","folds","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    result = run(a.root,a.parent_root,a.reference,a.flow_reference,a.folds)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
