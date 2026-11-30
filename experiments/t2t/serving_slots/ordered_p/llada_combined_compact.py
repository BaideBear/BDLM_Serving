"""Small, reproducible two-tier decision artifact from the verified frozen90 seal."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import llada_combined_qualify as v
from .llada_combined_reduce import summarize


def group(rows, left, right):
    if not rows:
        return dict(cases=0)
    s = summarize(rows, left, right)
    fields = ("ordinary_F", "ordinary_Q", "dense_joint_F", "dense_joint_Q",
              "paid_eos_F", "paid_eos_Q", "wb_blocks", "wb_sample_rows", "wb_edits")
    phase = {}
    for a in (left, right):
        cost = Counter()
        for r in rows:
            cost.update(r["checks"]["physical"][a])
        phase[a] = {f: cost[f] for f in fields}
        v.need(sum(cost[p+"_Q"] for p in ("ordinary","dense_joint","paid_eos"))
               == sum(r["arms"][a]["Q"] for r in rows), "phase Q inconsistent")
    same = [r["arms"][left]["trace_sha256"] == r["arms"][right]["trace_sha256"] for r in rows]
    return dict(cases=len(rows), totals={left:s["control"], right:s["candidate"]},
                different_output_ids=len(s["different_ids"]), exact_same_trace=sum(same),
                rescued=s["rescued"], lost=s["lost"], delta_macro_TPF=s["mean_delta_TPF"],
                TPF_up_equal_down=[s[k] for k in ("TPF_up","TPF_equal","TPF_down")], phase=phase)


def make(raw, path):
    seal = json.loads(raw)
    mixed = seal["protocol"] == "llada-combined-mixed-device-v1"
    v.need((mixed and seal["scope"] == "all" and set(seal["receipts"]) == set(v.GPUS)|{"H4"})
           or (seal["protocol"] == v.PROTOCOL and set(seal["receipts"]) == set(v.GPUS)), "wrong source")
    sources = {}
    for lane, r in seal["receipts"].items():
        if mixed and lane == "H4":
            v.need(not r["first_only"] and len(r["case_hashes"]) == 12, "missing H4 full groups")
            sources[lane] = dict(uuid=r["stack"]["uuid"], stream_sha256=r["sha256"],
                                 count=12, path=r["path"], source=r["registration"]["overlay"])
            continue
        pre = r["interrupted"]
        revoked = mixed and lane == "A0"
        ok = (r["exit"] == ["255","0","0"] and r["prefix_only"] and r["preserved"] == 29
              and pre["preserved"] == 7) if revoked else (r["exit"] == ["0"]*3 and not r["prefix_only"])
        v.need(ok and pre["prefix_only"]
               and pre["exit"] == ["255","255","0"] and r["stack"] == pre["stack"], "unverified receipt")
        sources[lane] = dict(uuid=r["stack"]["uuid"], prefix_count=pre["preserved"],
                             prefix_code=pre["registration"]["source"], prefix_stream=pre["sha256"],
                             resumed_count=r["preserved"], resumed_code=r["registration"]["source"],
                             resumed_stream=r["sha256"])
    tiers = {}
    for q in (32,64):
        rs = sorted((r for r in seal["cases"] if r["q"] == q), key=lambda r:r["index"])
        def expected_lane(i):
            return "H4" if mixed and i in (68,72,76,80,84,88) else "A"+str(i % 4)
        v.need([r["index"] for r in rs] == list(range(90)) and
               all(r["lane"] == expected_lane(r["index"]) for r in rs), "case coverage")
        res = {}
        for label, rows in (("all90",rs), ("original30",rs[:30]), ("new60",rs[30:])):
            parent = "wb" if q == 64 else "fixed"
            data = dict(combined_vs_fixed=group(rows,"fixed","combined"),
                        eos_parent=parent, eos=group(rows,parent,"combined"))
            for trig in (True, False):
                sub=[r for r in rows if r["checks"]["contrasts"][parent+":combined"]["triggered"] == trig]
                data["eos_signal" if trig else "no_eos_signal"] = group(sub,parent,"combined")
                if sub and not trig:
                    z=data["no_eos_signal"]
                    v.need(z["exact_same_trace"] == len(sub) and not z["different_output_ids"]
                           and not z["rescued"] and not z["lost"], "no-trigger EOS has an effect")
            if q == 64:
                data["wb_under_paid_eos"] = group(rows,"paid","combined")
                def bucket(r):
                    p=r["checks"]["physical"]["combined"]
                    return "edited" if p.get("wb_edits") else ("sampled_not_edited" if p.get("wb_blocks") else "not_sampled")
                data["wb_exposure"] = {s:group([r for r in rows if bucket(r)==s],"paid","combined")
                                       for s in ("edited","sampled_not_edited","not_sampled")}
            res[label]=data
        if mixed:
            parent = "wb" if q == 64 else "fixed"
            res["by_hardware_eos"] = {label:group([r for r in rs if (r["lane"]=="H4")==flag],parent,"combined")
                                      for label,flag in (("H800",True),("A800",False))}
        tiers[str(q)]=res
    return dict(schema="combined-fixed-large-compact-v1", verified_seal=str(path),
                verified_seal_sha256=sha256(raw).hexdigest(), receipts=sources, tiers=tiers,
                scope=("measured frozen90; 84 A800 and 6 H800 per tier; same device per group, not all-A800"
                       if mixed else "measured frozen90 same-lane contrasts, not independent validation"))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    print(json.dumps(make(path.read_bytes(),path),separators=(",", ":"),allow_nan=False))
