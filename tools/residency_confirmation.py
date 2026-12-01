"""Audit the residence-gate single factor: same-card pairs and actual decoder bills."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from .paid_resample_confirmation import audit_lane, check, digest, read
    from .stage_paid_residency import placements
else:
    from paid_resample_confirmation import audit_lane, check, digest, read
    from stage_paid_residency import placements


def summarize(pairs):
    check(len({p["index"] for p in pairs}) == len(pairs), "duplicate request")
    arms = {}
    for key in ("control", "treatment"):
        rows = [p[key] for p in pairs]
        s = {k:sum(r[k] for r in rows) for k in ("correct","N","F","decoder_Q","encoder_F")}
        arms[key] = dict(s, macro_TPF=mean(r["N"]/r["F"] for r in rows),
                         pooled_TE=s["N"]/s["decoder_Q"])
    return dict(n=len(pairs), arms=arms, exposure=sum(bool(p["triggers"]) for p in pairs),
                cold_draws=sum(p["triggers"] for p in pairs), ids_equal=sum(p["ids_equal"] for p in pairs),
                improved=[p["index"] for p in pairs if p["treatment"]["correct"] and not p["control"]["correct"]],
                regressed=[p["index"] for p in pairs if p["control"]["correct"] and not p["treatment"]["correct"]])


def with_ibs(pairs, ledger, expected):
    check(digest(ledger) == expected["ledger_sha256"], "different historical IBS ledger")
    refs = [json.loads(line) for line in ledger.read_bytes().splitlines()]
    check([r["index"] for r in refs] == list(range(90)), "incomplete IBS source")
    out = []
    for p in pairs:
        ref = refs[p["index"]]
        check(all(ref[k] == p["control"][k] for k in ("task_id","seed","dataset","prompt_sha256")),
              "IBS request mismatch")
        b = ref["ibs"]
        check(b["max_decoder_Q"] <= p["control"]["offer"] and b["status"] == "success", "invalid IBS bill")
        out.append((p,b))
    return out


def compare_ibs(rows, expected):
    n, f, q, correct = [sum(b[k] for _,b in rows) for k in ("N","F","Q","correct")]
    tpf = mean(b["N"]/b["F"] for _,b in rows)
    e = expected["arms"]["ibs"]
    check((len(rows), n, f, q, correct) == (e["requests"],e["N"],e["F"],e["Q"],e["correct"])
          and math.isclose(tpf,e["macro_TPF"]) and math.isclose(n/q,e["pooled_TE"]), "IBS cohort mismatch")
    triplets = [(p["index"],p["treatment"],b) for p,b in rows]
    return dict(correct=correct,N=n,F=f,decoder_Q=q,macro_TPF=tpf,pooled_TE=n/q,
                candidate_correct_only=[i for i,t,b in triplets if t["correct"] and not b["correct"]],
                ibs_correct_only=[i for i,t,b in triplets if b["correct"] and not t["correct"]],
                candidate_TPF_greater=sum(t["N"]*b["F"] > b["N"]*t["F"] for _,t,b in triplets),
                candidate_TPF_equal=sum(t["N"]*b["F"] == b["N"]*t["F"] for _,t,b in triplets))


def report(roots, q, historical=None):
    pairs, receipts, drivers = [], {}, set()
    for phase, root in roots.items():
        reg = read(root/"registration.json")
        for c,(offer,ix) in placements(phase).items():
            if offer != q:
                continue
            lane = root/f"{c}-q{q}"
            assignment = reg["lanes"][c]
            check((assignment["cases"], assignment["offer"]) == (ix, q), "wrong board assignment")
            start = read(lane/"started.json")
            check(start["cases"] == ix and not start["skip"] and start["uuid"] == assignment["uuid"],
                  "wrong starting panel")
            for f,h in reg["files"].items():
                check(digest(root/f) == h, "registered code changed")
            drivers.add((reg["files"]["paid_residency_screen.py"], reg["files"]["worker_pay.py"]))
            check(start["runner_sha256"] == reg["files"]["worker_pay.py"], "wrong execution parent")
            records, proof = audit_lane(lane,c,ix,q)
            receipts[f"{phase}/{c}"] = dict(proof, registration=digest(root/"registration.json"))
            for p in records:
                a,b = p["control"],p["treatment"]
                check(all(a[k] == b[k] for k in ("index","task_id","seed","dataset","prompt_sha256"))
                      and p["extra_Q"] == 0, "unpaired arms or extra seats")
            pairs.extend(records)
    six = placements("six")["A1"][1]
    pairs.sort(key=lambda p:p["index"])
    ids = [p["index"] for p in pairs]
    complete = len(roots) == 3
    check(ids == (list(range(90)) if complete else six) and len(drivers) == 1, "panel or driver mismatch")
    cohorts = {"screen6":summarize([p for p in pairs if p["index"] in six])}
    if complete:
        cohorts.update(full=summarize(pairs), original30=summarize(pairs[:30]), new60=summarize(pairs[30:]),
                       confirm84=summarize([p for p in pairs if p["index"] not in six]))
    if historical:
        history, ledger = historical
        expected = read(history)[str(q)]
        joined = with_ibs(pairs,ledger,expected)
        ids_by_group = dict(screen6=six,full=range(90),original30=range(30),new60=range(30,90),
                            confirm84=set(range(90))-set(six))
        names = dict(screen6="screened6",full="full90",original30="original30",new60="new60",confirm84="confirm84")
        for key, group in cohorts.items():
            rows = [(p,b) for p,b in joined if p["index"] in ids_by_group[key]]
            group["historical_ibs"] = compare_ibs(rows,expected["groups"][names[key]])
        receipts["historical_ibs"] = dict(ledger_sha256=digest(ledger), summary_sha256=digest(history))
    return dict(offer=q, status="frozen90" if complete else "screen6", receipts=receipts, cohorts=cohorts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("screen",type=Path)
    ap.add_argument("--confirm",type=Path)
    ap.add_argument("--assist",type=Path)
    ap.add_argument("--offers",nargs="+",type=int,choices=(32,64,128),default=[32,64,128])
    ap.add_argument("--ibs-history",type=Path,help="Previously audited gemma-quarantine90.json")
    ap.add_argument("--ibs-ledger",type=Path,help="Matching per-offer ledger90.ndjson; use one offer")
    a = ap.parse_args()
    if bool(a.confirm) != bool(a.assist):
        ap.error("pass both confirmation wave roots or neither")
    roots = dict(six=a.screen)
    if a.confirm:
        roots.update(confirm=a.confirm,assist=a.assist)
    if bool(a.ibs_history) != bool(a.ibs_ledger) or (a.ibs_ledger and len(a.offers)!=1):
        ap.error("provide one offer with both the historical summary and ledger")
    print(json.dumps({q:report(roots,q, (a.ibs_history,a.ibs_ledger) if a.ibs_ledger else None)
                      for q in a.offers},indent=2,sort_keys=True))
