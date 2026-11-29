"""Audit the residence-gate single factor: same-card pairs and actual decoder bills."""
import argparse
import json
from pathlib import Path
from statistics import mean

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


def report(roots, q):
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
    return dict(offer=q, status="frozen90" if complete else "screen6", receipts=receipts, cohorts=cohorts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("screen",type=Path)
    ap.add_argument("--confirm",type=Path)
    ap.add_argument("--assist",type=Path)
    ap.add_argument("--offers",nargs="+",type=int,choices=(32,64,128),default=[32,64,128])
    a = ap.parse_args()
    if bool(a.confirm) != bool(a.assist):
        ap.error("pass both confirmation wave roots or neither")
    roots = dict(six=a.screen)
    if a.confirm:
        roots.update(confirm=a.confirm,assist=a.assist)
    print(json.dumps({q:report(roots,q) for q in a.offers},indent=2,sort_keys=True))
