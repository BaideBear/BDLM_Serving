"""Where does strict fixed-window IBS actually admit and edit on frozen90?"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

TIERS=(4,8,16,32)
RUN_DIRECTORIES={4:"llada21-optimus-hardcap-low",8:"llada21-optimus-hardcap-endpoints",
                 16:"llada21-optimus-hardcap-endpoints",32:"llada21-optimus-hardcap-anchor"}


def check(ok,why):
    if not ok:
        raise ValueError(why)


def inspect(r,q):
    prompt=len(r["prompt_ids"])
    resident=set()
    owed=set()
    cnt=Counter()
    check(len(r["events"])==len(r["calls"]),"missing physical forward")
    for e,f in zip(r["events"],r["calls"]):
        pos=e["absolute_positions"]
        rows=set(pos)
        check(pos==sorted(rows) and f["batch"]==1 and len(pos)==e["q_tokens"]==f["rows"]==f["physical_rows"],
              "wrong physical forward")
        if e["phase"]=="prefill":
            check(not cnt and not resident and pos==list(range(prompt//32*32)),"bad prefill")
            resident.update(pos)
            continue
        check(0<len(pos)<=q==e["physical_cap"] and e["offer_tick"]==cnt["F"] and
              e["mode"]=="ibs" and sorted(rows)==[32*e["block"]+p for p in e["selected_local"]]
              and max(rows)+1==e["visible_kv"]==f["kv_rows"] and len(rows)==len(e["selected_masked"]),
              "wrong sampling width or cap")
        dirty=set(e["dirty_before"])
        check(dirty==owed and dirty<=rows,"missing/forgotten write")
        masked={p for p,flag in zip(pos,e["selected_masked"]) if flag}
        cold=masked-resident
        warm=masked&resident
        writes=set(e["written_absolute"])
        edited=set(e["edited_positions"])
        revoked=edited-writes
        admit=writes-edited
        check(admit<=masked and edited<=rows-masked and all(p>=prompt for p in edited|writes)
              and len(edited)==e["edited"] and len(admit)<=e["accepted"],"unknown write type")
        # Historical recorder excludes token -> MASK from dirty. Report these
        # separately; never use its ledger to justify dropping a real debt.
        owed=(owed-rows)|writes
        resident.update(rows)
        cnt.update(F=1,Q=len(pos),N_admitted=len(admit),cold_Q=len(cold),warm_Q=len(warm),
                   cold_admits=len(admit&cold),warm_admits=len(admit&warm),dirty_Q=len(dirty),
                   edits=len(edited),edits_dirty=len(edited&dirty),edits_clean=len(edited-dirty),
                   revokes=len(revoked),prompt_Q=sum(p<prompt for p in rows),
                   all_dirty_F=dirty==rows,cap_full_debt_F=len(dirty)==q,
                   all_dirty_edits=len(edited) if dirty==rows else 0,
                   cap_full_debt_edits=len(edited) if len(dirty)==q else 0,
                   prompt_only_F=all(p<prompt for p in rows),
                   mixed_mask_F=bool(cold and warm),cold_with_decoded_F=bool(cold and rows-masked),
                   mixed_mask_warm_Q=len(warm) if cold else 0,
                   mixed_mask_warm_admits=len(admit&warm) if cold else 0,
                   edits_with_cold=len(edited) if cold else 0,
                   edits_with_warm_only=len(edited) if warm and not cold else 0,
                   edits_without_masks=len(edited) if not masked else 0)
    failed=r.get("status","success")=="generation_failed"
    check((not owed or failed) and (cnt["F"],cnt["Q"])==(r["generation_forwards"],r["generation_query_rows"])
          and cnt["cold_admits"]+cnt["warm_admits"]==cnt["N_admitted"]
          and cnt["edits_with_cold"]+cnt["edits_with_warm_only"]+cnt["edits_without_masks"]==cnt["edits"],
          "incomplete or unreconciled trace")
    cnt.update(requests=1,generation_failed=int(failed),outstanding_on_failure=len(owed))
    return cnt


def audit(root,manifest,tiers=TIERS):
    tasks=manifest["samples"]
    check([t["index"] for t in tasks]==list(range(90)),"incomplete manifest")
    blob=(root/"fixed-family-reference-case-ledger-v1.json").read_bytes()
    seal=sha256(blob).hexdigest()
    check(seal=="ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce","unexpected reference ledger")
    ledger=json.loads(blob)
    check(ledger["samples"]==manifest["samples_sha256"],"wrong reference tasks")
    out={}
    for q in tiers:
        by_task=[]
        dig=sha256()
        for i,t in enumerate(tasks):
            blob=(root/RUN_DIRECTORIES[q]/f"{i:02d}-optcap_ibs_{q}.json").read_bytes()
            dig.update(sha256(blob).digest())
            r=json.loads(blob)
            check(r["policy"]==f"optcap_ibs_{q}" and r["generation_cap"]==2048 and
                  r["status"] in ("success","generation_failed") and
                  r["generation_physical_padded_rows"]==r["generation_query_rows"] and
                  all(r[k]==t[k] for k in ("dataset","seed","task_id","index")),f"wrong control or task {q}/{i}")
            c=inspect(r,q)
            ref=ledger["arms"][f"llada21:optcap_ibs_{q}"]["items"][i]
            check((r["output_tokens"],c["F"],c["Q"])==(ref["N"],ref["F"],ref["Q"]) and
                  all(ref[k]==t[k] for k in ("index","task_id","seed","dataset")) and
                  (not c["generation_failed"] or not ref["correct"]),"reference bill or failure mismatch")
            by_task.append(c)
        out[q]=dict(rows_sha256=dig.hexdigest(),directory=RUN_DIRECTORIES[q],cohorts={name:{
                    k:sum(c[k] for c in group) for k in sorted(by_task[0])} for name,group in
                    (("original30",by_task[:30]),("new60",by_task[30:]),("frozen90",by_task))})
    return dict(protocol="llada-capped-ibs-paid-ticks-v1",samples=manifest["samples_sha256"],reference=seal,tiers=out)


def nominal64(root, manifest):
    """Certify the observed width of unmodified C64 IBS, not a hard-cap implementation."""
    policy = "optimus_ibs_c64"
    run = json.loads((root / "run.json").read_bytes())
    done = json.loads((root / f"complete-{policy}.json").read_bytes())
    tasks = manifest["samples"]
    check(run["samples_sha256"] == manifest["samples_sha256"] and run["hard_q_cap"] is False
          and (run["model"], run["fixed_chunk"], run["physical_block"], run["batch_size"],
               run["generation_cap"]) == ("llada21", 64, 32, 1, 2048)
          and done == {"policy": policy, "requests": 90}, "wrong source run")
    with (root / "scores-frozen90.csv").open() as stream:
        scores = list(csv.DictReader(stream))
    check(len(scores) == len(tasks) == 90 and list(range(90)) == [t["index"] for t in tasks]
          and {int(r["index"]) for r in scores} == set(range(90)), "bad task coverage")
    by_index = {int(s["index"]): s for s in scores}
    rows, widths, failed, digest = [], Counter(), [], sha256()
    for i, task in enumerate(tasks):
        blob = (root / f"{i:02}-{policy}.json").read_bytes()
        digest.update(sha256(blob).digest())
        r, score = json.loads(blob), by_index[i]
        check(all(r[k] == task[k] for k in ("index", "dataset", "task_id", "seed")) and
              all(score[k] == r[k] for k in ("dataset", "task_id", "model", "policy", "status")) and
              r["status"] in ("success", "generation_failed") and r["policy"] == policy and
              score["correct"] in ("True", "False"), "score or request mismatch")
        if r["status"] == "generation_failed":
            check(score["correct"] == "False", "failed request scored as correct")
            failed.append(i)
        calls, events = r["calls"], r["events"]
        check(len(calls) == len(events) > 1 and events[0]["phase"] == "prefill", "missing calls")
        billed = []
        for c, e in zip(calls[1:], events[1:]):
            local, pos = e["selected_local"], e["absolute_positions"]
            check(e["phase"] == "optimus" and (e["fixed_chunk"], e["mode"]) == (64, "ibs")
                  and e["cross_boundary_rows"] == 0 and e["active_width"] == 32 and
                  0 < len(local) <= 32 and all(0 <= p < 32 for p in local) and
                  len(set(local)) == len(local) and pos == [32 * e["block"] + p for p in local] and
                  c["rows"] == c["physical_rows"] == e["q_tokens"] == len(pos)
                  and c["batch"] == e["physical_forwards"] == 1, "non-IBS geometry or physical width")
            billed.append(len(pos))
        n, f, q = r["output_tokens"], len(billed), sum(billed)
        check(r["generation_forwards"] == f and r["generation_query_rows"] ==
              r["generation_physical_padded_rows"] == q and
              [int(score[k]) for k in ("output_tokens", "generation_forwards",
               "generation_query_rows", "generation_physical_padded_rows")] == [n, f, q, q],
              "bills differ from score file")
        widths.update(billed)
        rows.append((n, f, q, score["correct"] == "True"))
    def summary(s):
        n, f, q, correct = map(sum, zip(*s))
        return dict(n=len(s), N=n, F=f, Q=q, correct=correct, macro_TPF=mean(a/b for a,b,_,_ in s),
                    pooled_TE=n/q)
    return dict(policy=policy, hard_cap_enabled=False, budget=64, physical_block=32,
                max_generation_Q=max(widths), generation_Q_histogram=dict(sorted(widths.items())),
                failed_indices=failed, raw_digest=digest.hexdigest(),
                scores_sha256=sha256((root/"scores-frozen90.csv").read_bytes()).hexdigest(),
                manifest_samples_sha256=run["samples_sha256"],
                cohorts={k:summary(s) for k,s in (("frozen90",rows), ("original30",rows[:30]),
                                                  ("new60",rows[30:]))})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("manifest",type=Path)
    ap.add_argument("--nominal64", action="store_true", help="Audit an original C64 IBS result directory")
    a=ap.parse_args()
    inspector = nominal64 if a.nominal64 else audit
    print(json.dumps(inspector(a.root,json.loads(a.manifest.read_bytes())),indent=2,sort_keys=True))
