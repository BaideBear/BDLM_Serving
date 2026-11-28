"""Verify both EOS-open confirmation ranks and merge the six sealed pairs."""
import argparse
import json
from pathlib import Path

from tools import llada_flow_eos_confirm90 as study

x, b, rule = study.x, study.b, study.rule
ARMS = ("stock", "treat")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit_pair(root, row, task, *, pilot):
    i = row["index"]
    raw, decisions = {}, {}
    for arm in ARMS:
        path = root/f"{i:02d}-{arm}.json"
        x.check(study.sha(path)==row["hashes"][arm], "Raw changed")
        payload = b.read(path)
        r = payload["row"]
        x.check(all(r[k]==task[k] for k in ("index","seed","task_id","dataset")), "Wrong frozen case")
        if not pilot:
            x.check(payload["rank"]==row["rank"], "Wrong rank")
        ds, _, done = x.replay(r, arm=="treat", decide=rule.shot)
        x.check(arm=="stock" or ds==payload["decisions"], "Optional gate log drift")
        x.check(study.bill(r,task,done)==row["arms"][arm], "Physical or quality bill mismatch")
        raw[arm],decisions[arm] = x.trim(r),ds
    held = [d for d in decisions["treat"] if d["hold"]]
    x.check(x.fork(raw["stock"],raw["treat"],held)==row["first"] and
            len(held)==row["held"] and (raw["stock"]["output_ids"]==raw["treat"]["output_ids"])==
            row["ids_equal"], "First fork or outcome mismatch")
    reference = b.read(b.D/f"{i:02d}-active_w2.json")
    archive_match = raw["stock"]==x.trim(reference)
    if not pilot:
        x.check(archive_match==row["stock_matches_archive"], "Archive agreement flag drift")
    return dict(index=i, dataset=task["dataset"], rank="pilot" if pilot else row["rank"],
                arms={a:row["arms"][a] for a in ARMS}, ids_equal=row["ids_equal"],
                stock_matches_archive=archive_match, exposed=bool(held))


def totals(rows):
    sums = {}
    for a in ARMS:
        s = [r["arms"][a] for r in rows]
        out = {k:sum(v[k] for v in s) for k in ("N","F","Q","correct")}
        sums[a] = dict(**out, macro_TPF=sum(v["N"]/v["F"] if v["F"] else 0 for v in s)/len(s),
                       pooled_TE=out["N"]/out["Q"] if out["Q"] else None,
                       failures=[r["index"] for r in rows if r["arms"][a]["failure"]])
    return dict(n=len(rows), arms=sums, exact_ids=sum(r["ids_equal"] for r in rows),
                stock_archive_equal=sum(r["stock_matches_archive"] for r in rows),
                first_forks=sum(r["exposed"] for r in rows),
                correct_gains=[r["index"] for r in rows if r["arms"]["treat"]["correct"] and
                               not r["arms"]["stock"]["correct"]],
                correct_losses=[r["index"] for r in rows if r["arms"]["stock"]["correct"] and
                                not r["arms"]["treat"]["correct"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path)
    a = p.parse_args()
    from bdlm_serving.evaluation.frozen90 import load_tasks

    regpath = a.root/"registration.json"
    reg = b.read(regpath)
    x.check(b.js(reg)==b.js(study.spec(reg["plan"])), "Registration drift")
    tasks = load_tasks(b.DATA/"samples.json")
    six = b.read(study.SIX/"complete.json")["rows"]
    rows = [audit_pair(study.SIX,r,tasks[r["index"]],pilot=True) for r in six]
    hashes = {}
    for rank, indices in enumerate(reg["plan"]["complement_indices"]):
        d = a.root/f"rank-{rank}"
        seal = b.read(d/"complete.json")
        receipts = read_lines(d/"receipts.ndjson")
        rankreg = b.read(d/"registration.json")
        x.check(seal["registration"]==rankreg and rankreg["reg"]==study.sha(regpath) and
                rankreg["rank"]==rank and rankreg["gpu"]==study.BOARD[rank] and
                rankreg["source"]==reg["source"] and seal["count"]==42 and
                receipts==seal["rows"] and [r["index"] for r in receipts]==indices,
                "Rank provenance/coverage drift")
        for r in receipts:
            x.check(r["rank"]==rank and r["identity"]==
                    {k:tasks[r["index"]][k] for k in ("seed","dataset","task_id")}, "Identity drift")
            rows.append(audit_pair(d,r,tasks[r["index"]],pilot=False))
        hashes[rank] = {k:study.sha(d/k) for k in ("complete.json","receipts.ndjson","registration.json","returned.identity")}
    rows.sort(key=lambda r:r["index"])
    x.check([r["index"] for r in rows]==list(range(90)), "Not the exact frozen90")
    result = dict(registration=study.sha(regpath), ranks=hashes,
                  cohorts={"all90":totals(rows), "original30":totals(rows[:30]), "new60":totals(rows[30:]),
                           "fresh84":totals([r for r in rows if r["rank"]!="pilot"]),
                           "reused6":totals([r for r in rows if r["rank"]=="pilot"])},
                  rows=rows)
    if a.out:
        b.save(a.out,result)
    print(b.js({k:v for k,v in result.items() if k!="rows"}))


if __name__ == "__main__":
    main()
