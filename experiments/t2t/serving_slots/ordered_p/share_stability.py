"""Influence of a question or dataset on the registered S-only share decision."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from math import prod
from pathlib import Path

from . import freeze_s as s


def rank(table, tiers, indices):
    ids = tuple(indices)
    s.check(len(ids) == len(set(ids)) and len(ids) > 0, "Empty or duplicate cohort")
    stats = {p:[s.stats([table[i,q,p] for i in ids]) for q in tiers] for p in s.P}
    rows = []
    for p, v in stats.items():
        scores = [x["correct"] for x in v]
        speed = prod(x["macro_TPF"]/z["macro_TPF"] for x,z in zip(v,stats["0"])) ** (1/len(v))
        rows.append(dict(p=p, correct=scores, worst_correct=min(scores),
                         total_correct=sum(scores), speed_geomean_vs_zero=speed))
    return sorted(rows, key=lambda x:(-x["worst_correct"],-x["total_correct"],
                                      -x["speed_geomean_vs_zero"],Fraction(x["p"])))


def audit(root, tasks, model):
    s.require_complete(root,model)
    t=s.measurements(root,model,tasks)
    m=s.read(root/f"{model}-frozen-p.json")
    ev=s.read(root/f"{model}-S-evidence.json", m["p_only_evidence_sha256"])
    s.check(m["status"]=="frozen" and m["selection_arms"]==["S"] and
            ev["source_rows"]=={f"{i}:{q}:{p}":r["receipt_sha256"] for (i,q,p),r in t.items()},
            "Disagrees with registered receipts")
    tiers = s.Q[model]
    full = rank(t,tiers,range(90))
    selected = str(Fraction(*m["p"]))
    s.check([v["p"] for v in full]==[v["p"] for v in ev["ranking"]] and
            full[0]["p"]==selected, "Full-cohort model decision not reproduced")
    winners=Counter()
    changed=[]
    for j in range(90):
        w=rank(t,tiers,(i for i in range(90) if i!=j))[0]["p"]
        winners[w]+=1
        if w!=selected:
            changed.append(dict(omitted_index=j, dataset=tasks[j]["dataset"],winner=w))
    cohorts=dict(original30=range(30),new60=range(30,90))
    cohorts.update({"without_"+d:[i for i in range(90) if tasks[i]["dataset"]!=d]
                    for d in sorted({t["dataset"] for t in tasks})})
    return dict(model=model,selected=selected,q=list(tiers),full90=full,
                leave_one_question_out=dict(winners=dict(winners),changed=changed),
                cohorts={k:dict(n=len(v),ranking=rank(t,tiers,v)) for k,v in cohorts.items()},
                s_evidence_sha256=m["p_only_evidence_sha256"])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("samples",type=Path)
    args=p.parse_args()
    tasks=s.read(args.samples,s.SAMPLE_SHA)["samples"]
    s.check([r["index"] for r in tasks]==list(range(90)), "Wrong cohort")
    print(json.dumps(dict(schema="paired-share-influence-v1",samples_sha256=s.SAMPLE_SHA,
                    models={model:audit(args.root,tasks,model) for model in s.Q}),
                    ensure_ascii=False,indent=2,allow_nan=False))
