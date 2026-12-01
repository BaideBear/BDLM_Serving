"""Compare the sealed one-share policy with capped IBS and its p=0 ablation."""
import argparse
import csv
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
from statistics import median

from . import freeze_s as s

LEDGER_SHA = "ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce"
ID = ("index", "dataset", "task_id", "seed")


def ratio(row, field):
    return Fraction(row["N"], row[field])


def same_stats(a, b):
    # Python 3.12 changed float summation. Integer bills and identities remain exact.
    return a.keys()==b.keys() and all(
        isclose(a[k], b[k], rel_tol=1e-14) if k in ("macro_TPF","pooled_TE")
        else a[k]==b[k] for k in a)


def summarize(pairs):
    if not pairs:
        raise ValueError("Empty paired cohort")
    c, b = zip(*pairs)
    w = sum(x["correct"] and not y["correct"] for x,y in pairs)
    l = sum(y["correct"] and not x["correct"] for x,y in pairs)
    t = [(ratio(x,"F") > ratio(y,"F")) - (ratio(x,"F") < ratio(y,"F")) for x,y in pairs]
    costs = [(x["F"]-y["F"], x["N"]-y["N"]) for x,y in pairs]
    cc, bb = s.stats(c), s.stats(b)
    return dict(candidate=cc, comparator=bb, correct_wins=w, correct_losses=l,
                correct_both=sum(x["correct"] and y["correct"] for x,y in pairs),
                correct_neither=sum(not x["correct"] and not y["correct"] for x,y in pairs),
                TPF_wins=t.count(1), TPF_losses=t.count(-1), TPF_ties=t.count(0),
                delta_TPF=cc["macro_TPF"]-bb["macro_TPF"],
                median_delta_F=median(a for a,_ in costs), median_delta_N=median(b for _,b in costs),
                more_F=sum(a>0 for a,_ in costs), more_F_no_more_N=sum(a>0 and b<=0 for a,b in costs))


def baseline_row(model, q, task, item, raw, policy):
    s.check(type(item["correct"]) is bool and raw["policy"] == policy and
            all(task[k] == item[k] == raw[k] for k in ID), "Wrong paired task or baseline")
    if model == "llada21":
        events, calls = raw["events"], raw["calls"]
        s.check(len(calls) == len(events) and all(c["physical_rows"] == e["q_tokens"] and
                e.get("physical_forwards",1)==1 and c["batch"]==1 for c,e in zip(calls,events)),
                "LLaDA projection mismatch")
        widths = [c["physical_rows"] for c,e in zip(calls,events) if e["phase"]!="prefill"]
        f, enc = len(widths), 0
    else:
        prompt, *events = raw["events"]
        s.check(prompt[0]=="encoder" and all(k in ("decoder","encoder") and n>0 for k,n in events),
                "Missing prefill or ambiguous generation forward")
        widths = [n for k,n in events if k=="decoder"]
        s.check(widths == [x["q"] for x in raw["trace"]], "Gemma projection mismatch")
        f, enc = len(events), sum(n for k,n in events if k=="encoder")
    s.check(widths and all(type(v) is int and 0<v<=q for v in widths)
            and f == raw["generation_forwards"] == item["F"]
            and sum(widths)+enc == raw["generation_physical_padded_rows"] == item["Q"]
            and raw["output_tokens"] == item["N"], "Raw baseline differs from frozen bill")
    return dict(N=item["N"],F=f,decoder_Q=sum(widths),correct=item["correct"])


def read_ibs(model, q, tasks, data, ledger):
    policy = ("optcap_ibs_" if model=="llada21" else "ibs_cap_")+str(q)
    if model=="gemma":
        group = (data/"gemma-fixed-caps-q32q64-v1" if q<128 else
                 data.parent/"private-optimus-cap90-v1"/"gemma-optimus-cap90-v1")
    else:
        group = data/("llada21-optimus-hardcap-"+("low" if q==4 else "endpoints"))
    reg = s.read(group/"run.json")
    arm = ledger["arms"][model+":"+policy]
    s.check(reg["hard_q_cap"] and reg["cap_clock"]=="all_decoder_forwards_request_local"
            and reg["samples_sha256"]==s.SAMPLE_SHA and policy in reg["policies"]
            and s.read(group/f"complete-{policy}.json")==dict(policy=policy,requests=90)
            and arm["q"]==q and arm["method"]=="ibs" and len(arm["items"])==90, "Invalid IBS archive")
    return [baseline_row(model,q,task,item,s.read(group/f"{i:02}-{policy}.json"),policy)
            for i,(task,item) in enumerate(zip(tasks,arm["items"]))]


def report(root, model, data, published):
    tasks = s.read(data/"samples.json",s.SAMPLE_SHA)["samples"]
    s.check(len(tasks)==90 and all(t["index"]==i for i,t in enumerate(tasks)), "Wrong panel")
    choice = s.read(root/f"{model}-frozen-p.json")
    evidence = s.read(root/f"{model}-S-evidence.json",choice["p_only_evidence_sha256"])
    s.require_complete(root, model)
    rows = s.measurements(root, model, tasks)
    s.check(choice["model"] == evidence["model"] == model and choice["selection_arms"]==["S"]
            and choice["status"]=="frozen" and {f"{i}:{q}:{p}":r["receipt_sha256"]
                for (i,q,p),r in rows.items()}==evidence["source_rows"], "S-only seal changed")
    p = str(Fraction(*choice["p"]))
    s.check(p==evidence["ranking"][0]["p"], "Share differs from registered winner")
    ledger = s.read(data/"fixed-family-reference-case-ledger-v1.json",LEDGER_SHA)
    s.check(ledger["samples"]==s.SAMPLE_SHA, "Different baseline panel")
    with published.open() as f:
        pub = {(r["cohort"],int(r["q_offer"])):r for r in csv.DictReader(f)
               if r["method"]=="IBS capped" and r["model"]==model}
    cohorts = dict(all90=range(90),original30=range(30),new60=range(30,90))
    cohorts.update({d:[i for i,t in enumerate(tasks) if t["dataset"]==d]
                    for d in sorted({t["dataset"] for t in tasks})})
    contrasts = {}
    for q in s.Q[model]:
        refs = read_ibs(model,q,tasks,data,ledger)
        arm = [rows[i,q,p] for i in range(90)]
        contrasts[q] = {}
        for name, control in (("IBS capped",refs),("S p=0",[rows[i,q,"0"] for i in range(90)])):
            by = {k:summarize([(arm[i],control[i]) for i in indices]) for k,indices in cohorts.items()}
            for k,obj in by.items():
                s.check(same_stats(obj["candidate"], evidence["grid"][p][str(q)][k]),"Different S cohort")
                if name=="S p=0":
                    s.check(same_stats(obj["comparator"], evidence["grid"]["0"][str(q)][k]),"Different zero-share cohort")
                elif k in ("all90","original30","new60"):
                    ref = pub["frozen90" if k=="all90" else k,q]
                    b = obj["comparator"]
                    s.check(b["correct"]==int(ref["correct"]) and b["cases"]==int(ref["n"])
                            and isclose(b["macro_TPF"],float(ref["macro_TPF"]),rel_tol=1e-10)
                            and isclose(b["pooled_TE"],float(ref["token_efficiency"]),rel_tol=1e-10),
                            "Paired IBS does not reproduce the published 3 metrics")
            contrasts[q][name] = by
    return dict(schema="selected-S-paired-v1",model=model,p=p,ledger_sha256=LEDGER_SHA,
                evidence_sha256=choice["p_only_evidence_sha256"],samples_sha256=s.SAMPLE_SHA,
                contrasts=contrasts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=s.Q)
    for name in ("root","data","published"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    print(json.dumps(report(args.root,args.model,args.data,args.published),sort_keys=True,indent=2))
