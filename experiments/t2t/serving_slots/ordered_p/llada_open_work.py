"""Report paid opening and ordinary work for a sealed 90-request S/L/D comparison."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from . import freeze_s as s
from .paired_s import ID, LEDGER_SHA, baseline_row, read_ibs, same_stats, summarize


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def references(tasks, data, q):
    from experiments.t2t.serving_slots.ablation_native import load_native

    ledger = s.read(data/"fixed-family-reference-case-ledger-v1.json", LEDGER_SHA)
    s.check(ledger["samples"] == s.SAMPLE_SHA, "different reference panel")
    nt, native = load_native("llada21", data.parent)
    s.check(len(nt) == len(native) == len(tasks) == 90 and
            all(all(t[k] == n[k] for k in ID) for t,n in zip(tasks,nt)), "wrong native task")
    refs = {"IBS":read_ibs("llada21", q, tasks, data, ledger),
            "native32":[dict(r, decoder_Q=r["Q"]) for r in native]}
    flow = data/"llada21-reference90-wave"
    s.check(s.read(flow/"run.json")["samples_sha256"] == s.SAMPLE_SHA, "different Flow panel")
    for name, budget in (("flow_w1",32), ("flow_w2",64)):
        items = ledger["arms"]["llada21:"+name]["items"]
        s.check(len(items) == 90 and s.read(flow/("complete-"+name+".json")) ==
                dict(requests=90,policy=name), "incomplete Flow baseline")
        refs[name] = []
        for i, (task,item) in enumerate(zip(tasks,items)):
            raw = s.read(flow/f"{i:02}-{name}.json")
            ph = sha256(json.dumps(raw["prompt_ids"], separators=(",",":")).encode()).hexdigest()
            s.check(ph == native[i]["input_sha256"], "different Flow prompt")
            refs[name].append(baseline_row("llada21",budget,task,item,raw,name))
    return refs


def account(row, q):
    """Reconcile selected decoder rows, including work on a discarded successor."""
    costs = Counter()
    opens, promotions = set(), set()
    discarded = set(row["discarded"])
    for i, step in enumerate(row["trace"], 1):
        w = step["q"]
        head, tail, rows = step["head_rows"], step["tail_rows"], step["rows"]
        base = step["head_start"]
        s.check(step["F_index"] == i and step["F"] == 1 and w > 0 and
                head + tail == rows == sorted(set(rows)) and len(rows) == w and
                step["lm_head_q"] == w and step["layer_physical_q"] == [w]*20 and
                step["layer_kv_writes"] == [w]*20 and
                all(base <= p < base+32 for p in head) and
                all(base+32 <= p < base+64 for p in tail), "projection mismatch")
        phase = step["phase"]
        if phase == "open32":
            o = step["open"]
            b, k = o["block_start"], o["kind"]
            s.check(b not in opens and k in ("tail", "boundary") and
                    b == base+(32 if k == "tail" else 0) and rows == list(range(b, b+32))
                    and o["after_F"] == i-1, "not a single paid OPEN32")
            opens.add(b)
            costs["early_OPEN_F" if k == "tail" else "boundary_OPEN_F"] += 1
            costs["OPEN_F"] += 1
            costs["OPEN_Q"] += w
        else:
            s.check(phase == "ordinary" and w <= q and
                    (not tail or base+32 in opens), "unopened or over-budget ordinary call")
            costs["ordinary_F"] += 1
            costs["ordinary_Q"] += w
            costs["ordinary_tail_Q"] += len(tail)
            costs["ordinary_mixed_F"] += bool(head and tail)
            costs["ordinary_unused_Q"] += q-w
        costs["tail_Q"] += len(tail)
        if base+32 in discarded:
            costs["discarded_tail_Q"] += len(tail)
        promotions.update(step["promoted"])
    for key in ("early_OPEN_F", "boundary_OPEN_F", "OPEN_F", "OPEN_Q", "ordinary_F",
                "ordinary_Q", "ordinary_tail_Q", "tail_Q", "discarded_tail_Q"):
        s.check(costs[key] == row[key], f"mismatch: {key}")
    s.check(set(row["opened"]) == opens and set(row["promoted"]) == promotions and
            not discarded & promotions and
            row["Q"] == row["decoder_Q"] == costs["ordinary_Q"]+costs["OPEN_Q"] and
            row["F"] == row["decoder_F"] == costs["ordinary_F"]+costs["OPEN_F"] and
            row["encoder_F"] == row["rebuild_F"] == row["rebuild_Q"] == 0, "bad total")
    arm = row["arm"]
    s.check(arm in ("S", "L", "D") and (arm != "S" or not opens) and
            (arm == "L" or not costs["early_OPEN_F"] and not costs["ordinary_tail_Q"]),
            "unexpected early opening")
    costs.update(promoted_blocks=len(promotions), discarded_blocks=len(discarded),
                 delivered_N=row["N"], generation_failures=int(row["failure"] is not None))
    return dict(costs)


def report(root, parent, data, q):
    tasks = s.read(data/"samples.json", s.SAMPLE_SHA)["samples"]
    choice = parent/"llada21-frozen-p.json"
    frozen = s.read(choice)
    evidence = s.read(parent/"llada21-S-evidence.json", frozen["p_only_evidence_sha256"])
    label = str(Fraction(*frozen["p"]))
    s.check(len(tasks) == 90 and frozen["selection_arms"] == ["S"] and
            frozen["samples_sha256"] == s.SAMPLE_SHA and frozen["status"] == "frozen",
            "wrong S-only decision")
    arms = {a: {} for a in ("S", "L", "D")}
    sources, stacks = {}, []
    for lane, parity in (("H0", 0), ("H4", 1)):
        folder = root/lane/f"q{q}"
        seal = s.read(folder/"complete.json")
        reg = s.read(folder/"registration.json", seal["registration_sha256"])
        indices = list(range(parity, 90, 2))
        stack = reg["stack"]
        probe = s.read(root/lane/f"q{q}-probe.json", reg["qualification_sha256"])
        s.check(reg["indices"] == indices and reg["samples_sha256"] == s.SAMPLE_SHA and
                reg["arms"] == list(arms) and reg["primary"] == ["S","L"] and
                reg["frozen_p_sha256"] == digest(choice) and stack["q"] == q and
                stack["p"] == frozen["p"] and probe["stack"] == stack and
                probe["qualification"]["status"] == "pass" and
                set(seal["cases"]) == {f"{i:02}-{a}.json" for i in indices for a in arms},
                "missing or different arm registration")
        sources[lane] = digest(folder/"complete.json")
        stacks.append({k:v for k,v in stack.items() if k != "gpu"})
        for i in indices:
            for arm in arms:
                name = f"{i:02}-{arm}.json"
                r = s.read(folder/name, seal["cases"][name])
                s.check(r["registration_sha256"] == seal["registration_sha256"] and r["arm"] == arm and
                        all(r[k] == tasks[i][k] for k in ID) and type(r["correct"]) is bool,
                        "different task/arm")
                if arm == "S":
                    s.check(r["parent_sha256"] == evidence["source_rows"][f"{i}:{q}:{label}"],
                            "different S-only parent")
                else:
                    s.check(r["input_sha256"] == arms["S"][i]["input_sha256"], "different prompt")
                arms[arm][i] = dict(work=account(r,q), **{k:r[k] for k in
                                     ("N","F","decoder_Q","correct","input_sha256")})
    s.check(stacks[0] == stacks[1], "different runtime or policy across paired shards")
    refs = references(tasks, data, q)
    s.check(all(r["input_sha256"] == arms["S"][i]["input_sha256"]
                for i,r in enumerate(refs["native32"])), "different native prompt")
    all_arms = dict(arms, **refs)
    cohorts = dict(all90=range(90), original30=range(30), new60=range(30,90))
    by = {}
    for group, ids in cohorts.items():
        totals = {}
        for arm, rows in arms.items():
            c = Counter()
            for i in ids:
                c.update(rows[i]["work"])
            totals[arm] = dict(c)
        contrasts = [("L","S"),("L","D"), *((a,b) for a in ("S","L") for b in refs)]
        pairs = {f"{a}-{b}":summarize([(arms[a][i],all_arms[b][i]) for i in ids])
                 for a,b in contrasts}
        s.check(same_stats(pairs["L-S"]["comparator"], evidence["grid"][label][str(q)][group]),
                "S does not reproduce published metrics")
        for baseline in ("S","D"):
            delta = Counter(totals["L"])
            delta.subtract(totals[baseline])
            comp = pairs[f"L-{baseline}"]
            cand, ref = comp["candidate"], comp["comparator"]
            s.check(cand["F"]-ref["F"] == delta["OPEN_F"]+delta["ordinary_F"] and
                    cand["decoder_Q"]-ref["decoder_Q"] == delta["OPEN_Q"]+delta["ordinary_Q"],
                    "unexplained paired work")
            comp["work_delta"] = dict(delta)
        by[group] = dict(work=totals, paired=pairs)
    return dict(model="llada21", q=q, p=frozen["p"], samples_sha256=s.SAMPLE_SHA,
                reference_decoder_budgets=dict(IBS=q,native32=32,flow_w1=32,flow_w2=64),
                shard_seals=sources, cohorts=by)


def first_difference(candidate, reference):
    """Locate the final writer of the first different delivered ID on the candidate path."""
    a,b=candidate["output_ids"],reference["output_ids"]
    pos=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    if pos==len(a):
        return dict(role="identical" if a==b else "candidate_ended",offset=pos)
    absolute=candidate["prefill_Q"]+pos
    final=None
    head_resampled=False
    for step in candidate["trace"]:
        if final and absolute in step["head_rows"] and absolute in step["sampled"]:
            head_resampled=True
        for p,_,token in step["updates"]:
            if p!=absolute:
                continue
            tail=p in step["tail_rows"]
            s.check(tail!=(p in step["head_rows"]) and p in step["sampled"],
                    "First different ID written outside sample set")
            final=(token,"successor" if tail else "head",step["phase"],step["F_index"])
            head_resampled=False
    s.check(final is not None and final[0]==a[pos], "First different output ID not reconstructed")
    return dict(role=final[1],offset=pos,phase=final[2],write_F=final[3],
                later_head_sampled=head_resampled,reference_ended=pos==len(b))


def clean_report(root, stock, audit_path, tasks_path, q=8):
    """Aggregate the clean-open H panel after the independent physical/identity audit."""
    tasks = s.read(tasks_path, s.SAMPLE_SHA)["samples"]
    av = s.read(audit_path)
    s.check(q in (8,16) and av["failed_cases"]==0 and av["schema"]==f"llada-clean-open-q{q}-audit-v1"
            and set(av["lanes"])=={"H0","H4"} and len(tasks)==90, "Incomplete clean-open audit")
    rows, sources = {}, {}
    for lane,parity in (("H0",0),("H4",1)):
        a,b = root/lane,stock/lane/f"q{q}"
        seal = s.read(a/"complete.json")
        parent_seal = s.read(b/"complete.json",seal["stock_seal_sha256"])
        reg = s.read(b/"registration.json",seal["stock_registration_sha256"])
        ix = list(range(parity,90,2))
        checks = av["lanes"][lane]
        s.check(seal["lane"]==lane and reg["indices"]==ix and reg["arms"]==["S","L","D"]
                and parent_seal["registration_sha256"]==seal["stock_registration_sha256"]
                and seal["sample_sha256"]==reg["samples_sha256"]==s.SAMPLE_SHA
                and reg["stack"]["q"]==q and reg["stack"]["p"]==[1,8]
                and seal["source_sha256"]==av["source_sha256"] and checks["failed"]==[]
                and set(checks["per_case"])=={str(i) for i in ix}
                and set(seal["cases"])=={f"{i:02d}.json" for i in ix}, "Wrong clean-open panel")
        sources[lane] = dict(candidate=digest(a/"complete.json"),stock=seal["stock_seal_sha256"])
        for i in ix:
            name=f"{i:02d}.json"
            receipt=s.read(a/name,seal["cases"][name])
            c=receipt["candidate"]
            v=checks["per_case"][str(i)]
            lkey=f"{i:02d}-L.json"
            s.check(receipt["stock_sha256"]==parent_seal["cases"][lkey] and v["ok"] and
                    v["correct"]==c["correct"] and v["F"]==c["F"] and v["Q"]==c["Q"]
                    and receipt["source_sha256"]==seal["source_sha256"] and
                    receipt["stock_registration_sha256"]==seal["stock_registration_sha256"] and
                    v["prepay_F"]==c["prepay_F"] and v["prepay_Q"]==c["prepay_Q"], "Clean-open audit drift")
            l=s.read(b/lkey,receipt["stock_sha256"])
            skey=f"{i:02d}-S.json"
            sr=s.read(b/skey,parent_seal["cases"][skey])
            dkey=f"{i:02d}-D.json"
            boundary=s.read(b/dkey,parent_seal["cases"][dkey])
            vals={}
            for arm,r in (("C",c),("L",l),("S",sr),("D",boundary)):
                s.check(r["arm"]==arm and all(r[k]==tasks[i][k] for k in ID)
                        and r["input_sha256"]==receipt["prompt_sha256"]
                        and type(r["correct"]) is bool and r["correct"]==r["score"]["correct"]
                        and r["decoder_Q"]==r["Q"] and r["F"]==r["decoder_F"]==len(r["trace"])
                        and 0<=r["N"]<=len(r["output_ids"])<=2048, "Different task/arm/bill")
                vals[arm]={k:r[k] for k in ("correct","N","F","decoder_Q")}
            s.check(l["F"]==v["stock_F"] and l["Q"]==v["stock_Q"]
                    and l["correct"]==v["stock_correct"], "Stock audit drift")
            rows[i]=dict(index=i,task_id=c["task_id"],dataset=c["dataset"],seed=c["seed"],
                         receipt=seal["cases"][name],input_sha256=c["input_sha256"],
                         prepay_F=c["prepay_F"],prepay_Q=c["prepay_Q"],
                         nonconverged=bool(c["failure"]),hit_output_cap=len(c["output_ids"])==2048,
                         first_difference={arm:first_difference(c,ref) for arm,ref in
                                           (("S",sr),("D",boundary))},**vals)
    cohorts={}
    for group,ix in (("all90",range(90)),("original30",range(30)),("new60",range(30,90))):
        part=[rows[i] for i in ix]
        cohorts[group]=dict(paired={"C-"+ref:summarize([(r["C"],r[ref]) for r in part])
                                    for ref in ("L","S","D")},
                            prepay_F=sum(r["prepay_F"] for r in part),
                            prepay_Q=sum(r["prepay_Q"] for r in part),
                            exposed=sum(r["prepay_F"]>0 for r in part))
    return dict(schema=f"llada-clean-open-q{q}-pairs-v1",model="llada21",q=q,p=[1,8],
                samples_sha256=s.SAMPLE_SHA,audit_sha256=digest(audit_path),sources=sources,
                source_sha256=av["source_sha256"],rows=[rows[i] for i in range(90)],cohorts=cohorts)


def clean_a4_report(final, lanes, tasks_path):
    """Same-A800 C vs L at Q4; S is a frozen, different-device reference."""
    tasks=s.read(tasks_path,s.SAMPLE_SHA)["samples"]
    panel=s.read(final)
    s.check(panel["schema"]=="llada21-clean-open-q4-final-v1" and panel["status"]=="pass"
            and panel["cases"]==len(tasks)==90 and panel["q"]==4 and panel["p"]==[1,8]
            and panel["same_card_S"] is False and set(lanes)==set(panel["lanes"])=={"A2","A3"},
            "Incomplete A800 Q4 panel")
    core="5df4f071e15a581a3182419483892279063bca6d1ae3f697d1cb067fed345586"
    checked={}
    for parity,(lane,physical) in enumerate((("A2",2),("A3",3))):
        meta=panel["lanes"][lane]
        d=s.read(lanes[lane],meta["compact_sha256"])
        s.check(d["lane"]==lane and d["status"]=="pass" and d["same_card_S"] is False
                and d["q"]==4 and d["p"]==[1,8] and d["samples_sha256"]==s.SAMPLE_SHA
                and d["physical_index"]==meta["physical_index"]==physical
                and d["torch_uuid"]==meta["torch_uuid"] and d["gpu"]==meta["gpu"]
                and d["sources"]["experiments/t2t/serving_slots/ordered_p/llada_clean_open.py"]==core
                and sorted(r["index"] for r in d["rows"])==list(range(parity,90,2)),
                "A800 Q4 shard changed")
        checked.update((r["index"],r) for r in d["rows"])
    s.check(len(panel["rows"])==90 and sorted(r["index"] for r in panel["rows"])==list(range(90))
            and all(r==checked[r["index"]] for r in panel["rows"]), "Final differs from measured shards")
    out=[]
    for i,t in enumerate(tasks):
        r=checked[i]
        s.check(all(r[k]==t[k] for k in ID) and r["q"]==4 and r["p"]==[1,8]
                and r["same_card_S"] is False and r["S_frozen"]["same_card"] is False
                and r["S_frozen"]["index"]==i and r["audit_ok"] is True and r["audit_error"] is None,
                "Wrong Q4 task or attribution")
        vals={}
        for k,v in (("S",r["S_frozen"]),("L",r["L"]),("C",r["C"])):
            s.check(v["input_sha256"]==r["input_sha256"] and (k=="S" or v["decoder_Q"]==v["Q"])
                    and (k=="S" or v["correct"]==v["score"]["correct"])
                    and type(v["correct"]) is bool and v["F"]>0 and v["Q"]>0 and 0<=v["N"]<=v["Q"]
                    and (not v["failure"] or not v["correct"]), "Invalid Q4 score or work")
            vals[k]=dict(correct=v["correct"],N=v["N"],F=v["F"],decoder_Q=v["Q"])
        c=r["C"]
        s.check(c["prepay_F"]==r["audit"]["prepay_F"] and c["prepay_Q"]==r["audit"]["prepay_Q"]
                and 0<=c["prepay_F"]<=c["prepay_Q"]<=4*c["prepay_F"] and r["L"]["prepay_F"]==0,
                "Incorrect Q4 charge")
        out.append(dict(**{k:r[k] for k in ID},input_sha256=r["input_sha256"],**vals,
                        prepay_F=c["prepay_F"],prepay_Q=c["prepay_Q"]))
    groups={}
    for g,rs in (("all90",out),("original30",out[:30]),("new60",out[30:])):
        groups[g]=dict(paired={"C-"+k:summarize([(r["C"],r[k]) for r in rs]) for k in ("L","S")},
                       prepay_F=sum(r["prepay_F"] for r in rs),prepay_Q=sum(r["prepay_Q"] for r in rs),
                       exposed=sum(r["prepay_F"]>0 for r in rs))
    return dict(schema="llada-clean-open-A-q4-pairs-v1",model="llada21",q=4,p=[1,8],
                frozen_samples=s.SAMPLE_SHA,same_card_S=False,source_sha256=core,
                final_sha256=digest(final),lanes=panel["lanes"],rows=out,cohorts=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "data"):
        p.add_argument(key, type=Path)
    p.add_argument("q", choices=(4,8,16), type=int)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--clean-audit", type=Path,
                   help="For the audited clean H panel: root=clean panel, parent=stock panel, data=frozen data")
    mode.add_argument("--a4-final", type=Path,
                   help="For clean Q4 only: final seal; root=A2 compact, parent=A3 compact, data=frozen data")
    args = p.parse_args()
    if args.a4_final:
        if args.q!=4:
            p.error("--a4-final requires Q4")
        data=clean_a4_report(args.a4_final,{"A2":args.root,"A3":args.parent},args.data/"samples.json")
    elif args.clean_audit:
        data=clean_report(args.root,args.parent,args.clean_audit,args.data/"samples.json",args.q)
    else:
        data=report(args.root,args.parent,args.data,args.q)
    print(json.dumps(data, indent=2, allow_nan=False))
