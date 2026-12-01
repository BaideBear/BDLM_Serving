"""Exactly six same-H0 requests per arm; require historical compact parity."""
import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from unittest.mock import patch

from tools import llada_flow_active_w2_study as base
from tools.llada_flow_t2t_delay import factory, transform
from tools.llada_flow_t2t_delay_exposure import B, MASK, PARENT, SIX, census, check, edits

ROOT = base.ROOT
CONTROLS = ROOT/"sources/flowblock-controls"
MODEL = Path("/data0/ysy/models/LLaDA2.1-mini")
UUID = "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb"
EOS, CAP = 156892, 2048
ARMS = ("stock", "observer", "treat")


def trim(row):
    return dict(row, events=[{k:v for k,v in e.items() if k not in ("cuda_interval_ms", "wall_ms")}
                            for e in row["events"]])


def replay(r, treatment):
    prompt = r["prompt_ids"]
    first = len(prompt)//B*B
    limit = (len(prompt)+CAP+B-1)//B*B
    canvas = prompt + [MASK]*(limit-len(prompt))
    c, right, blocks, done = 0, 1, (limit-first)//B, False
    frontier, steps, post, fin, checked, hits = {}, Counter(), Counter(), set(), set(), []
    for j,t in enumerate(r["ticks"]):
        check(not done and (t["head"], t["commit"], t["right"], t["open"]) ==
              (first+B*c,c,right,right-c) and len(t["slots"]) == right-c, "Pointer replay")
        physical = {}
        for g,s in enumerate(t["slots"],c):
            lo = first+B*g
            imm = [i<len(prompt) for i in range(lo,lo+B)]
            check(s["ids"]==canvas[lo:lo+B] and s["prompt"] == imm and s["fin0"] == (g in fin) and
                  s["pe0"] == post[g] and all(not p or a==b for p,a,b in zip(imm,s["ids"],s["new"],strict=True)),
                  "Prompt or native state changed")
            check(not s["fin0"] or (s["fin"] and s["ids"]==s["new"]), "Finished slot sampled")
            canvas[lo:lo+B] = s["new"]
            steps[g] += 1
            frontier[g],post[g] = s["frontier"],s["pe"]
            if s["fin"] or steps[g] >= B+17:
                fin.add(g)
            physical[g] = s
        old_c = c
        while c in fin:
            lo = first+B*c
            c += 1
            if EOS in canvas[lo:lo+B]:
                canvas[lo+B:] = [EOS]*(limit-lo-B)
                done = True
                break
            if c == blocks:
                done = True
                break
        while not done and right-c<2 and right<blocks:
            if right>c:
                check(right == c+1, "Unexpected W2 successor")
                if frontier.get(c,0) < .8:
                    break
                if c not in checked:
                    checked.add(c)
                    if c in physical and (e := edits(physical[c])):
                        lo = first+B*c
                        hits.append(dict(tick=j+1,head=lo,previous_slot=c-old_c,frontier=frontier[c],
                                         t2t=[lo+p for p in e]))
                        if treatment:
                            break
            right += 1
    out = canvas[len(prompt):len(prompt)+CAP]
    if EOS in out:
        out = out[:out.index(EOS)+1]
    check(done and out == r["output_ids"] and MASK not in out, "Terminal output replay")
    return hits


def utilization(r, head, decision):
    target = head+B
    local = [(j,t["slots"][1]) for j,t in enumerate(r["ticks"]) if j>=decision and
             t["head"]==head and t["open"]==2]
    first_head = next(((j,t["slots"][0]) for j,t in enumerate(r["ticks"]) if t["head"]==target), None)
    if not local:
        return dict(first_second_tick=None, second_F=0, second_Q=0, first_head_tick=first_head[0] if first_head else None,
                    first_m2t=0, retained_at_head=0, retained_in_return=0)
    j,s = local[0]
    writes = [(i,b) for i,(a,b) in enumerate(zip(s["ids"],s["new"],strict=True)) if a==MASK and b!=MASK]
    p = len(r["prompt_ids"])
    out = r["output_ids"]
    return dict(first_second_tick=j, second_F=len(local), second_Q=B*len(local),
                first_head_tick=first_head[0] if first_head else None, first_m2t=len(writes),
                retained_at_head=sum(bool(first_head and first_head[1]["ids"][i]==b) for i,b in writes),
                retained_in_return=sum(0<=target+i-p<len(out) and out[target+i-p]==b for i,b in writes))


def fork(stock, treatment, hits):
    if not hits:
        check(stock==treatment, "Unexposed treatment changed execution")
        return None
    h = hits[0]
    j = h["tick"]
    a,b = stock["ticks"][j],treatment["ticks"][j]
    check(stock["ticks"][:j]==treatment["ticks"][:j] and stock["calls"][:j+1]==treatment["calls"][:j+1] and
          stock["events"][:j+1]==treatment["events"][:j+1], "Paid execution diverged before first delay")
    check(a["head"]==b["head"]==h["head"] and a["commit"]==b["commit"] and a["right"]==b["right"]+1 and
          a["slots"][0]["ids"]==b["slots"][0]["ids"] and (a["physical_width"],b["physical_width"])==(64,32) and
          stock["events"][j+1]["absolute_positions"][:B]==treatment["events"][j+1]["absolute_positions"],
          "First new forward is not stock head minus successor")
    return dict(**h, prior_F=j, prior_Q=sum(t["physical_width"] for t in stock["ticks"][:j]),
                stock=utilization(stock,h["head"],j), treat=utilization(treatment,h["head"],j))


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("check","run"))
    ap.add_argument("--registration", type=Path,required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    reg = base.read(a.registration)
    exposure = census(base.D)
    check(reg["panel"]==list(SIX) and reg["arms"]==list(ARMS) and reg["parent"]==PARENT and
          reg["board"]==UUID and exposure["panel_exposed"]>=2 and
          reg["parent_raw_fingerprint"]==exposure["parent_raw_fingerprint"], "Unregistered or insufficient exposure")
    from bdlm_serving.methods.flowblock import control, llada_active_w2 as module
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    path = CONTROLS/"flowblock_packed.py"
    check(sha256(path.read_bytes()).hexdigest()==module.PACKED and
          sha256(Path(module.__file__).read_bytes()).hexdigest()==reg["parent_adapter"] and
          sha256(Path(base.__file__).read_bytes()).hexdigest()==reg["parent_collector"] and
          sha256((base.DATA/"samples.json").read_bytes()).hexdigest()==base.read(base.D/"registration.json")["samples_sha256"]
          and os.environ.get("PACKED_FULL_CACHE")=="0", "Changed parent source, cache or cohort")
    dry = {}
    import torch
    dry["torch"] = torch
    exec(compile(transform(path.read_bytes(), "flowblock_joint_generate_packed"), str(path), "exec"), dry)
    if a.mode=="check":
        for i in SIX:
            r = base.read(base.D/f"{i:02d}-active_w2.json")
            check(replay(r,False)==exposure["panel"][i],"Historical panel does not replay")
        print(base.js(exposure),flush=True)
        return
    check(os.environ["CUDA_VISIBLE_DEVICES"]==UUID and torch.cuda.device_count()==1 and
          str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")==UUID[4:], "Wrong H0")
    h = worker.load(MODEL)
    check(h["mask_id"]==MASK and h["eos_id"]==EOS,"Wrong token IDs")
    from bdlm_serving.evaluation.frozen90 import load_tasks
    tasks = load_tasks(base.DATA/"samples.json")
    stamp = dict(spec=reg, spec_sha=sha256(a.registration.read_bytes()).hexdigest(),
                 source=os.environ["BDLM_FLOW_DELAY_SOURCE"], fingerprint=h["fingerprint"], weights=h["weights"],
                 scorer=h["scorer"], pid=os.getpid(), uid=os.getuid())
    tag = base.hashed(stamp)
    base.save(a.out/"registration.json",stamp)
    base.save(a.out/"exposure.json",exposure)
    rows = []
    stock_class = module.ActiveW2
    with patch.object(control,"control_directory",lambda _:CONTROLS):
        for k,i in enumerate(SIX):
            ref = base.read(base.D/f"{i:02d}-active_w2.json")
            task = tasks[i]
            ids,_ = worker.canonical_prompt(h["tok"],task,ref["prompt_ids"])
            data, stats, hits, hashes = {}, {}, {}, {}
            order = ARMS[k%3:]+ARMS[:k%3]
            for arm in order:
                record = []
                torch.manual_seed(task["seed"])
                with patch.object(module,"ActiveW2",factory(stock_class,path,module.PACKED,arm,record)):
                    r = base.one(h,task,ids,"active_w2")
                raw_path = a.out/f"{i:02d}-{arm}.json"
                base.save(raw_path,dict(row=r,hits=record[0],reg=tag))
                hashes[arm] = sha256(raw_path.read_bytes()).hexdigest()
                data[arm],stats[arm] = trim(r),base.audit(r,task)
                hits[arm] = replay(r,arm=="treat")
                check(arm=="stock" or record[0]==hits[arm],"Online delay receipt differs from pointer replay")
                check(arm=="treat" or data[arm]==trim(ref), "Control does not match sealed H4")
            check(hits["stock"]==hits["observer"],"Observer not a no-op")
            f = fork(data["stock"],data["treat"],hits["treat"])
            check(bool(f)==bool(hits["stock"]) and (not f or
                  all(f[k]==hits["stock"][0][k] for k in ("tick","head","previous_slot","frontier","t2t"))),
                  "Unexplained first delay")
            row = dict(index=i,order=order,reg=tag,arms=stats,raw_sha256=hashes,first=f,
                       ids_equal=data["stock"]["output_ids"]==data["treat"]["output_ids"],
                       stock_sites=len(hits["stock"]), held=len(hits["treat"]),
                       all_held=[dict(site=s,utilization=utilization(data["treat"],s["head"],s["tick"]))
                                 for s in hits["treat"]])
            rows.append(row)
            print(base.js(row),flush=True)
    check(sum(r["first"] is not None for r in rows)>=2,"Fewer than two measured forks")
    totals = {arm:{k:sum(r["arms"][arm][k] for r in rows) for k in ("N","F","Q","correct")} for arm in ARMS}
    base.save(a.out/"complete.json",dict(panel=SIX,requests=18,reg=tag,totals=totals,
              receipt_sha=base.hashed(rows),exposed=sum(bool(r["first"]) for r in rows),extension=False))


if __name__=="__main__":
    run()
