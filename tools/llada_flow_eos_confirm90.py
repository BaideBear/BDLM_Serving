"""Formal paired confirmation, reusing six sealed EOS-veto pairs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

from tools import llada_flow_eos_open_veto_h0 as rule

x = rule.runner
b = x.base
NAME = "llada-flow-eos-open-veto-confirm90-v1"
SIX = b.ROOT / "results" / rule.NAME
BOARD = (x.UUID, "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e")
SEALS = {
    "complete.json": "2853f258f32ba322bff39910c0b17c0eed8f11070eb52b1a18c2375095a13d13",
    "registration.json": "89278fed7ece22ce27af1b6b14f84954c43d1d2d1024534f9adb5c68515e3dc0",
    "receipts.ndjson": "2646a2fa0c3460704fb18cab07e501d1a491e0e058f81ff3471e638edc5afaa2",
}


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def spec(plan):
    for f, digest in SEALS.items():
        x.check(sha(SIX/f) == digest, "Qualified six changed")
    sixreg = b.read(SIX/"registration.json")
    rows = b.read(SIX/"complete.json")["rows"]
    x.check(tuple(r["index"] for r in rows) == x.SIX and
            sixreg["policy"] == rule.POLICY and sixreg["cap"] == x.CAP and
            sixreg["q"] == 64 and sixreg["gpu"] == BOARD[0], "Wrong reusable six")
    for r in rows:
        i = r["index"]
        for arm in x.ARMS:
            x.check(sha(SIX/f"{i:02d}-{arm}.json")==r["hashes"][arm], "Raw six changed")
        x.check(r["ids_equal"] and r["arms"]["stock"]==r["arms"]["observer"] and
                all(not r["arms"][a]["failure"] for a in x.ARMS), "Unqualified six case")
    ranks = plan["complement_indices"]
    x.check(plan["reserved_six"] == list(x.SIX) and list(map(len,ranks)) == [42,42] and
            sorted(ranks[0]+ranks[1]+list(x.SIX)) == list(range(90)) and
            plan["prior_F_loads"] == [4683,4678] and
            plan["prior_sha256"] == "4912036dca3e63feb8011ac1a761a148d134170a60eaa86de91d93dd69b1fc78" and
            plan["manifest_sha256"] == "2e67d12f5045d486d1676a4b9cd35718b0791ad1b2a3c81fdec86a27bd773e62",
            "Wrong partition")
    exposure = x.census(decide=rule.shot,policy=rule.POLICY)
    x.check(exposure["counts"]["deferred"]==70 and exposure["panel_exposed"]==4, "Parent archive drift")
    return dict(id=NAME, plan=plan, boards=BOARD, fresh_arms=["stock","treat"], q=64, cap=x.CAP,
                source=os.environ["BDLM_FLOW_PREFIX_SOURCE"], policy=rule.POLICY,
                qualified_six=dict(path=str(SIX), seals=SEALS,
                                   source=sixreg["source"], reused_arms=["stock","treat"]),
                parent_raw=x.RAW_SHA, packed_sha="7445d6865bfd9199795be8535546a49e1f9452f4a8b900e10317d5c6256b74ac",
                stock_contract="Fresh stock and treatment on assigned physical card for each of the 84; "
                               "archive parity is measured, not substituted for fresh stock.",
                h4_release="Do not start before Q16 completes and Socrates hands back the verified holder.")


def bill(raw, task, done):
    if done and not raw["remaining_masks"]:
        return dict(b.audit(raw,task),failure=None)
    widths = [c["physical_rows"] for c in raw["calls"]]
    x.check(all(r==widths for r in raw["layers"]) and len(widths)==len(raw["ticks"])+1 and
            all(q in (32,64) for q in widths[1:]), "Invalid raw failure bill")
    return dict(N=0,F=len(widths)-1,Q=sum(widths[1:]),correct=False,failure="native_incomplete",
                eos=raw["eos"],prefill_Q=widths[0])


def run(reg, rank, out):
    import torch
    from bdlm_serving.methods.flowblock import control, llada_active_w2 as module
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots import shared_llada_worker as worker

    actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    x.check(torch.cuda.device_count()==1 and os.environ["CUDA_VISIBLE_DEVICES"]==BOARD[rank]
            and actual==BOARD[rank][4:] and os.environ.get("PACKED_FULL_CACHE")=="0", "Wrong card/cache")
    prev = b.read(SIX/"registration.json")
    h = worker.load(x.MODEL)
    x.check(h["eos_id"]==x.EOS and h["mask_id"]==x.MASK and str(torch.__version__)==prev["torch"] and
            all(h[k]==prev[k] for k in ("fingerprint","weights","scorer")), "Changed qualified runtime")
    samples = b.DATA/"samples.json"
    x.check(sha(samples)==b.read(b.D/"registration.json")["samples_sha256"], "Samples drift")
    tasks = load_tasks(samples)
    path = x.CONTROLS/"flowblock_packed.py"
    x.check(sha(path)==reg["packed_sha"]==module.PACKED, "Packed source drift")
    code = compile(x.transform(path.read_bytes(),"flowblock_joint_generate_packed"),str(path),"exec")
    stamp = dict(reg=sha(out.parent/"registration.json"), source=reg["source"], gpu=BOARD[rank],
                 rank=rank, pid=os.getpid(), torch=str(torch.__version__), fingerprint=h["fingerprint"],
                 scorer=h["scorer"], indices=reg["plan"]["complement_indices"][rank])
    b.save(out/"registration.json",stamp)
    rows = []
    with patch.object(control,"control_directory",lambda _:x.CONTROLS):
        parent = module.ActiveW2
        for j,i in enumerate(stamp["indices"]):
            ref = b.read(b.D/f"{i:02}-active_w2.json")
            task = tasks[i]
            x.check(all(ref[k]==task[k] for k in ("index","seed","dataset","task_id")), "Task identity drift")
            ids,_ = worker.canonical_prompt(h["tok"],task,ref["prompt_ids"])
            stats, data, decisions, hashes = {}, {}, {}, {}
            order = ("treat","stock") if j%2 else ("stock","treat")
            for a in order:
                record = []
                torch.manual_seed(task["seed"])
                with patch.object(module, "ActiveW2", x.factory(parent,code,a,record,decide=rule.shot)):
                    raw = b.one(h,task,ids,"active_w2")
                dst = out/f"{i:02}-{a}.json"
                b.save(dst,dict(row=raw,decisions=record,rank=rank))
                hashes[a] = sha(dst)
                ds,_,done = x.replay(raw,a=="treat",decide=rule.shot)
                x.check(a=="stock" or record==ds, "Live EOS decisions differ from replay")
                stats[a],data[a],decisions[a] = bill(raw,task,done),x.trim(raw),ds
            actual_hits = [s for s in decisions["treat"] if s["hold"]]
            stock_hits = [s for s in decisions["stock"] if s["hold"]]
            fork = x.fork(data["stock"],data["treat"],actual_hits)
            x.check(actual_hits[:1]==stock_hits[:1], "First fork differs from fresh same-board stock")
            row = dict(index=i,rank=rank,identity={k:task[k] for k in ("seed","dataset","task_id")},
                       arms=stats,ids_equal=data["stock"]["output_ids"]==data["treat"]["output_ids"],
                       stock_matches_archive=data["stock"]==x.trim(ref), hashes=hashes,
                       first=fork, held=len(actual_hits), order=order)
            rows.append(row)
            print(b.js(row),flush=True)
    b.save(out/"complete.json",dict(rank=rank, count=len(rows), rows=rows, registration=stamp))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","check","run"))
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--rank",type=int,choices=(0,1))
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.mode=="register":
        b.save(a.out,spec(b.read(a.plan)))
        return
    x.check(a.rank is not None, "Missing rank")
    path = a.out.parent/"registration.json"
    reg = b.read(path)
    x.check(b.js(spec(b.read(a.plan)))==b.js(reg), "Preregistration mismatch")
    if a.mode=="run":
        run(reg,a.rank,a.out)


if __name__ == "__main__":
    main()
