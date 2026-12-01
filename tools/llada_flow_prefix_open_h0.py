"""Hard Q64 compact Flow W2: gate only optional first successor opening."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
from inspect import unwrap
import json
import os
from pathlib import Path
from types import MethodType
from unittest.mock import patch

from bdlm_serving.methods.t2t.close_overlap import prefix_open_allowed
from tools import llada_flow_active_w2_study as base
from tools.llada_flow_t2t_delay_eval import CONTROLS, MODEL, UUID, fork, trim
from tools.llada_flow_t2t_delay_exposure import B, MASK, PARENT, SIX, check

NAME = "llada-flow-prefix-open-half-h0-six-v1"
THRESHOLD = (1, 2)
ARMS = ("stock", "observer", "treat")
EOS, CAP = 156892, 2048
H0_PARENT = base.ROOT / "results/llada-flow-t2t-delay-h0-six-v2"
RAW_SHA = "08e5949003c265a05401fbf358340890e1a8a6e867ef0a60822acce341ee7fb2"
SHARED_SHA = "8d5d20e52093ee9615d8fa7609c216a4f626d0bc5e1f9c7211d31a992b134dcd"


def shot(values, *, lo, plen, cap, tick, ordinal, previous_slot, frontier, native):
    start, end = max(0, plen-lo), min(B, plen+cap-lo)
    generated = values[start:end]
    check(bool(generated), "Optional open had no valid generated head rows")
    decoded = next((j for j, token in enumerate(generated) if token in (MASK, EOS)),
                   len(generated))
    flags = [j < decoded for j in range(len(generated))]
    need = (len(generated) + 1)//2
    shared = prefix_open_allowed(accepted=flags, threshold=THRESHOLD, native_open=native,
                                 compulsory=False, resident=False, ended=False)
    check(shared == (native and decoded >= need), "Shared predicate disagrees with prefix length")
    return dict(tick=tick, head=lo, ordinal=ordinal, previous_slot=previous_slot,
                frontier=frontier, native=native, valid=len(generated), decoded=decoded,
                need=need, generated_eos=EOS in generated, hold=native and not shared)


def replay(r, apply, *, decide=shot):
    """Replay all stock/treatment spawn decisions from real pre-forward and write tape."""
    plen = len(r["prompt_ids"])
    check(r["cap"] == CAP, "Wrong cap")
    first = plen//B*B
    limit = (plen+CAP+B-1)//B*B
    blocks = (limit-first)//B
    c, right, done = 0, 1, False
    canvas = r["prompt_ids"] + [MASK]*(limit-plen)
    completed, steps, stats = set(), Counter(), Counter()
    frontier, decisions = {}, []
    for j, t in enumerate(r["ticks"]):
        check(not done and (t["head"], t["commit"], t["right"], t["open"]) ==
              (first+c*B, c, right, right-c), "Pointer replay mismatch")
        check(len(t["slots"]) == right-c, "Missing physical slot")
        old_c = c
        for g, s in enumerate(t["slots"], c):
            lo = first+B*g
            check(s["ids"] == canvas[lo:lo+B] and s["prompt"] ==
                  [p < plen for p in range(lo,lo+B)], "Incoming canvas mismatch")
            canvas[lo:lo+B] = s["new"]
            steps[g] += 1
            if s["fin"] or steps[g] >= B+17:
                completed.add(g)
            frontier[g] = s["frontier"]
        while c in completed:
            lo = first+B*c
            c += 1
            if EOS in canvas[lo:lo+B]:
                canvas[lo+B:] = [EOS]*(limit-lo-B)
                done = True
                break
            if c == blocks:
                done = True
                break
        while not done and right-c < 2 and right < blocks:
            if right == c:
                stats["compulsory"] += 1
                right += 1
                continue
            check(right == c+1, "Not a first optional W2 successor")
            fr = frontier.get(c, 0.)
            if fr < .8:
                # The parent itself rejects this optional decision. Never read its
                # prefix to change that outcome, especially for a newly opened head.
                check(not prefix_open_allowed(accepted=[], threshold=THRESHOLD, native_open=False,
                      compulsory=False, resident=False, ended=False), "Native rejection was overridden")
                stats["native_denied"] += 1
                break
            lo = first+c*B
            s = decide(canvas[lo:lo+B], lo=lo, plen=plen, cap=CAP, tick=j+1,
                       ordinal=c, previous_slot=c-old_c, frontier=fr, native=True)
            decisions.append(s)
            if apply and s["hold"]:
                break
            right += 1
    output = canvas[plen:plen+CAP]
    if EOS in output:
        output = output[:output.index(EOS)+1]
    check(output == r["output_ids"], "Terminal output replay mismatch")
    return decisions, stats, done


def census(*, decide=shot, policy=None):
    check(sha256((base.D/"registration.json").read_bytes()).hexdigest() == PARENT, "Wrong H4 archive")
    seal = base.read(base.D/"complete.json")
    check((seal["pairs"], seal["requests"], seal["reg"]) == (90, 180, PARENT), "Unsealed archive")
    h0 = base.read(H0_PARENT/"complete.json")
    receipt = [json.loads(s) for s in (H0_PARENT/"receipts.ndjson").read_text().splitlines()]
    check(base.hashed(receipt) == h0["receipt_sha"], "H0 control receipt mismatch")
    by_id = {x["index"]: x for x in receipt}
    stats, per_case, hashes = Counter(), [], []
    for i in range(90):
        ar = (base.D/f"{i:02d}-active_w2.json").read_bytes()
        hashes.append(sha256(ar).hexdigest())
        r = json.loads(ar)
        xs, c, done = replay(r, False, decide=decide)
        check(done and r["index"]==i and r["arm"]=="active_w2" and
              r["official"][0]["spawn_threshold"]==.8, "Wrong/uncompleted stock case")
        hits = [s for s in xs if s["hold"]]
        stats.update(c)
        stats.update(native_open=len(xs), deferred=len(hits), requests=bool(hits),
                     deferred_with_eos=sum(s["generated_eos"] for s in hits))
        per_case.append(dict(index=i, native_open=len(xs), deferred=len(hits), first=hits[0] if hits else None))
        if i in SIX:
            p = H0_PARENT/f"{i:02d}-stock.json"
            check(sha256(p.read_bytes()).hexdigest() == by_id[i]["raw_sha256"]["stock"],
                  "H0 stock file differs from sealed receipt")
            old = base.read(p)["row"]
            check(trim(old)==trim(r) and replay(old,False,decide=decide)[0]==xs,
                  "Same-H0 stock differs from archive")
    check(sha256("".join(hashes).encode()).hexdigest()==RAW_SHA, "Wrong raw90 fingerprint")
    panel = [per_case[i] for i in SIX]
    rule = dict(policy=policy) if policy else dict(threshold=THRESHOLD)
    return dict(parent=PARENT, raw_sha=RAW_SHA, counts=dict(stats), **rule,
                panel=panel, panel_exposed=sum(bool(r["first"]) for r in panel), rows=per_case)


def transform(source, name):
    fn, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    spawn, = [n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == "spawn_all"]
    gate, = [n for n in ast.walk(spawn) if isinstance(n, ast.If) and
             ast.unparse(n.test) == "rp[b] > cp[b] and spawn_signal != 'fixed'"]
    check(ast.unparse(gate.body[-1]) == "if float(blk_frontier[rightmost, b].item()) < spawn_threshold:\n    break",
          "Native threshold must stay first")
    gate.body += ast.parse(
        "if self._prefix_open_veto(x.data, b, cp[b], rp[b], block_locs[cp[b]].start, "
        "prompt_length, gen_length, float(blk_frontier[rightmost, b].item())):\n    break"
    ).body
    loop, = [n for n in fn.body if isinstance(n, ast.While)]
    ix, = [j for j, n in enumerate(loop.body) if isinstance(n, ast.Assign)
           and ast.unparse(n.targets[0]) == "output" and isinstance(n.value, ast.Call)
           and ast.unparse(n.value.func) == "self.model"]
    loop.body[ix:ix] = ast.parse("self._observe_geometry(o_start, commit_ptr, right_ptr, "
                                "tail_start, kvpos, attn_mask, seq_idx, total_length)").body
    return ast.fix_missing_locations(ast.Module([fn], []))


def factory(parent, code, arm, recorded, *, decide=shot):
    class PrefixOpen(parent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if arm == "stock":
                return

            def veto(canvas, b, c, r, lo, plen, cap, frontier):
                check(b==0 and r==c+1 and self.compact and cap==CAP and self.ticks,
                      "Not an optional native Q64 head decision")
                x = decide(canvas[b, lo:lo+B].tolist(), lo=lo, plen=plen, cap=cap, ordinal=c,
                           tick=len(self.ticks), previous_slot=c-self.ticks[-1]["commit"],
                           frontier=frontier, native=True)
                recorded.append(x)
                return arm == "treat" and x["hold"]

            native = self.generate.__func__
            ns = dict(unwrap(native).__globals__)
            check("torch" in ns, "Missing upstream runtime globals")
            self.owner._prefix_open_veto = veto
            exec(code, ns)
            self.generate = MethodType(ns[native.__name__], self.owner)

    return PrefixOpen


def main(*, name=NAME, decide=shot, policy=None, smoke=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "run", "exposure"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    exposure = census(decide=decide, policy=policy)
    if a.mode == "exposure":
        print(base.js(exposure))
        return
    from bdlm_serving.methods.flowblock import control, llada_active_w2 as module
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from bdlm_serving.methods.t2t import close_overlap
    import torch

    check(exposure["panel_exposed"]>=2 and
          sha256(Path(close_overlap.__file__).read_bytes()).hexdigest()==SHARED_SHA and
          os.environ.get("PACKED_FULL_CACHE")=="0", "Unqualified exposure/shared source/cache")
    path = CONTROLS/"flowblock_packed.py"
    source = path.read_bytes()
    check(sha256(source).hexdigest()==module.PACKED, "Upstream packed source drift")
    prev = base.read(H0_PARENT/"registration.json")
    for module_file, tag in ((module.__file__, "parent_adapter"), (base.__file__, "parent_collector")):
        check(sha256(Path(module_file).read_bytes()).hexdigest()==prev["spec"][tag], "H0 parent module drift")
    code = compile(transform(source,"flowblock_joint_generate_packed"), str(path), "exec")
    if a.mode == "check":
        exec(code, {"torch":torch})
        check(shot([EOS, 7, 8, MASK]+[9]*28,lo=32,plen=33,cap=4,tick=1,ordinal=0,
              previous_slot=0,frontier=.9,native=True)["decoded"]==2, "Prompt/cap prefix smoke")
        if smoke is not None:
            smoke()
        print(base.js({k:v for k,v in exposure.items() if k!="rows"}),flush=True)
        return
    check(os.environ["CUDA_VISIBLE_DEVICES"]==UUID and torch.cuda.device_count()==1 and
          str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")==UUID[4:], "Wrong H0")
    samples = base.DATA/"samples.json"
    check(sha256(samples.read_bytes()).hexdigest()==base.read(base.D/"registration.json")["samples_sha256"],
          "Frozen samples drift")
    h = worker.load(MODEL)
    check(h["mask_id"]==MASK and h["eos_id"]==EOS and
          all(h[k]==prev[k] for k in ("fingerprint","weights","scorer")), "H0 model or scorer drift")
    from bdlm_serving.evaluation.frozen90 import load_tasks
    tasks = load_tasks(samples)
    rule = (dict(policy=policy, eos="Only currently present valid generated EOS vetoes a fresh "
                                   "optional open; no latch and no change to commit or stop")
            if policy else dict(threshold=THRESHOLD, eos="Stop counting the prefix at generated EOS; "
                                                        "do not change native commit or stop"))
    stamp = dict(id=name, panel=SIX, arms=ARMS, q=64, cap=CAP,
                 gpu=UUID, torch=str(torch.__version__), shared=SHARED_SHA, parent=RAW_SHA,
                 source=os.environ["BDLM_FLOW_PREFIX_SOURCE"], fingerprint=h["fingerprint"],
                 weights=h["weights"], scorer=h["scorer"], pid=os.getpid(), expansion=False, **rule)
    base.save(a.out/"registration.json",stamp)
    base.save(a.out/"exposure.json",exposure)
    rows, parent = [], module.ActiveW2
    with patch.object(control,"control_directory",lambda _:CONTROLS):
        for k,i in enumerate(SIX):
            ref = base.read(H0_PARENT/f"{i:02d}-stock.json")["row"]
            task = tasks[i]
            ids,_ = worker.canonical_prompt(h["tok"],task,ref["prompt_ids"])
            data, stats, shots, hashes = {}, {}, {}, {}
            order = ARMS[k%3:]+ARMS[:k%3]
            for arm in order:
                record = []
                torch.manual_seed(task["seed"])
                with patch.object(module,"ActiveW2",factory(parent,code,arm,record,decide=decide)):
                    r = base.one(h,task,ids,"active_w2")
                raw = a.out/f"{i:02d}-{arm}.json"
                base.save(raw,dict(row=r,decisions=record,reg=base.hashed(stamp)))
                hashes[arm] = sha256(raw.read_bytes()).hexdigest()
                data[arm] = trim(r)
                shots[arm], _, done = replay(r,arm=="treat",decide=decide)
                if arm != "stock":
                    check(record==shots[arm], "Online optional decisions differ from full replay")
                if arm != "treat":
                    check(trim(ref)==data[arm], "Control did not match previously verified same-H0 stock")
                if not done or r["remaining_masks"]:
                    check(arm=="treat", "Stock run did not converge")
                    # Raw hooks and forward tape retain the actual charged failure.
                    widths = [c["physical_rows"] for c in r["calls"]]
                    check(all(t==widths for t in r["layers"]) and max(widths[1:])<=64, "Failure width")
                    stats[arm] = dict(N=0,F=len(widths)-1,Q=sum(widths[1:]),correct=False,
                                      failure="native_incomplete")
                else:
                    stats[arm] = dict(base.audit(r,task),failure=None)
            held = [s for s in shots["treat"] if s["hold"]]
            f = fork(data["stock"],data["treat"],held)
            check((f is None)==(exposure["rows"][i]["first"] is None) and
                  (not f or held[0]==exposure["rows"][i]["first"]), "Archived first fork not reproduced")
            row = dict(index=i,order=order,arms=stats,hashes=hashes,first=f,held=len(held),
                       ids_equal=data["stock"]["output_ids"]==data["treat"]["output_ids"])
            rows.append(row)
            print(base.js(row),flush=True)
    check(sum(bool(r["first"]) for r in rows)>=2, "Too few measured first forks")
    totals = {arm:{k:sum(r["arms"][arm][k] for r in rows) for k in ("N","F","Q","correct")} for arm in ARMS}
    base.save(a.out/"complete.json",dict(totals=totals,rows=rows,reg=base.hashed(stamp),expansion=False))


if __name__ == "__main__":
    main()
