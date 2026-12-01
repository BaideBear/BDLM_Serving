"""GPU first-tail-OPEN fork. Not a decoding policy or an end-to-end benchmark."""
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

from bdlm_serving.methods.t2t.budget_family import Law
from .llada_open32 import B, Request, allowed_keys
from .llada_open32_run import SAMPLES_SHA, stack_identity, write


BASE = Path("/data1/project_data/gx-erqw-20261123")
H = BASE / "results/ordered-open32-paired-h-v1"
SAMPLES = BASE / "runtime/t2t-native-1125/prefix90/samples.json"
SUITE = "llada-first-tail-open-debt-visibility-v1"
LAW = Law(1, 8)


def need(cond, why):
    if not cond:
        raise RuntimeError(why)


def signed(path, expected=None):
    raw = path.read_bytes()
    h = sha256(raw).hexdigest()
    need(expected is None or h == expected, f"Receipt digest mismatch: {path}")
    return json.loads(raw), h


def differences(x, y):
    return dict(added=len(y.keys() - x.keys()), removed=len(x.keys() - y.keys()),
                replaced=sum(x[k] != y[k] for k in x.keys() & y.keys()))


def fork_geometry(req, event):
    tail = tuple(event["rows"])
    debt = tuple(sorted(req.dirty))
    need(tail == tuple(range(req.head+B, req.head+2*B)) and
         tuple(event["cold"]) == tail and not req.initialized.intersection(tail)
         and all(req.ids[r] == req.mask_id for r in tail), "Tail not cold or incomplete")
    # A previous boundary OPEN32 can leave more dirty rows than one ordinary Q
    # can pay. Replay the complete recorded debt; this fork is not a Q-capped policy.
    valid_head = range(max(req.origin, req.head), min(req.end, req.head+B))
    need(bool(debt) and set(debt) <= set(valid_head) and set(debt) <= req.initialized
         and list(debt) == event["dirty_before"] == req.records[-1]["dirty_after"],
         "Debt inconsistent with preceding forward or head bounds")
    return tail, debt


def redirect(stack, backend, rows, debt, tail, hide):
    """Attach last at each actual attention boundary, after the stock mask checker."""
    import torch
    seen = []
    def install(model, inputs):
        need(not seen and model is backend.model, "Unexpected second model invocation")
        def check(i, mod, args, kw):
            bias = kw["attention_mask"]
            pos = kw["position_ids"]
            n = len(debt)
            need(i == len(seen) and mod is backend.layers[i] and bias.is_cuda
                 and tuple(bias.shape[:3]) == (1,1,len(rows)) and
                 torch.equal(pos, pos.new_tensor([rows])), "Unexpected physical attention")
            cols = pos.new_tensor(debt)
            initial = bias[0, 0, :, cols]
            need(torch.all(initial == 0).item(), "Fresh keys missing from base mask")
            changed = bias.clone()
            if hide:
                changed[0, 0, n:, cols] = torch.finfo(bias.dtype).min
            need(torch.count_nonzero(changed != bias).item() == (len(tail)*n if hide else 0)
                 and torch.equal(changed[:, :, :n], bias[:, :, :n]),
                 "Mask intervention changed another edge or a head query")
            seen.append(i)
            return args, dict(kw, attention_mask=changed)
        for i, layer in enumerate(backend.layers):
            stack.enter_context(layer.register_forward_pre_hook(
                lambda m,a,kw,i=i: check(i,m,a,kw), with_kwargs=True))
    stack.enter_context(backend.model.register_forward_pre_hook(install))
    return seen


def fork(req, event):
    import torch
    be, bank = req.backend, req.backend.bank
    tail, debt = fork_geometry(req,event)
    union = debt+tail
    dev = be.device
    index = torch.tensor(union,device=dev)
    saved = [(k.index_select(-2,index), v.index_select(-2,index)) for k,v in bank.buffers]
    initialized, last_end = bank.initialized.copy(), bank.last_end
    rng = torch.cuda.get_rng_state(dev)
    def trial(mode):
        for (k,v),(ks,vs) in zip(bank.buffers,saved,strict=True):
            k.index_copy_(-2,index,ks)
            v.index_copy_(-2,index,vs)
        bank.initialized, bank.last_end = initialized.copy(), last_end
        torch.cuda.set_rng_state(rng, dev)
        rows = tail if mode == "stock" else union
        end = tail[-1]+1
        keys = {i for i in allowed_keys(rows,req.initialized,req.dirty) if i < end}
        with ExitStack() as stack:
            seen = None if mode=="stock" else redirect(stack,be,rows,debt,tail,mode=="hidden")
            proof, logits = be.project(rows,[req.ids[r] for r in rows],keys,end)
        need(proof["q"] == len(rows) and proof["F"]==1 and
             proof["expert_extra_calls"]==(0 if mode=="stock" else 19) and
             (seen is None or seen == list(range(20))), "Unqualified physical projection")
        need(logits.isfinite().all().item(), "Non-finite logits")
        edited = be.sample(logits,rows,tail,[req.ids[r] for r in tail],req.mask_id)
        head_kv = [(k.index_select(-2,index[:len(debt)]), v.index_select(-2,index[:len(debt)]))
                   for k,v in bank.buffers] if mode!="stock" else []
        return logits[:, -B:].clone(), edited, logits[:, :-B], head_kv

    stock, a, _, _ = trial("stock")
    need(a == {r:v for r,old,v in event["updates"]}, "Original OPEN did not replay actual token writes")
    hidden, b, hlog, hkv = trial("hidden")
    live, c, llog, lkv = trial("visible")
    repeat, bb, _, _ = trial("hidden")
    need(torch.equal(hidden,repeat) and b==bb and torch.equal(hlog,llog) and
         all(torch.equal(x,y) for xy,uv in zip(hkv,lkv,strict=True) for x,y in zip(xy,uv,strict=True)),
         "Same-shape repeat drift or causal leakage to parent")
    def effect(x, a, y, b):
        return dict(logits_equal=torch.equal(x,y), max_abs=(x.float()-y.float()).abs().max().item(),
                    top1_changed=(x.argmax(-1) != y.argmax(-1)).sum().item(),
                    writes=differences(a,b))
    return dict(debt=len(debt), debt_over_regular_Q=len(debt)>req.q,
                stock_Q=B, hidden_Q=len(union), visible_Q=len(union),
                stock_writes=len(a), hidden_writes=len(b), visible_writes=len(c),
                stock_to_hidden=effect(stock,a,hidden,b), hidden_to_visible=effect(hidden,b,live,c),
                stock_to_visible=effect(stock,a,live,c), deterministic_repeat=True, head_kv_equal=True)


def case(handle, task, prompt, row, q, cap):
    import torch
    from .llada_open32_cuda import CudaBackend
    first = next((i for i,e in enumerate(row["trace"]) if e.get("open",{}).get("kind")=="tail"),None)
    need(row["early_OPEN_F"] == sum(e.get("open",{}).get("kind")=="tail" for e in row["trace"]),
         "Exposure ledger drift")
    if first is None:
        return dict(exposed=False)
    model=handle["model"]
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(task["seed"])
        req=Request(CudaBackend(model,len(prompt)+cap),prompt,cap=cap,q=q,arm="L",law=LAW,
                    mask_id=handle["mask_id"],eos_ids=[handle["eos_id"]])
        for i in range(first):
            step=req.step()
            need(json.loads(json.dumps(step)) == row["trace"][i], f"Pre-OPEN trajectory diverged at {i}")
        event=row["trace"][first]
        need(req.pending is not None and req.pending.kind=="tail" and
             req._open_rejection(req.pending,B) is None and sorted(req.dirty)==event["dirty_before"]
             and set(event["dirty_before"]) <= set(event["masked_kv"]), "Wrong fork state")
        return dict(exposed=True, open_F=first+1, **fork(req,event))


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--lane", choices=["H0","H4"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    a=ap.parse_args()
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from experiments.t2t.serving_slots.llada_fixed_family_eval import CAP
    ckpt=a.checkpoint or Path(os.environ["BDLM_VIS_CHECKPOINT"])
    tasks=load_tasks(SAMPLES)
    _, sh=signed(SAMPLES,SAMPLES_SHA)
    source_hash=sha256(Path(__file__).read_bytes()).hexdigest()
    handle=None
    a.out.mkdir(mode=0o700,exist_ok=True,parents=True)
    receipts={}
    for q in (4,8,16):
        root=H/a.lane/f"q{q}"
        seal,sealhash=signed(root/"complete.json")
        reg,rh=signed(root/"registration.json",seal["registration_sha256"])
        need(reg["stack"]["gpu"]==os.environ.get("CUDA_VISIBLE_DEVICES") and reg["cap"]==CAP and
             reg["samples_sha256"]==sh and reg["indices"]==list(range(0 if a.lane=="H0" else 1,90,2)),
             "GPU, suite or registration mismatch")
        handle=handle or worker.load(ckpt)
        need(stack_identity(handle,SimpleNamespace(q=q),LAW)==reg["stack"], "Not the sealed GPU/runtime")
        for i in reg["indices"]:
            name=f"{i:02d}-L.json"
            row,digest=signed(root/name,seal["cases"][name])
            task=tasks[i]
            need(row["registration_sha256"]==rh and all(row[k]==task[k] for k in
                 ("index","seed","task_id","dataset")), "Mismatched request")
            native=json.loads((worker.reference_root()/f"{i:02d}-native32.json").read_bytes())
            prompt,_=worker.canonical_prompt(handle["tok"],task,native["prompt_ids"])
            need(sha256(json.dumps(prompt,separators=(",",":")).encode()).hexdigest()==row["input_sha256"],
                 "Prompt mismatch")
            result=dict(schema=SUITE,source_sha256=source_hash,parent_sha256=digest,
                        parent_seal_sha256=sealhash,lane=a.lane,q=q,index=i,
                        **case(handle,task,prompt,row,q,CAP))
            out=a.out/f"q{q}-{i:02d}.json"
            write(out,result)
            receipts[out.name]=sha256(out.read_bytes()).hexdigest()
    write(a.out/"complete.json",dict(schema=SUITE,lane=a.lane,source_sha256=source_hash,
                                      sample_sha256=sh,cases=receipts))


if __name__=="__main__":
    main()
