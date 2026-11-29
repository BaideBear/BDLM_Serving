"""n164 frozen90 ordered MASK / right-edge prefix p-only run, on the sealed H stack."""
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

ROOT = Path("/data1/project_data/gx-erqw-20261123")
RT = ROOT / "runtime"
OLD = "llada-q16-strong085-fixed-prefix-h0h4-grid90-v4"
TAG = "ordered-mask-right-prefix-1130-v1"
OUT = ROOT / "results" / TAG
sys.path.insert(0, str(RT / OLD))
import llada_q16_strong_prefix_grid as parent

p = parent.prior
small = parent.small


def register(lane):
    ix, gpu, lock, ino, *_ = small.BOARDS[lane]
    h = p.hand.lifecycle.g.lines(ROOT / "results" / OLD / lane / "handoff.ndjson")[-1]
    assert h["phase"] == "returned" and h["gpu_uuid"] == gpu
    return dict(lane=lane, gpu=gpu, index=ix, lock=str(lock), inode=ino, holder=h,
                indices=list(range(int(lane == "H4"), 90, 2)), budgets=[16, 8, 4],
                arms=parent.ARMS, mask=.85, t2t=.50, frontier_width=0, prefix="right",
                manifest=p.MANIFEST, coverage=small.COVERAGE_SHA, runner=p.sha(Path(__file__)))


def bind(out):
    r = p.read(out / "registration.json")
    assert out == OUT / r["lane"] and r == register(r["lane"])
    return r


def work(mode, out):
    import torch
    from bdlm_serving.evaluation import frozen90
    from bdlm_serving.methods.t2t import unified_rows as u
    from experiments.t2t.serving_slots import shared_llada_worker as w
    r = bind(out)
    src = RT / parent.PARENT / "active_coverage.py"
    assert p.sha(src) == small.COVERAGE_SHA and p.sha(p.SAMPLES) == p.MANIFEST
    coverage = p.hand.module("bdlm_serving.methods.t2t.active_coverage", src)
    tasks = frozen90.load_tasks(p.SAMPLES)
    assert len(tasks) == 90 and callable(w.evaluate_fixed)
    if mode == "check":
        return
    assert mode == "run" and torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == r["gpu"]
    with redirect_stdout(sys.stderr):
        h = w.load(p.CKPT)
    old = p.read(p.OLD_H0 / "loaded.json")
    assert (h["fingerprint"], h["weights"], h["scorer"]) == (old["checkpoint"], old["weights"], old["scorer"])
    p.save(out / "loaded.json", dict(pid=os.getpid(), gpu=r["gpu"], registration=p.sha(out/"registration.json")))
    receipts = []
    for i in r["indices"]:
        for q in r["budgets"]:
            for label in parent.order(i):
                num, den = parent.ARMS[label]
                tape, result = [], []
                def select(offer, b, head, next_block=None, *, opened=False, params=u.Params()):
                    assert not opened and (offer, b, params) == (q, 32, u.Params(0, 0))
                    call = coverage.ordinary_call(q, b, (head,), sampling_open=bool(head.masks),
                              law=coverage.Law(num,den), frontier_width=0, separate_first_visits=False,
                              resample_paid=False, allow_subblock_full=False)
                    masks = sorted(set(call.sampled)-set(call.optional_prefix))
                    candidates = sorted(head.masks-head.dirty)
                    available = sorted((v for v in head.resident-head.dirty if head.masks and v<min(head.masks)), reverse=True)
                    room = q-len(call.paid_dirty)
                    k = min(len(available), room*num//den, max(0,room-bool(candidates))) if head.masks else 0
                    assert masks == candidates[:room-k] and sorted(call.optional_prefix) == sorted(available[:k])
                    cold = tuple(v for v in masks if v not in head.resident)
                    tape.append([list(call.rows),list(call.sampled),list(call.optional_prefix)])
                    return u.RowDecision(call.rows,call.paid_dirty,tuple(masks),call.optional_prefix,cold,call.sampled,False)
                evaluate = w.evaluate_fixed
                def tap(*args, **kwargs):
                    assert "admission" not in kwargs
                    result.append(evaluate(*args,**kwargs,admission=.85))
                    return result[-1]
                with redirect_stdout(sys.stderr), patch.object(u,"plan_rows",select), patch.object(w,"evaluate_fixed",tap):
                    w.evaluate(h,tasks[i],q,u.Params(0,0))
                a, = result
                assert len(tape) == len(a["trace"]) == a["F"] and a["projection_modules"] == 20
                assert sum(len(v[0]) for v in tape) == a["decoder_Q"]
                for e,(s,m,pre) in zip(a["trace"],tape):
                    assert e["rows"] == s and e["sampled"] == m and e["prefix"] == pre
                    assert not e["tail_opened"] and e["layer_physical_q"] == [len(s)]*20 and len(s)<=q
                case = out/f"q{q}-{i:02}-{num}of{den}.json"
                p.save(case,dict(p=label,actual=a,ordered_rows=tape))
                meta = {k:a[k] for k in ("N","F","decoder_Q","correct","failure")}
                row = dict(q=q,i=i,p=label,**meta,optional_prefix_Q=sum(len(v[2]) for v in tape),sha=p.sha(case))
                print(json.dumps(row),flush=True)
                receipts.append(row)
    p.save(out/"complete.json",dict(cases=receipts))


if __name__ == "__main__":
    mode, arg = sys.argv[1:]
    if mode == "register":
        d=OUT/arg
        d.mkdir(exist_ok=False,parents=True,mode=0o700)
        p.save(d/"registration.json",register(arg))
    elif mode in ("check","run"):
        work(mode,Path(arg))
    else:
        assert mode=="guard"
        r=bind(OUT/arg)
        h=r["holder"]
        boards={arg:(r["index"],r["gpu"],r["lock"],r["inode"],h["pid"],h["start_ticks"],r["indices"])}
        ns=dict(vars(p),OUT=OUT,BOARDS=boards,bind=bind,__file__=__file__)
        ns["preflight"]=FunctionType(p.preflight.__code__,ns)
        FunctionType(p.guard_run.__code__,ns)(arg)
