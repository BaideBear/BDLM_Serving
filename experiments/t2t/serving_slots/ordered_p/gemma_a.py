"""Run the paired Q64/Q128 ordered-prefix grid with optional close optimization OFF."""
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch


def emit(row):
    print(json.dumps(row, separators=(",", ":"), allow_nan=False),flush=True)


def main(lane):
    here=Path(__file__).resolve().parent
    import bdlm_serving.methods.t2t as methods
    import experiments.t2t.serving_slots as slots
    for pkg in (slots,methods):
        pkg.__path__=[str(here),*pkg.__path__]
    import torch
    import run, strong128, zero_factor, zero_factor128
    from bdlm_serving.evaluation import frozen90
    from experiments.t2t.serving_slots import gemma_ordinary as go
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    seed_manifest=json.loads((here/"registration.json").read_bytes())
    uuid=seed_manifest["uuid"][lane]
    assert uuid==os.environ["CUDA_VISIBLE_DEVICES"] and torch.cuda.device_count()==1
    assert hashlib.sha256(run.SAMPLES.read_bytes()).hexdigest()=="bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
    proc=AutoProcessor.from_pretrained(run.MODEL,local_files_only=True)
    model=DiffusionGemmaForBlockDiffusion.from_pretrained(run.MODEL,local_files_only=True,dtype=torch.bfloat16,
          attn_implementation="sdpa",experts_implementation="grouped_mm",device_map={"":"cuda:0"}).eval()
    tasks=frozen90.load_tasks(run.SAMPLES)
    ids=seed_manifest["schedule"][lane]
    assert sorted(ids+seed_manifest["schedule"]["A3" if lane=="A1" else "A1"])==list(range(90))
    resumed=json.loads((here/"resume.json").read_text()) if (here/"resume.json").exists() else {}
    skip={tuple(v) for v in resumed.get(lane,[])}
    emit(dict(kind="loaded", pid=os.getpid(),gpu=uuid,indices=ids,close=False,resumed=len(skip)))
    arms=[(0,1),(1,8),(1,4),(3,8)]
    for i in ids:
        t=tasks[i]
        data=proc.apply_chat_template([dict(role="user",content=t["prompt"])],tokenize=True,
             add_generation_prompt=True,return_dict=True,return_tensors="pt").to(model.device)
        for q in (64,128):
            for num,den in arms[i%4:]+arms[:i%4]:
                if (i,q,num,den) in skip:
                    continue
                assert run.apps(uuid)==f"{os.getpid()}, {uuid}"
                choose=go.ordinary_call
                tape=[]
                def checked(*args,**kw):
                    assert kw["frontier_width"]==0 and (kw["law"].num,kw["law"].den)==(num,den)
                    c=choose(*args,**kw)
                    block,=args[2]
                    assert not c.full
                    clean=set(c.rows)-set(c.paid_dirty)-set(c.optional_prefix)
                    uninit=set(range(block.start,block.start+block.size))-block.resident-block.dirty
                    pool=(uninit if uninit else block.masks-block.dirty)
                    assert sorted(clean)==sorted(pool)[:len(clean)]
                    prefix=sorted((v for v in block.resident-block.dirty if block.masks and v<min(block.masks)),reverse=True)
                    assert sorted(c.optional_prefix)==sorted(prefix[:len(c.optional_prefix)])
                    tape.append([list(c.rows),list(c.optional_prefix)])
                    return c
                def install(req,enabled,notes,torch_,*rest,**kw):
                    assert req.prefix_order=="right" and not req.shared_ordinary and (req.law.num,req.law.den)==(num,den)
                    req.shared_ordinary=True
                    (zero_factor128 if q==128 else zero_factor).install(req,False,notes,torch_,*rest,**kw)
                with patch.object(go,"ordinary_call",checked):
                    if q==128:
                        # Historical loader requires True; the injected install above binds
                        # the actual close handler to False. Audit every resulting route.
                        with patch.object(strong128,"install",install):
                            out,tr=strong128.run_arm(model,data,t,q,den,True,proc,num=num)
                        # The disabled optimization records opportunities, not calls.
                        for f in tr["notes"]:
                            tick=f["tick"]
                            assert "actual_q" not in f and "verified_argmax" not in f
                            assert tr["steps"][tick]["route"]=="drain"
                            assert tr["positions"][tick]==f["prior_positions"]
                        strong128.verify_arm(out,json.loads(json.dumps(dict(tr,notes=[]),allow_nan=False)),q)
                    else:
                        with patch.object(run,"install",install):
                            out,tr=run.arm(model,data,t,q,den,False,proc,num=num)
                assert tape and all(e["route"]!="verify_paid_prefix" for e in tr["steps"])
                assert out["decoder_Q"]==sum(map(len,tr["positions"])) and out["F"]==out["decoder_F"]+out["encoder_F"]
                emit(dict(kind="case",q=q,p=[num,den],i=i,seed=t["seed"],input_sha256=out["input_sha256"],
                          **{k:out[k] for k in ("correct","N","F","decoder_F","encoder_F","decoder_Q")},
                          optional_prefix_Q=sum(len(row[1]) for row in tape),close=False,
                          ids=out["output_ids"],projections=tr["positions"],tape=out["tape"]))
    emit(dict(kind="done",cases=len(ids)))


if __name__=="__main__":
    main(sys.argv[1])
