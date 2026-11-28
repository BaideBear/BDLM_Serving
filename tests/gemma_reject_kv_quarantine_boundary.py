"""Deterministic CUDA fixture for the installed WaveKV quarantine hooks."""
from types import SimpleNamespace as NS

import torch

from bdlm_serving.methods.t2t.unified_rows import Params
from experiments.t2t.serving_slots import gemma_reject_kv_quarantine as factor
from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV

ORIGIN = 5
LAYERS = 30


def spec(q):
    return dict(offer=q, synthetic=True, layers=LAYERS, origin=ORIGIN, stale_rows=q+2,
                ordinary_rows=[0,q+5], ordinary_repaid=[0], closing_hard=[q+2,q+3,q+4],
                closing_widths=[q,4], verify_width=1)


def run(q):
    device = torch.device("cuda", torch.cuda.current_device())
    origin, b = ORIGIN, 256
    ids = torch.arange(b,device=device)[None]+1000
    positions = tuple(range(origin,origin+q+6))
    bank = WaveKV(b)
    bank._layer_count = LAYERS
    native, observed = {}, []
    plans = []
    req = NS(fixed_q=q,params=Params(0,0),keep_rejected_noise=None,stop_observer=None,
             origin=origin,tail=None,rebuild=False,cursor=0,tick=1,status="ready",bank=bank)
    head = NS(ordinal=0,can_sample=True,rows=NS(dirty=set()),sampler=NS(ids=ids,consume=lambda *a: None))
    req._head_canvas = lambda: head

    def attn(pos, input_ids, verify_checks):
        bank.begin(pos,origin,device)
        for L in range(LAYERS):
            prefix = 2 + L % 3
            stored = {p: float(v) for p,v in zip(pos,input_ids,strict=True)}
            key = torch.tensor([*range(prefix), *input_ids],device=device,dtype=torch.float32)[None,None,:,None]
            value = key + 3001
            query = torch.zeros((1,1,len(pos),1),device=device)
            mask = torch.ones((1,1,len(pos),prefix+len(pos)),device=device,dtype=torch.bool)
            mask[...,0] = False
            # Exercise the active request hook, and compare the actual tensor payload to a separate ID oracle.
            k,v,allowed = bank.extend(L,query,key,value,mask)
            native.update(stored)
            if not verify_checks:
                continue
            pending = req.quarantine_pending
            expected = [native[p] for p in sorted(native) if p not in pending or p in pos]
            expected_k = torch.tensor([*range(prefix), *expected],device=device)[None,None,:,None]
            expected_mask = torch.ones_like(allowed)
            expected_mask[...,0] = False
            assert torch.equal(k,expected_k) and torch.equal(v,expected_k+3001)
            assert allowed.shape == (1,1,len(pos),prefix+len(expected)) and torch.equal(allowed,expected_mask)
            out = torch.nn.functional.scaled_dot_product_attention(query,k,v,attn_mask=allowed)
            assert torch.allclose(out,(expected_k[...,1:,:]+3001).mean(dim=-2,keepdim=True))
            store_k,store_v = bank.buffers[L]
            for p,val in stored.items():
                assert store_k[...,p-bank.base,:].item()==val
                assert store_v[...,p-bank.base,:].item()==val+3001
            observed.append((req.tick,L,len(pos),prefix,k.shape[-2]))

    class Decoder(torch.nn.Module):
        def forward(self, *, decoder_input_ids, decoder_position_ids):
            attn(tuple(decoder_position_ids[0].tolist()),decoder_input_ids[0].tolist(),True)

    decoder=Decoder()
    req.model=NS(model=NS(decoder=decoder))

    def execute(states, offer, route, pos, *, decision=None, opened):
        assert 0 < len(pos) <= offer and states == [head] and not opened
        local = [p-origin for p in pos]
        decoder(decoder_input_ids=ids[:,local],decoder_position_ids=torch.tensor([pos],device=device))
        head.rows.dirty-=set(local)
        plans.append(dict(route=route,width=len(pos),rows=local))
        return {"encoded":False}

    def advance(offer):
        if head.can_sample:
            route, local = "ordinary", spec(q)["ordinary_rows"]
        elif head.rows.dirty:
            route, local = "ordinary",sorted(head.rows.dirty)
        else:
            route, local = "verify",[0]
        out=req._execute([head],offer,route,tuple(origin+i for i in local),opened=False)
        req.tick+=1
        return out["quarantine"]

    req._advance,req._execute=advance,execute
    req=factor.install(req,True)
    for k in range(0,len(positions),q):
        pos=positions[k:k+q]
        attn(pos,[p-origin+8000 for p in pos],False)
    # Inject starting debt only in this fixture; row tags let us observe literal old/new keys.
    req.quarantine_pending.update({origin+i:i+1000 for i in range(q+2)})
    m1=req._advance(q)
    assert m1["repaid"]==[origin] and len(m1["removed"])==q+1 and not m1["forced"]
    assert len(req.quarantine_pending)==q+1
    head.can_sample=False
    head.rows.dirty=set(spec(q)["closing_hard"])
    m2=req._advance(q)
    assert len(m2["forced"])==q-3 and len(m2["after"])==4 and len(m2["removed"])==4
    assert set(spec(q)["closing_hard"]) <= set(plans[1]["rows"]) and not head.rows.dirty
    m3=req._advance(q)
    assert len(m3["forced"])==4 and not m3["removed"] and not m3["after"]
    assert not req.quarantine_pending and not head.rows.dirty
    m4=req._advance(q)
    assert not m4["removed"] and not m4["forced"] and not m4["before"]
    assert [p["width"] for p in plans]==[2,q,4,1] and plans[-1]["route"]=="verify"
    assert len(observed)==4*LAYERS
    return dict(**spec(q),passed=True,checked_layer_calls=len(observed),plans=plans,
                ordinary_repaid_count=1,forced_close_count=q+1,receipts=[m1,m2,m3,m4])
