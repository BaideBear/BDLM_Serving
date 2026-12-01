"""Bounded natural Q32 L witness, through its first paid mixed call only."""
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from unittest.mock import patch

import torch
from bdlm_serving.methods.t2t.budget_family import choose
from bdlm_serving.runtime.diffusiongemma import observe
from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas, FixedFamilyRequest
from experiments.t2t.serving_slots.gemma_unified_audit import projectors
from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV
if __package__:
    from .gemma_stock_open_parent import stock_prefix
else:
    from gemma_stock_open_parent import stock_prefix


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def phys(req, pos, invoke):
    with projectors(req.model) as (sites, positions), observe(req.model) as calls:
        event = invoke()
    need(positions == [list(pos)] and len(sites) == 85 and all(v == [len(pos)] for v in sites.values())
         and calls == [("decoder",len(pos))], "policy projection/physical bill")
    return event


@contextmanager
def mask_tape(req, pos):
    extend = WaveKV.extend
    masks = {}
    def extended(b, layer, q, k, v, mask=None):
        result = extend(b, layer, q, k, v, mask)
        need(b is req.bank and layer not in masks and len(b.live) > 0, "mask source")
        observed = result[2][..., -len(b.live):]
        keys = torch.tensor(b.live, device=q.device)
        queries = torch.tensor(pos, device=q.device)
        want = ((keys-req.origin)//256)[None,:] <= ((queries-req.origin)//256)[:,None]
        masks[layer] = observed.dtype == torch.bool and torch.equal(observed, want.expand_as(observed))
        return result
    with patch.object(WaveKV, "extend", extended):
        yield masks
    need(set(masks) == set(range(30)), "mask layer coverage")


def replay(req, head, tail, pos, *, watch_layer=None, grouped=True):
    """Same incoming state and selected rows. No sampler, scorer, or request step."""
    start = req.origin + 256*tail.ordinal
    h = sum(p < start for p in pos)
    bank = req.bank
    layers = req.model.model.decoder.layers
    if watch_layer is not None:
        if __package__:
            from . import gemma_stock_open_parent_ops as ops
        else:
            import gemma_stock_open_parent_ops as ops

    def sample(which):
        hidden = []
        canvas = tail if which == "C" else head
        origin = req.origin+256*canvas.ordinal
        rows = [p-origin for p in pos if origin <= p < origin+256]
        saved = canvas.sampler.ids[:,rows].clone()
        try:
            req.bank = deepcopy(bank)
            if which in ("A", "C"):
                canvas.sampler.ids[:,rows] = (saved+1) % canvas.sampler.vocab
            with ExitStack() as stack:
                masks = stack.enter_context(mask_tape(req, pos))
                op = stack.enter_context(ops.operator_tape(layers[watch_layer], len(pos), grouped=grouped)
                                         if watch_layer is not None else nullcontext())
                for layer in layers:
                    def hook(_, args, output):
                        x = output[0] if isinstance(output, tuple) else output
                        hidden.append(x[0].detach().clone())
                    stack.enter_context(layer.register_forward_hook(hook))
                with projectors(req.model) as (sites, pp):
                    logits = req._project([head,tail],pos)[0]
            need(pp == [list(pos)] and len(sites)==85 and all(v==[len(pos)] for v in sites.values()),
                 "diagnostic width")
        finally:
            canvas.sampler.ids[:,rows] = saved
            req.bank = bank
        need(len(hidden)==len(layers)==30, "diagnostic layer coverage")
        return hidden, logits, all(masks.values()), op

    base, top, masks_ok, op_base = sample(None)
    diffs, final, comparisons = {}, {}, {}
    for perturb in ("repeat","C","A"):
        tape, logits, valid, op = sample(perturb)
        if op is not None:
            comparisons[perturb] = ops.compare(op_base, op, h, pos)
            del op
        masks_ok &= valid
        diffs[perturb] = {
            key:[float((x[sl].float()-y[sl].float()).abs().max()) for x,y in zip(base,tape)]
            for key,sl in (("head",slice(0,h)),("tail",slice(h,None)))}
        final[perturb] = {key:float((logits[sl].float()-top[sl].float()).abs().max())
                          for key,sl in (("head",slice(0,h)),("tail",slice(h,None)))}
        del tape, logits
    finite = all(isfinite(v) for d in diffs.values() for side in d.values() for v in side)
    finite &= all(isfinite(v) for d in final.values() for v in d.values())
    ok = (finite and masks_ok and max(diffs["repeat"]["head"]+diffs["repeat"]["tail"])==0
          and max(diffs["C"]["head"])==0 and max(diffs["C"]["tail"])>0
          and max(diffs["A"]["head"])>0 and max(diffs["A"]["tail"])>0
          and max(final["repeat"].values())==0 and final["C"]["head"]==0
          and final["C"]["tail"]>0 and min(final["A"].values())>0)
    ret = dict(mask_all_30=masks_ok, max_delta_by_layer=diffs, logits_max_delta=final, strict_equal=ok,
               diagnostic_decoder_F=4, diagnostic_decoder_Q=4*len(pos))
    if comparisons:
        ret["operators"] = dict(layer=watch_layer, comparisons=comparisons)
    return ret


def stamp(req):
    return dict(age=req.sampler.age, initialized=sorted(req.rows.initialized), accepted=sorted(req.rows.accepted),
                dirty=sorted(req.rows.dirty), cursor=req.cursor, tokens=len(req.tokens),
                head_ids_sha=sha256(req.sampler.ids.contiguous().cpu().numpy().tobytes()).hexdigest(),
                head_rng_sha=sha256(req.sampler.rng.get_state().cpu().numpy().tobytes()).hexdigest())


@torch.inference_mode()
def qualification(model, data, task, processor, *, watch_layer=None, mixed_context=None):
    with stock_prefix(model,data,task,processor) as prefix:
        while not prefix.complete:
            e = prefix.step()
            req = prefix.request
            if prefix.complete or req.ordinal != e["ordinal"]:
                continue
            masks = 256-len(req.rows.accepted)
            head = Canvas(req.ordinal,req.rows,req.sampler)
            if (e["sampled_absolute"] and 0<4*masks<=256 and req._no_accepted_eos(head)
                and req.tail is None and req.ordinal+1 < req.max_new_tokens//256):
                req, tr = prefix.handoff()
                break
        else:
            return dict(status="no_natural_signal", valid=False)
    prefix_sha = sha256(json.dumps(tr,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    signal_tick = e["tick"]
    # Keep C request-local but outside stock head planning; only a paid spare
    # row may enter the joint call. Do not attempt a promotion in this probe.
    tail = req._spawn()
    start = req.origin+256*tail.ordinal
    pos = tuple(range(start,start+32))
    before = stamp(req)
    need(not tail.rows.initialized and not tail.rows.accepted, "not cold successor")
    opened = phys(req,pos,lambda: FixedFamilyRequest._apply(req,[tail],pos,set(pos),(),pos,32,"sparse"))
    need(opened["tick"]==signal_tick+1 and stamp(req)==before and len(tail.rows.initialized)==32
         and opened["parts"][0]["sampled"]==list(range(32)), "independent OPEN32")
    ordinary = []
    mixed = {}
    stock_apply = req._apply

    def allocate(states, pos, sample, prefix, cold, offer, route):
        head, = states
        room = offer-len(pos)
        if not room or route not in ("sparse","drain") or not req._no_accepted_eos(head):
            return stock_apply(states,pos,sample,prefix,cold,offer,route)
        debt = {start+i for i in tail.rows.dirty}
        masks = set(range(256))-tail.rows.accepted
        plan = choose(room,256,debt,{start+i for i in masks},req._clean_prefix(tail,masks,start),
                      law=req.law,cold={start+i for i in range(256) if i not in tail.rows.initialized}-debt)
        if not plan.rows:
            return stock_apply(states,pos,sample,prefix,cold,offer,route)
        both = tuple(pos)+tuple(plan.rows)
        extra = () if plan.drain_only or not tail.can_sample else (plan.cold or plan.rows)
        need(0<len(pos)<len(both)<=32 and all(p<start for p in pos) and all(p>=start for p in plan.rows),
             "head reservation")
        mixed["geometry"] = dict(head=list(pos),tail=list(plan.rows),tick=req.tick,route=route)
        with (mixed_context(req, both, start) if mixed_context else nullcontext()) as repair:
            mixed["causal"] = replay(req,head,tail,both,watch_layer=watch_layer,grouped=mixed_context is None)
            with mask_tape(req, both) as masks:
                event = phys(req,both,lambda: FixedFamilyRequest._apply(req,[head,tail],both,set(sample)|set(extra),
                             tuple(prefix)+tuple(plan.prefix),tuple(cold)+tuple(plan.cold),offer,route))
        if repair is not None:
            mixed["repair"] = repair
        mixed["policy_mask_all_30"] = all(masks.values())
        return event

    with patch.object(req,"_apply",allocate):
        while req.status=="ready" and req.ordinal==head.ordinal and not mixed:
            event=req.step()
            ordinary.append(event)
    # The prefix is from the live stock route, never read from a golden on the worker.
    return dict(status="mixed_witness" if mixed else "no_mixed_call",
                valid=bool(mixed and mixed["causal"]["strict_equal"] and mixed["policy_mask_all_30"]),
                prefix_trace_sha256=prefix_sha, prefix_ticks=len(tr["steps"]), signal_tick=signal_tick,
                unresolved=256-len(before["accepted"]), no_accepted_eos=True, open_event=opened,
                policy_post_open=ordinary, mixed=mixed, qualification_only=True)
