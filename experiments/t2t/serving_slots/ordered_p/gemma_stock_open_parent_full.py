"""Complete stock-derived Q32 L with an external tentative canvas until native promotion."""
from contextlib import ExitStack
from unittest.mock import patch

import torch
from bdlm_serving.evaluation import scoring
from bdlm_serving.methods.t2t.budget_family import choose
from bdlm_serving.runtime.diffusiongemma import observe
from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas, FixedFamilyRequest
from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
from experiments.t2t.serving_slots.gemma_unified_audit import projectors
from experiments.t2t.serving_slots.gemma_verified_eos import VerifiedEOSRequest
from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

if __package__:
    from .gemma_stock_open_parent import stock_prefix
    from .gemma_stock_open_parent_experts import mixed_experts
    from .gemma_stock_open_parent_lqual import mask_tape, need, stamp
else:
    from gemma_stock_open_parent import stock_prefix
    from gemma_stock_open_parent_experts import mixed_experts
    from gemma_stock_open_parent_lqual import mask_tape, need, stamp


def signal(req, event, tail):
    if (req.status != "ready" or event["ordinal"] != req.ordinal or tail is not None or req.rebuild
            or not event["parts"][0]["sampled"] or req.ordinal+1 >= req.max_new_tokens//256):
        return None
    left = 256-len(req.rows.accepted)
    h = Canvas(req.ordinal, req.rows, req.sampler)
    if 0 < left <= 64 and req._no_accepted_eos(h):
        return dict(tick=event["tick"], ordinal=req.ordinal, unresolved=left, no_accepted_eos=True)
    return None


@torch.inference_mode()
def run_l(model, data, task, proc):
    def pack(out, trace, n, exposed):
        return dict(arm="L", q=32, p=[1,4], identity={k:task[k] for k in ("index","seed","task_id","dataset")},
                    prefix_ticks=n, exposed=exposed, out=out, trace=trace)
    with stock_prefix(model, data, task, proc) as prefix:
        while not prefix.complete:
            e = prefix.step()
            req = prefix.request
            pending = signal(req, e, None)
            if pending:
                req, tr = prefix.handoff()
                break
        else:
            out, tr = prefix.result()
            return pack(out, tr, len(tr["steps"]), False)

    n = len(tr["steps"])
    tail = None
    native_start, native_project = req._start_block, req._project
    projection = {}
    def project(states, pos):
        need(not projection, "duplicate projection")
        with mask_tape(req, pos) as masks:
            y = native_project(states, pos)
        need(all(masks.values()), "incorrect physical mask")
        projection.update(mask_layers=len(masks), pos=list(pos))
        return y

    def start_block():
        nonlocal tail
        need(req.tail is None, "unexpected resident successor")
        if tail is not None:
            moved = tail
            req.tail, tail = moved, None
            native_start()
            need(req.rows is moved.rows and req.sampler is moved.sampler and req.rebuild and
                 not req.bank.live and req.cache.get_seq_length() == req.origin+256*moved.ordinal,
                 "promotion lost sampler or reused an old KV epoch")
        else:
            native_start()

    def allocate(states, pos, sample, prefix_rows, cold, offer, route):
        h, = states
        meta.update(head_plan=list(pos), head_sample_plan=sorted(sample))
        room = offer-len(pos)
        if (room and tail is not None and route in ("drain", "sparse") and req._no_accepted_eos(h)):
            start = req.origin+256*tail.ordinal
            debt = {start+i for i in tail.rows.dirty}
            unresolved = set(range(256))-tail.rows.accepted if tail.can_sample else set()
            cold_c = ({start+i for i in range(256) if i not in tail.rows.initialized} - debt
                      if tail.can_sample else set())
            plan = choose(room,256,debt,{start+i for i in unresolved},
                          req._clean_prefix(tail,unresolved,start) if tail.can_sample else (),
                          law=req.law,cold=cold_c)
            if plan.rows:
                both = tuple(pos)+plan.rows
                extra = () if plan.drain_only or not tail.can_sample else (plan.cold or plan.rows)
                with mixed_experts(req,both,start) as stats:
                    event = FixedFamilyRequest._apply(req,[h,tail],both,set(sample)|set(extra),
                              tuple(prefix_rows)+plan.prefix,tuple(cold)+plan.cold,offer,route)
                need(stats["mixed_layer_calls"] == 30, "missing physical-block expert split")
                meta["split_layers"] = 30
                return event
        return VerifiedEOSRequest._apply(req,states,pos,sample,prefix_rows,cold,offer,route)

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(req,"_project",project))
        hooks.enter_context(patch.object(req,"_start_block",start_block))
        hooks.enter_context(patch.object(req,"_apply",allocate))
        physical = hooks.enter_context(observe(model))
        widths, positions = hooks.enter_context(projectors(model))
        encoder = hooks.enter_context(encoder_tape(model))
        tops = []
        hooks.enter_context(model.register_forward_hook(lambda m,a,o: tops.append(o.logits[0].argmax(-1).tolist())))
        while req.status == "ready":
            need(req.tick < 4096, "tick cap")
            projection.clear()
            meta = {}
            kept, published = tail, len(req.tokens)
            if pending:
                need(tail is None and req.ordinal == pending["ordinal"] and req.tick == pending["tick"]+1,
                     "stale OPEN")
                before = stamp(req)
                tail = req._spawn()
                start = req.origin+256*tail.ordinal
                pos = tuple(range(start,start+32))
                need(not tail.rows.initialized and not tail.rows.dirty, "target not cold")
                e = FixedFamilyRequest._apply(req,[tail],pos,set(pos),(),pos,32,"sparse")
                need(stamp(req) == before and e["parts"][0]["sampled"] == list(range(32)), "OPEN advanced head")
                e.update(route="open32",signal=pending,opened=tail.ordinal,head_unchanged=True)
                pending = None
            elif req.rebuild:
                need(tail is None and req.tail is None, "unexpected tail during promotion rebuild")
                base = req.origin + 256*req.ordinal
                dirty = sorted(req.rows.dirty)
                missing = {i for i in req.rows.initialized if base+i not in req.bank.live}
                need(set(dirty) <= missing and missing, "invalid promotion rebuild debt")
                chosen = sorted((dirty + sorted(missing-set(dirty)))[:32])
                pos = tuple(base+i for i in chosen)
                age = req.sampler.age
                e = FixedFamilyRequest._apply(req,[Canvas(req.ordinal,req.rows,req.sampler)],
                                              pos,set(),(),(),32,"rebuild")
                meta["head_plan"] = list(pos)
                meta["head_sample_plan"] = []
                need(req.sampler.age == age and req.rebuild == bool(missing-set(chosen)), "rebuild state")
            else:
                e = req.step()
                if kept is not None and e["encoded"]:
                    need(tail is None and req.ordinal == kept.ordinal and req.rebuild, "promotion did not occur")
                    e["promoted"] = kept.ordinal
                if req.status == "done" and tail is not None:
                    e["discarded"] = [tail.ordinal]
                    tail = None
                pending = signal(req,e,tail)
            k = len(tr["steps"])-n
            need(len(tops) == len(positions) == k+1 and positions[-1] == projection["pos"] == e["positions"]
                 and e["q"] == e["decoder_Q"] == len(tops[-1]) <= 32 and e["decoder_F"] == 1
                 and len(widths) == 85 and all(w[-1] == e["q"] for w in widths.values()), "physical bill")
            e.update(meta, mask_layers=projection["mask_layers"], published=len(req.tokens)-published)
            # Stock _advance only sees the head's debt. Record actual per-canvas
            # debt separately (including parked C, even when no C row ran).
            e["resident_dirty_after"] = {str(c.ordinal):sorted(c.rows.dirty) for c in
                ([Canvas(req.ordinal,req.rows,req.sampler)] if req.status=="ready" else [])+
                ([tail] if tail is not None else [])}
            tr["steps"].append(e)
        tr["physical_argmax"].extend(tops)
        tr["positions"].extend(positions)
        tr["encoder"].extend(encoder)
        tr["physical"].extend(physical)
    steps = tr["steps"]
    ids = req.tokens
    decoded = proc.tokenizer.decode(ids,skip_special_tokens=True)
    specials = set(proc.tokenizer.all_special_ids)|req.eos
    enc = len(tr["encoder"])-1
    out = dict(output_ids=ids, input_sha256=input_digest(data), decoder_F=len(steps),
               decoder_Q=sum(e["q"] for e in steps), encoder_F=enc, encoder_Q=256*enc, F=len(steps)+enc,
               N=sum(x not in specials for x in ids), correct=bool(scoring.score(decoded,task)["correct"]))
    return pack(out,tr,n,True)
