"""Real packed-W1 adapter. Importing the controller does not require CUDA."""
from collections import Counter
from contextlib import ExitStack
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from .llada_bridge32 import (
    Admission, B, FLOW_SHA, Geometry, PROFILE, bridge_generate, digest, packed_visible,
    require, rows_at, sha, verified_source,
)

LAYERS = 20


def check_sources(upstream, control):
    from pathlib import Path

    require(sha(Path(control.__file__).read_bytes()) == FLOW_SHA, "Stock Flow wrapper drift")
    return verified_source(upstream)


def measure(model, ids, mask, eos, seed, cap, upstream, arm, *, grant=B,
            perturb=False, cpu_fixture=False):
    """One fresh request. `stock` executes the unmodified parent loop."""
    import os

    import torch
    import torch.nn.functional as functional

    from bdlm_serving.methods.flowblock import control
    from bdlm_serving.runtime.batch import ForwardBatcher, ModelFacade

    source = check_sources(upstream, control)
    require(os.environ.get("PACKED_FULL_CACHE", "0") != "1", "Expected stock compact cache")
    require(arm in ("stock", "S", "L", "D") and (not perturb or arm == "L"),
            "Invalid measurement arm")
    require(type(grant) is int and grant >= 0 and mask != eos and mask not in ids,
            "Invalid grant or prompt")
    require((model.device.type == "cuda" or cpu_fixture and model.device.type == "cpu")
            and not model.training and len(model.model.layers) == LAYERS,
            "Expected pinned eval model with 20 physical attention layers")
    geom = Geometry(len(ids), cap)
    admission = Admission("S" if arm == "stock" else arm, geom, mask, eos)
    batcher = ForwardBatcher(model, "llada21", 1)
    native = ModelFacade(batcher, "cover", seed)
    with patch.object(control, "control_directory", lambda _: upstream):
        engine = control.FlowBlockControl(native, 1, mask, eos, PROFILE)

    owner = engine.owner
    backend, stock_joint, stock_write = owner.model, owner._joint_decode_slot_packed, owner._packed_kv_writeback
    calls, ordinary, opens, steps, writes = [], [], [], [], []
    widths, sdpa = ([[] for _ in range(LAYERS)] for _ in range(2))
    frame, attention_frame = {}, {}
    pending_tail = None
    logical_step, boundary, report_done = 0, None, False
    perturb_count = 0

    def h_tensor(tensor):
        return sha(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())

    def project(unused, kw, *, kind, head, offer=None):
        data = kw["past_key_values"]._data
        kv = data.shape[4]
        target = offer.target if kind == "tail" else head
        pos = rows_at(target)
        visible = packed_visible(head, kv, offer.dirty if kind == "tail" else (), early=kind == "tail")
        expected = torch.zeros((1, B, kv), dtype=torch.bool, device=model.device)
        expected[..., list(visible)] = True
        require(kw["position_ids"][0].tolist() == list(pos) and
                torch.equal(kw["attention_mask"], expected), "Wrong packed rows or input mask")
        require(not frame, "Overlapping physical calls")
        frame.update(kind=kind, positions=pos, visible=visible)
        try:
            out = backend(unused, **kw)
        finally:
            frame.clear()
        require(out.logits.shape[:2] == (1, B) and len(out.past_key_values) == 2*LAYERS,
                "Incomplete decoder projection")
        calls.append(dict(kind=kind, rows=list(pos), kv=kv, visible=list(visible)))
        return out

    def physical(unused, **kw):
        nonlocal logical_step
        logical_step += 1
        head = int(kw["position_ids"][0, 0].item())
        return project(unused, kw, kind="boundary" if boundary else "ordinary", head=head)

    physical.device = model.device
    owner.model = physical

    def store(data, present, dst, tail, n):
        stock_write(data, present, dst, tail, n)
        head = int(dst[0, 0].item())
        require(n == B and dst[0].tolist() == list(rows_at(head)), "Non-stock W1 KV write")
        parts = []
        for j in range(2*LAYERS):
            value = data[j//2, j%2, ..., head:head+B, :]
            require(torch.equal(value, present[j][..., tail:tail+B, :]), "Packed KV write drift")
            parts.append(value)
        writes.append([head, tail, n, h_tensor(torch.stack(parts))])

    owner._packed_kv_writeback = store

    def joint(logits, tokens, pm, post, finished, active):
        require(len(steps)+1 == logical_step and len(writes) == logical_step and bool(active.item()),
                "Ordinary sampler did not follow its own real projection")
        head = writes[-1][0]
        prompt_mask = pm[0].tolist()
        require(prompt_mask == [p < geom.prompt for p in rows_at(head)],
                "Stock prompt-protection geometry drift")
        old = tokens[0].tolist()
        out = stock_joint(logits, tokens, pm, post, finished, active)
        new, fin, pe, frontier = out
        sample = [old, new[0].tolist(), prompt_mask, pe.item(), fin.item(), frontier.item()]
        require(all(a == b for a, b, p in zip(*sample[:3]) if p), "Immutable prompt changed")
        steps.append(sample)
        valid = list(geom.valid(head))
        receipt = dict(head=head, rows=list(rows_at(head)), valid=valid,
                       physical_padding=B-sum(prompt_mask)-len(valid),
                       sample=sample, post_before=post.item(), kv_write=writes[-1],
                       physical={k: v for k, v in calls[-1].items() if k != "kind"})
        ordinary.append(receipt)
        if boundary:
            opens.append(dict(kind="boundary", parent=boundary.parent, target=head,
                              after_step=boundary.step, physical_F=len(calls), rows=receipt["rows"],
                              sample=sample, replacement=True))
        return out

    owner._joint_decode_slot_packed = joint

    def early(offer, step, token_data, cache):
        nonlocal perturb_count
        target = offer.target
        data = cache._data
        kv = data.shape[4]
        columns = packed_visible(offer.parent, kv, offer.dirty, early=True)
        attention = torch.zeros((1, B, kv), dtype=torch.bool, device=model.device)
        attention[..., list(columns)] = True
        source_cache = cache
        if perturb and offer.dirty:
            data = data.clone()
            data[..., list(offer.dirty), :] = 17
            source_cache = SimpleNamespace(_data=data)
            perturb_count += 1
        tokens = token_data[:, target:target+B]
        positions = torch.arange(target, target+B, device=model.device)[None]
        out = project(None, dict(inputs_embeds=owner._get_embedding_layer()(tokens),
                      position_ids=positions, use_cache=True, past_key_values=source_cache,
                      attention_mask=attention, replace_position=(0, 0)),
                      kind="tail", head=offer.parent, offer=offer)
        zero = torch.zeros(1, dtype=torch.bool, device=model.device)
        new, fin, post, frontier = stock_joint(out.logits, tokens, torch.zeros_like(tokens, dtype=torch.bool),
                                               zero.long(), zero, ~zero)
        require(not fin.item() and post.item() == 0 and not torch.equal(new, tokens),
                "Invalid first cold OPEN32 sample")
        # Only sampler state is transferable. Its KV was computed under an unfinished parent.
        opens.append(dict(kind="tail", parent=offer.parent, target=target, after_step=offer.step,
                          step=step, physical_F=len(calls), rows=list(rows_at(target)),
                          dirty_excluded=list(offer.dirty), logits_sha=h_tensor(out.logits),
                          sample=[tokens[0].tolist(), new[0].tolist()], replacement=False,
                          status="parked"))
        opens[-1]["accepted_at_open"] = sum(x != mask for x in opens[-1]["sample"][1])
        return target, new, frontier, opens[-1]

    def before(step, head, token_data, cache, block, blk_steps, post, finished, frontier):
        nonlocal boundary, pending_tail
        require(step == logical_step+1 and head == geom.first + block*B, "Stock head clock drift")
        boundary = None
        if pending_tail and pending_tail[0] == head:
            target, ids_new, first_frontier, receipt = pending_tail
            require(token_data[0, target:target+B].tolist() == [mask]*B and
                    blk_steps[block, 0].item() == post[block, 0].item() == 0 and
                    not finished[block, 0].item(), "Successor already advanced before promotion")
            token_data[:, target:target+B] = ids_new
            blk_steps[block, 0] = 1
            frontier[block, 0] = first_frontier[0]
            receipt.update(status="promoted", promotion_step=step,
                           promotion_kv="stock_full_head_projection")
            pending_tail = None
        pending = admission.pending
        if pending:
            target = pending.target
            offer = admission.consume(step, head, token_data[0, target:target+B].tolist(), grant)
            if offer and offer.kind == "tail":
                require(pending_tail is None, "Second live speculative canvas")
                pending_tail = early(offer, step, token_data, cache)
            elif offer:
                boundary = offer

    def after(step, head, token_data, done, commit):
        nonlocal pending_tail, report_done
        require(step == logical_step == len(ordinary), "Stock ordinary loop clock drift")
        retired = geom.first+commit*B > head
        before_ids, after_ids, *_ = steps[-1]
        if retired:
            require(mask not in after_ids and ordinary[-1]["kv_write"][0] == head,
                    "Incomplete stock retirement")
        if done:
            report_done = True
            if pending_tail:
                pending_tail[-1]["status"] = "discarded"
                pending_tail = None
        admission.signal(step, head, before_ids, after_ids, retired=retired, done=done)

    if arm != "stock":
        engine.generate = MethodType(bridge_generate(source, engine.generate.__func__, before, after), owner)

    real_sdpa = functional.scaled_dot_product_attention

    def attention_pre(layer, _args, kw):
        job, = kw["past_key_value"].jobs
        bias = kw["attention_mask"]
        choose = job["mask"]
        require(torch.equal(kw["position_ids"], job["positions"]) and
                torch.equal(bias, torch.zeros_like(bias).masked_fill_(~choose, torch.finfo(bias.dtype).min)),
                "Layer changed physical SDPA bias or row positions")
        if frame:
            expected = torch.zeros_like(choose)
            expected[..., list(frame["visible"])] = True
            require(job["positions"][0].tolist() == list(frame["positions"])
                    and torch.equal(choose, expected), "Actual layer reads an illegal K/V column")
        else:
            require(isinstance(job["execution_cache"], control.DynamicCache)
                    and not isinstance(job["execution_cache"], control.TailCache),
                    "Unclassified decoder call")
            positions = job["positions"][0]
            expected = (positions[:, None]//B >= positions[None, :]//B)[None, None]
            require(torch.equal(choose, expected), "Stock prefill is not block causal")
        require(not attention_frame, "A layer bypassed SDPA")
        attention_frame.update(layer=layer.layer_idx, q=job["q"], kv=job["kv"], bias=bias)

    def traced_sdpa(q, k, v, *args, **kw):
        require(bool(attention_frame), "Unclassified SDPA call")
        got = attention_frame.copy()
        attention_frame.clear()
        require(q.shape[-2] == got["q"] and k.shape[-2] == v.shape[-2] == got["kv"]
                and torch.equal(kw.get("attn_mask", args[0] if args else None), got["bias"])
                and not kw.get("is_causal", False), "Actual SDPA geometry or mask drift")
        sdpa[got["layer"]].append(q.shape[-2])
        return real_sdpa(q, k, v, *args, **kw)

    def collect_qkv(i):
        def hook(_module, args):
            widths[i].append(args[0].shape[1])
        return hook

    with ExitStack() as stack:
        stack.enter_context(patch.object(functional, "scaled_dot_product_attention", traced_sdpa))
        for i, layer in enumerate(model.model.layers):
            stack.enter_context(layer.attention.register_forward_pre_hook(attention_pre, with_kwargs=True))
            stack.enter_context(layer.attention.query_key_value.register_forward_pre_hook(collect_qkv(i)))
        (raw, _events, extra), = batcher.run(
            [lambda: engine.run(torch.tensor([ids], dtype=torch.long, device=model.device), cap)])

    bill = [c["physical_rows"] for c in native.calls]
    require(not frame and not attention_frame and bill and bill[0] == max(B, geom.first) and
            bill[1:] == [len(c["rows"]) for c in calls] and all(r == bill for r in widths+sdpa) and
            all(c["batch"] == 1 and c["rows"] == c["physical_rows"] for c in native.calls),
            "Actual prefill/decoder bill does not reconcile with all 20 layers")
    require(len(calls) == len(ordinary)+sum(e["kind"] == "tail" for e in opens)
            and (arm == "stock" or report_done) and not admission.pending and pending_tail is None,
            "Unfinished transaction or unbilled projection")
    off, = extra["official_metrics"]
    require(off["steps"] == off["total_forward_calls"] == len(ordinary) == len(steps) == len(writes),
            "Stock loop counters do not reconcile")
    require(raw[0, :geom.prompt].tolist() == ids, "Prompt changed at delivery")
    output = raw[0, geom.prompt:geom.end].tolist()
    if eos in output:
        output = output[:output.index(eos)+1]
    require(output and mask not in output and (output[-1] == eos or len(output) == cap),
            "Incomplete generation; no alternate parent")
    roles = Counter(c["kind"] for c in calls)
    promoted = [e for e in opens if e.get("status") == "promoted"]
    discarded = [e for e in opens if e.get("status") == "discarded"]
    require(roles["tail"] == len(promoted)+len(discarded), "Unaccounted speculative block")
    for e in promoted:
        first = ordinary[e["promotion_step"]-1]
        require(first["head"] == e["target"] and first["sample"][0] == e["sample"][1],
                "Promoted tokens were not the first stock head inputs")
        later = [v for v in ordinary if v["head"] == e["target"]]
        final = later[-1]["sample"][1]
        e["accepted_equal_delivery"] = sum(
            x != mask and x == y and p < geom.prompt+len(output)
            for p, x, y in zip(e["rows"], e["sample"][1], final))
    return dict(ids=output, F=len(calls), Q=sum(bill[1:]), prefill_Q=bill[0],
                prefill_F=1, encoder_F=0, encoder_Q=0, decoder_F=len(calls),
                decoder_Q=sum(bill[1:]), logical=len(ordinary), writes=writes, steps=steps,
                layers=widths, sdpa_widths=sdpa, calls=native.calls, official=[off],
                ordinary=ordinary, signals=admission.events, opens=opens, physical=calls,
                perturb_count=perturb_count, promoted=len(promoted), discarded=len(discarded),
                discarded_tail_Q=B*len(discarded), post_edit_F=sum(mask not in v[0] for v in steps),
                physical_padding_Q=sum(v["physical_padding"] for v in ordinary),
                ordinary_F=roles["ordinary"], ordinary_Q=B*roles["ordinary"],
                boundary_OPEN_F=roles["boundary"], boundary_OPEN_Q=B*roles["boundary"],
                tail_OPEN_F=roles["tail"], tail_OPEN_Q=B*roles["tail"],
                residual_Q=0, rebuild_F=0, rebuild_Q=0, ids_sha=digest(output))
