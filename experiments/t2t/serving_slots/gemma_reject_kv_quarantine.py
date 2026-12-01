"""Opt-in noise-only KV quarantine for the head-only shared Gemma request."""
from contextlib import ExitStack
from hashlib import sha256
from unittest.mock import patch

import torch


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def eligible(draw):
    return {row for row, before, after, old, new in draw
            if not before and not after and old != new}


def visible_columns(live, written, hidden, prefix):
    require(hidden <= set(live), "Quarantine is outside the resident bank")
    drop = hidden - set(written)
    generated = tuple(p for p in live if p not in drop)
    return generated, tuple(range(prefix)) + tuple(prefix+i for i,p in enumerate(live) if p not in drop)


def compact(k, v, mask, *, live, written, hidden, prefix):
    require(mask.dtype == torch.bool and k.shape == v.shape and
            k.shape[-2] == mask.shape[-1] == prefix+len(live), "Invalid KV column map")
    visible, take = visible_columns(live, written, hidden, prefix)
    if len(take) != k.shape[-2]:
        ix = torch.tensor(take, device=k.device, dtype=torch.long)
        k, v, mask = k.index_select(-2, ix), v.index_select(-2, ix), mask.index_select(-1, ix)
    require(k.shape[-2] == v.shape[-2] == mask.shape[-1] == prefix+len(visible), "Stale column reached attention")
    return k, v, mask, visible


def classify(sampled, before, after, old_ids, new_ids):
    return [[p, a, b, u, v] for p,a,b,u,v in zip(sampled, before, after, old_ids, new_ids, strict=True)]


def close_refresh(hidden, hard, q):
    require(not set(hidden).intersection(hard) and len(hard) <= q, "Hard debt cannot fit or was reclassified")
    return set(sorted(hidden)[:q-len(hard)])


def _digest(t):
    return sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def install(req, apply):
    """Attach only to this request; the shared planner and native sampler are not replaced."""
    require(req.fixed_q in (32,64) and req.params.prefix_share == req.params.open_at == 0
            and req.keep_rejected_noise is None and req.stop_observer is None, "Wrong quarantine parent")
    hidden = {}  # absolute row -> latest native input ID with no current visible KV
    advance, execute = req._advance, req._execute
    forced = set()
    req.quarantine_pending = hidden

    def advance_with_close(q):
        nonlocal forced
        head = req._head_canvas()
        base = req.origin + 256*head.ordinal
        require(req.tail is None and not req.rebuild, "Unexpected successor or cache rebuild")
        require(not any(not base <= x < base+256 for x in hidden), "Old epoch was not settled")
        hard = {base+i for i in head.rows.dirty}
        forced = close_refresh(hidden, hard, q) if not head.can_sample else set()
        if forced:
            require(not req.cursor, "Quarantine reached the ordered sweep")
            head.rows.dirty |= {p-base for p in forced}
        return advance(q)

    def execute_with_quarantine(states, q, route, pos, *, decision=None, opened):
        head, = states
        base = req.origin + 256*head.ordinal
        bank, s, tick = req.bank, head.sampler, req.tick
        pending = dict(hidden)
        selected = set(pos)
        hard = {base+i for i in head.rows.dirty}
        require(not opened and 0 < len(pos) <= q == req.fixed_q and
                hard <= selected and
                (route == "ordinary" or route == "verify" and not hard and not pending),
                "Missed hard debt, over-Q, or unrefreshed terminal input")
        removed = set(pending)-selected
        refreshed = set(pending)&selected
        layers, draw, projected = [], [], []
        fingerprint = {}
        measured = None
        extend0, consume0 = bank.extend, s.consume

        def extend(layer, query, key, value, mask=None):
            k, v, allowed = extend0(layer, query, key, value, mask)
            prefix = key.shape[-2]-query.shape[-2]
            require(tuple(bank.positions) == pos and not bank.bypass and
                    refreshed <= bank._written[layer] and selected <= bank._written[layer], "Missing real writes")
            k, v, allowed, visible = compact(k, v, allowed, live=bank.live, written=pos,
                                             hidden=set(pending), prefix=prefix)
            require(not removed.intersection(visible) and refreshed <= set(visible), "Wrong KV visibility")
            layers.append([layer, prefix, k.shape[-2], list(visible) if layer == 0 else None])
            return k, v, allowed

        def capture_ids(module, args, kwargs):
            ids = kwargs["decoder_input_ids"][0].tolist()
            physical = kwargs["decoder_position_ids"][0].tolist()
            require(physical == list(pos) and len(ids) == len(pos), "Wrong decoder input capture")
            projected.extend(ids)
            require(all(ids[physical.index(p)] == pending[p] for p in refreshed), "Repaid a stale input ID")

        def consume(rows, logits, *, on_scores=None, after_renoise=None):
            require(after_renoise is None and not draw, "Expected exactly one unmodified native draw")

            def observe(scope, seen, old_ids, before, after, native_ids):
                require(tuple(scope) == tuple(rows), "Sampler changed selected rows")
                draw.extend(classify([base+i for i in scope], before[0].tolist(), after[0].tolist(),
                                     old_ids[0].tolist(), native_ids[0].tolist()))
                return native_ids

            changes = consume0(rows, logits, on_scores=on_scores, after_renoise=observe)
            require(s.ids[0,rows].tolist() == [x[4] for x in draw] and
                    s.accepted[0,rows].tolist() == [x[2] for x in draw], "Native state was altered")
            if tick == 0:
                fingerprint.update(rng=_digest(s.rng.get_state()), sc=_digest(torch.stack([s.sc[i] for i in rows])))
            return changes

        with ExitStack() as stack:
            stack.enter_context(patch.object(s, "consume", consume))
            stack.enter_context(patch.object(bank, "extend", extend))
            stack.callback(req.model.model.decoder.register_forward_pre_hook(capture_ids, with_kwargs=True).remove)
            measured = execute(states, q, route, pos, decision=decision, opened=opened)
        require([layer[0] for layer in layers] == list(range(30)) and len(projected) == len(pos),
                "Incomplete physical decoder heads or input hook")
        new = eligible(draw) if apply else set()
        dirty = {base+i for i in head.rows.dirty}
        require(new <= dirty and set(pending)-selected == removed, "Unproven noise-only debt")
        head.rows.dirty -= {p-base for p in new}
        for p in refreshed:
            del hidden[p]
        hidden.update({p: new_id for p,_,_,_,new_id in draw if p in new})
        require(not (set(hidden)&{base+i for i in head.rows.dirty})-forced and
                (not measured["encoded"] and req.status != "done" or not hidden), "Debt left at commit")
        measured["quarantine"] = dict(before=sorted(pending.items()), after=sorted(hidden.items()),
                                      forced=sorted(forced), new=sorted(new), repaid=sorted(refreshed),
                                      removed=sorted(removed), layers=layers, draw=draw,
                                      projected_ids=projected, fingerprint=fingerprint,
                                      hard_after=sorted(base+i for i in head.rows.dirty))
        return measured

    req._advance, req._execute = advance_with_close, execute_with_quarantine
    return req
