"""Single-factor Gemma strict cold-write ablation, parameterized by fixed offer."""

from hashlib import sha256
from unittest.mock import patch

B = 256
OFFERS = (32, 64, 128)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def select(q, *, projected, sampled, initialized, seen, old, accepted, changed,
           debt, age, max_steps):
    """Return the lowest eligible local row, plus the actual unmodified debt."""
    require(q in OFFERS and sampled <= projected and len(projected) <= q
            and (old | accepted | changed) <= sampled, "Invalid fixed-offer sample")
    due = (debt - projected) | (old ^ accepted) | changed
    if (age + 1 >= max_steps or len(initialized | projected) == B
            or len(due) != q or not sampled or sampled & (initialized | seen)):
        return None, due
    candidates = changed - old - accepted
    return min(candidates, default=None), due


def attach(handle, q, apply, receipts):
    """Install only on this request; use the native sampler's post-draw hook."""
    import torch

    req = handle._request
    require(q in OFFERS and req.fixed_q == q and req.ablation == "00"
            and req.tail is None and req.keep_rejected_noise is None,
            "Not the fixed strict parent")
    execute = req._apply

    def transact(states, pos, sample, prefix, cold, offer, route):
        require(offer == q and len(states) == 1 and req.tail is None and not req.rebuild,
                "Unexpected multi-block or mixed-budget call")
        head, = states
        if route != "sparse" or not sample or not cold:
            return execute(states, pos, sample, prefix, cold, offer, route)
        s, r = head.sampler, head.rows
        base = req.origin + B*head.ordinal
        sampled = {p-base for p in sample}
        physical = {p-base for p in pos}
        require(sample == set(cold) and not prefix and set(r.dirty) <= physical,
                "Native cold sample or mandatory debt changed")
        consume = s.consume
        marks = []

        def on_native(rows, seen, ids, old, accepted, baseline_ids):
            def where(mask):
                return {row for row, flag in zip(rows, mask[0].tolist(), strict=True) if flag}

            prior, after, changed = where(old), where(accepted), where(ids != baseline_ids)
            require(set(rows) == sampled and prior == sampled & set(r.accepted)
                    and not sampled & (set(seen) | set(r.initialized)),
                    "Cold rows were previously sampled or initialized")
            selected, due = select(q, projected=physical, sampled=sampled,
                                   initialized=set(r.initialized), seen=set(seen),
                                   old=prior, accepted=after, changed=changed,
                                   debt=set(r.dirty), age=s.age, max_steps=r.max_steps)
            if selected is None:
                return baseline_ids
            j = rows.index(selected)
            mark = dict(tick=req.tick, head=head.ordinal, row=selected,
                        stock_debt=sorted(due), remaining_cold=min(set(range(B))-r.initialized-physical),
                        old_id=int(ids[0, j]), noise_id=int(baseline_ids[0, j]),
                        accepted=sorted(after), native_changed=sorted(changed),
                        rng_sha=sha256(s.rng.get_state().cpu().numpy().tobytes()).hexdigest())
            marks.append(mark)
            if not apply:
                return baseline_ids
            result = baseline_ids.clone()
            result[0, j] = ids[0, j]
            return result

        def sample_with_hook(rows, logits, **kwargs):
            require(not kwargs.get("after_renoise"), "Another hook changes renoise")
            return consume(tuple(rows), logits, **{**kwargs, "after_renoise": on_native})

        with patch.object(s, "consume", sample_with_hook):
            event = execute(states, pos, sample, prefix, cold, offer, route)
        if marks:
            mark, = marks
            part, = event["parts"]
            omitted = {mark["row"]} if apply else set()
            require(part["admitted"] == mark["accepted"] and not part["edited"] and not part["revoked"]
                    and set(part["input_changed"]) == set(mark["native_changed"]) - omitted
                    and set(part["dirty_after"]) == set(mark["stock_debt"]) - omitted
                    and int(s.ids[0, mark["row"]]) == mark["old_id" if apply else "noise_id"]
                    and mark["rng_sha"] == sha256(s.rng.get_state().cpu().numpy().tobytes()).hexdigest()
                    and sampled <= s.sc.keys(), "Native writes, SC membership or RNG do not reconcile")
            h = sha256()
            values = torch.stack([s.sc[row] for row in sorted(sampled)])
            h.update(values.view(torch.uint8).cpu().numpy().tobytes())
            mark["sampled_sc_sha"] = h.hexdigest()
            receipts.append(mark)
        return event

    req._apply = transact


def next_calls(raw, witnesses, q, apply):
    events = raw["events"]
    for w in witnesses:
        tick, target = w["tick"], w["row"]
        e, n = events[tick:tick+2]
        before, nxt = e["parts"][0], n["parts"][0]
        debt = set(w["stock_debt"]) - ({target} if apply else set())
        new_cold = [w["remaining_cold"]] if apply else []
        require(n["ordinal"] == e["ordinal"] == w["head"] and n["offer"] == n["q"] == q
                and set(before["dirty_after"]) == set(nxt["dirty_before"]) == debt
                and nxt["sampled"] == new_cold and set(nxt["rows"]) == debt | set(new_cold)
                and n["route"] == ("sparse" if apply else "drain")
                and n["head_initialized_before"] == e["head_initialized_before"] + len(before["sampled"])
                and not nxt["prefix"], "Next call did not exchange exactly one debt row for a real cold row")
        base = len(raw["prompt"]) + w["head"]*B
        pos, ids = raw["decoder"][tick]
        next_pos, next_ids = raw["decoder"][tick+1]
        require(pos == e["positions"] and next_pos == n["positions"]
                and ids[pos.index(base+target)] == w["old_id"]
                and (base+target not in next_pos if apply
                     else next_ids[next_pos.index(base+target)] == w["noise_id"]),
                "Retained input or real writeback does not match the physical decoder")


def stock_exposures(raw, q):
    """Independent eligibility replay on the sealed strict ledger, never scores."""
    accepted, initialized, seen, out, head = set(), set(), set(), [], None
    for e in raw["events"]:
        p, = e["parts"]
        if e["ordinal"] != head:
            head, accepted, initialized, seen = e["ordinal"], set(), set(), set()
        physical, sampled, dirty, adds, drops, changed = (set(p[k]) for k in
            ("rows", "sampled", "dirty_before", "admitted", "revoked", "input_changed"))
        require(len(initialized) == e["head_initialized_before"] and e["offer"] == q
                and q >= e["decoder_Q"] == len(physical) and sampled <= physical,
                "Not a valid stock fixed-offer tape")
        candidate, due = select(q, projected=physical, sampled=sampled,
                                initialized=initialized, seen=seen, old=sampled & accepted,
                                accepted=((sampled & accepted) | adds)-drops, changed=changed,
                                debt=dirty, age=p["age_before"], max_steps=48)
        if candidate is not None:
            require(due == set(p["dirty_after"]) and dirty <= physical, "Stock debt mismatch")
            out.append(dict(tick=e["tick"], head=head, row=candidate, stock_debt=sorted(due),
                            remaining_cold=min(set(range(B))-initialized-physical)))
        initialized |= physical
        seen |= sampled
        accepted = (accepted | adds) - drops
    return out
