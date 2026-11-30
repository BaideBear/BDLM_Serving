"""Read-only payment observations on the ordered, fused Q64 request."""
from collections import Counter

B, Q = 256, 64


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def install(req, frames, rng_state, rng_tape=None):
    parent = req._apply

    def apply(states, positions, sample, prefix, cold, offer, route):
        head, = states
        require(offer == Q and req.tail is None and not req.rebuild, "not solo fixed Q64")
        tick, sampler = req.tick, head.sampler
        before = rng_state(sampler)
        if frames is not None:
            require(tick == len(frames), "missing snapshot tick")
            frames.append((sampler.ids[0].tolist(), len(head.rows.initialized), bool(head.can_sample)))
        event = parent(states, positions, sample, prefix, cold, offer, route)
        after = rng_state(sampler)
        if not sample:
            require(after == before, "RNG advanced on a non-sampling call")
        if rng_tape is not None:
            rng_tape.append((tick, before, after))
        return event

    req._apply = apply


def summarize(trace, frames):
    """Join actual paid outputs to debt cause and one next same-head observation."""
    counts = Counter()
    due, waiting, seen = {}, {}, set()
    ordinal = None
    require(len(frames) == len(trace["steps"]) == len(trace["physical_argmax"]), "incomplete tape")
    for (ids, resident, can_sample), event, tops in zip(
            frames, trace["steps"], trace["physical_argmax"]):
        part, = event["parts"]
        o = part["ordinal"]
        if o != ordinal:
            require(not due and (ordinal is None or o == ordinal + 1), "debt across encoder boundary")
            for _, label, _, _ in waiting.values():
                counts[f"{label}/no_later_projection"] += 1
            waiting, seen, ordinal = {}, set(), o
        route = event["route"]
        phase = ("verify" if route == "verify" else
                 "fused_close" if route in ("verify_paid", "verify_paid_prefix") else
                 "closing_drain" if not can_sample else "cold" if resident < B else "warm")
        subphase = f"{phase}/{route}"
        rows, sampled = tuple(part["rows"]), set(part["sampled"])
        require(len(ids) == B and len(tops) == len(rows) == event["decoder_Q"]
                and rows == tuple(sorted(set(rows))) and all(0 <= i < B for i in rows)
                and sampled <= set(rows) and set(due) == set(part["dirty_before"]),
                "wrong projection or prior debt")
        age_step = part["age_after"] - part["age_before"]
        require(age_step == int(bool(sampled)), "sampler clock and physical sample differ")
        counts[f"{subphase}/F"] += 1
        counts[f"{subphase}/Q"] += len(rows)
        counts[f"{subphase}/sampled_Q"] += len(sampled)
        counts[f"{subphase}/clock"] += age_step
        for i, top in zip(rows, tops):
            if i in waiting:
                paid_tick, label, first_top, paid_id = waiting.pop(i)
                counts[f"{label}/next/{subphase}/Q"] += 1
                counts[f"{label}/next/{subphase}/tick_sum"] += event["tick"] - paid_tick
                counts[f"{label}/next/{subphase}/top_equal"] += int(top == first_top)
                counts[f"{label}/next/{subphase}/same_input_Q"] += int(ids[i] == paid_id)
                counts[f"{label}/next/{subphase}/same_input_top_equal"] += int(
                    ids[i] == paid_id and top == first_top)
            if i in due:
                cause = due.pop(i)
                label = f"{subphase}/paid/{cause}"
                counts[f"{label}/Q"] += 1
                counts[f"{label}/sampled_Q"] += int(i in sampled)
                counts[f"{label}/top_differs_from_paid_input"] += int(top != ids[i])
                waiting[i] = (event["tick"], label, top, ids[i])
        admit, edit, revoke, changed = (set(part[k]) for k in ("admitted", "edited", "revoked", "input_changed"))
        require((admit | edit | revoke | changed) <= sampled and edit <= changed
                and not (admit & edit or admit & revoke or edit & revoke), "unmeasured write")
        noise = changed - admit - edit - revoke
        for cause, addresses in (
                ("admit", admit), ("edit", edit), ("revoke", revoke),
                ("cold_noise", noise - seen), ("warm_noise", noise & seen)):
            due.update(dict.fromkeys(addresses, cause))
        require(set(due) == set(part["dirty_after"]), "wrong resulting debt")
        seen |= sampled
    require(not due, "unpaid terminal debt")
    for _, label, _, _ in waiting.values():
        counts[f"{label}/no_later_projection"] += 1
    return dict(counts)
