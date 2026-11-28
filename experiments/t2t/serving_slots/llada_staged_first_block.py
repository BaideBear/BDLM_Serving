"""One fixed-Q hard-cap factor: staged coverage of the first opened block.

The registered frozen Live planner is allowed to finish first-use projection of
the next aligned block, then a later ordinary plan may redirect *existing*
optional warm seats to the earliest still-cold contiguous rows of that block.
No new forward, offer, borrowing, sampling threshold, admission or close rule
is introduced.  One already-paid native warm head MASK is retained solely as a
continuity seat; clean prefix/revisit seats are replaced first.
"""
from dataclasses import replace


def _token(req, p):
    try:
        return int(req.x[0, p])
    except (TypeError, KeyError):
        return int(req.x[0][p])


def staged_first_block(req, plan, sampled, *, q):
    """Return ``(plan,sampled,evidence|None)`` without changing physical width."""
    if plan.drain_only or q != getattr(req, "_staged_coverage_q", None):
        return plan, sampled, None
    split = req.head + req.engine.q_budget
    hi = min(split + req.engine.q_budget, req.end)
    resident_end = req.bank.last_end
    if resident_end <= split or resident_end >= hi:
        return plan, sampled, None
    debt = set(plan.dirty)
    # A hard-cap redirect must not hide mandatory debt to squeeze in coverage.
    if not debt <= set(plan.rows):
        return plan, sampled, None
    lo = max(req.head, req.origin)
    head_ids = (_token(req, p) for p in range(lo, min(split, req.end)))
    head_masks = {req.head + i for i, t in enumerate(head_ids) if t == req.mask_id}
    warm_head = (set(head_masks) & req.bank.initialized) - debt
    selected_warm = tuple(p for p in plan.mask if p in warm_head)
    if not selected_warm:
        return plan, sampled, None
    continuity = selected_warm[0]
    optional_warm = tuple(p for p in selected_warm if p != continuity)
    if not optional_warm:
        return plan, sampled, None
    candidates = tuple(p for p in range(resident_end, hi)
                       if p not in req.bank.initialized and
                       _token(req, p) == req.mask_id)
    if not candidates:
        return plan, sampled, None
    if len(candidates) < len(optional_warm):
        # Do not leave a second continuity seat or silently reduce hard-Q work.
        return plan, sampled, None
    added = tuple(candidates[:len(optional_warm)])
    removed = optional_warm
    rows = tuple(sorted(set(plan.rows) - set(removed) | set(added)))
    if len(rows) != len(plan.rows) or len(rows) > q:
        raise RuntimeError("Staged first-block redirect changed physical width")
    if not debt <= set(rows):
        raise RuntimeError("Staged first-block redirect dropped mandatory debt")
    if set(added) & set(plan.rows):
        raise RuntimeError("Staged first-block redirect replayed resident rows")
    if added != tuple(range(resident_end, resident_end + len(added))):
        raise RuntimeError("Staged first-block rows are not the earliest contiguous cold rows")
    cold = tuple(sorted((set(plan.cold) | set(added)) - debt))
    mask = tuple(sorted((set(plan.cold) | {continuity}) - debt))
    new_plan = replace(plan, rows=rows, cold=cold, mask=mask, prefix=())
    new_sampled = tuple(sorted(set(sampled) - set(removed) | set(added) | {continuity}))
    if not set(added) <= set(new_sampled) or not {continuity} <= set(new_sampled):
        raise RuntimeError("Staged first-block rows were not sampled immediately")
    if len(new_sampled) > len(rows):
        raise RuntimeError("Staged first-block sampled more than projected rows")
    evidence = dict(q=q, before_rows=tuple(plan.rows), after_rows=rows,
                    mandatory_debt=tuple(sorted(debt)), continuity_seat=continuity,
                    removed_optional_warm=removed, added_cold=added,
                    resident_end=resident_end, first_block_start=split,
                    first_block_end=hi)
    return new_plan, new_sampled, evidence


def staged_class(base):
    class StagedFirstBlock(base):
        def _switch_plan(self, q):
            plan, sampled, phase, cap = super()._switch_plan(q)
            plan, sampled, evidence = staged_first_block(self, plan, sampled, q=q)
            self._staged_first_block = evidence
            if evidence is not None:
                # Keep rows at or below the registered fixed offer.  The native
                # planner may reorder its own fields, but physical width is one.
                cap = min(cap, q)
            return plan, sampled, phase, cap

        def _step(self, q):
            event = super()._step(q)
            evidence = getattr(self, "_staged_first_block", None)
            if evidence is not None:
                event["staged_first_block"] = evidence
            return event

    return StagedFirstBlock


def open_staged_first_block(model, input_ids, *, seed, mask_id, eos_ids,
                            max_new_tokens=2048, q, profile=None):
    """Open the registered frozen Live request and bind one fixed hard Q."""
    from bdlm_serving.methods.t2t.serving_profiles import open_strict_llada
    if type(q) is not int or q not in (4, 8, 16, 32, 64):
        raise ValueError("staged first-block coverage requires a registered fixed Q")
    handle = open_strict_llada(model, input_ids, seed=seed, mask_id=mask_id,
                               eos_ids=eos_ids, max_new_tokens=max_new_tokens,
                               profile=profile)
    request = handle._request
    request.__class__ = staged_class(type(request))
    request._staged_coverage_q = q
    request._staged_first_block = None
    return handle
