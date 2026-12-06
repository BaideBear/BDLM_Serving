"""Read-only Gemma serving quotes. Quoting must not create a sampler or run CUDA projection."""
from dataclasses import dataclass
from types import SimpleNamespace

from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.unified_rows import Block
from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector
from tools.mixedq_timedb_spread import DRAIN, TAIL

B = 256
FULL = frozenset(range(B))


def opening_signal(before, after):
    """Return the archive's >=80% new-accepts gate, cleared on head promotion."""
    ordinal, old = before
    if after.status != "ready" or ordinal != after.ordinal:
        return False
    return 5 * len(after.rows.accepted - old) >= 4 * max(B - len(old), 1)


def head_snapshot(req):
    return req.ordinal, frozenset(req.rows.accepted)


def mud(req):
    start = req.origin + B * req.ordinal
    paid = req.rows.initialized.intersection(p - start for p in req.bank.live)
    return B - len(req.rows.accepted), B - len(paid), len(req.rows.dirty & paid)


def block(start, rows):
    def absolute(indices):
        return frozenset(start + i for i in indices)
    if rows is None:
        return Block(start, B, absolute(FULL), frozenset(), frozenset())
    return Block(start, B, absolute(FULL - rows.accepted),
                 absolute(rows.dirty), absolute(rows.initialized))


@dataclass(frozen=True)
class Projection:
    offer: int
    positions: tuple
    sample: bool
    flags: int


def quote_menu(req, signal):
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import Canvas, close_call

    if req.status != "ready":
        raise ValueError("cannot quote a retired Gemma request")
    start = req.origin + B * req.ordinal
    head = Canvas(req.ordinal, req.rows, req.sampler)
    allow_joint = ((signal or req.tail is not None) and not req.cursor
                   and req.ordinal + 1 < req.max_new_tokens // B
                   and req._no_accepted_eos(head))
    h = block(start, req.rows)
    menus = []
    for q in (32, 64, 128, B, 2 * B):
        if q == 2 * B and not allow_joint:
            continue
        try:
            req.validate_offer(q)
        except InvalidBudgetVector:
            continue
        if q == 2 * B:
            tail = req.tail or SimpleNamespace(rows=None, can_sample=True)
            blocks = (h, block(start + B, tail.rows))
            eligible = (head.can_sample, tail.can_sample)
        else:
            blocks, eligible = (h,), (head.can_sample,)
        if head.can_sample and req.sampler.phase == "sample":
            call = ordinary_call(q, B, blocks, sampling_open=True, law=req.law,
                                 frontier_width=0, separate_first_visits=True, resample_paid=True)
            positions = call.rows
            sampled = {p for p in call.sampled if eligible[(p - start) // B]}
        else:
            debt = set.union(set(), *(b.dirty for b in blocks))
            positions = close_call(q, start, len(blocks), req.cursor, debt).rows
            sampled = set()
        touched = {(p - start) // B for p in positions}
        active = {(p - start) // B for p in sampled}
        flags = (TAIL if 1 in touched else 0) | (DRAIN if touched - active else 0)
        menus.append(Projection(q, positions, bool(sampled), flags))
    if not menus:
        raise ValueError("no legal Gemma projection for current state")
    return tuple(menus)
