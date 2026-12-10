"""Choose physical Q rows for one sampling opportunity on admitted blocks.

Block admission, immutable prompt rows, masks, and which real logits the model
may sample belong to the adapter. This module does not advance a sampler,
select tokens, change an attention mask, or fabricate a verification step.
"""
from dataclasses import dataclass
import os
from typing import Optional

from .budget_family import (
    Law, Plan, choose, first_right_refresh, ranked_mask_and_prefix, ranked_prefix_count,
)

_FAST_VALIDATE = os.environ.get("SDAR_FAST_VALIDATE") == "1"


def _geometry(q, blocks):
    if type(q) is not int or q < 1:
        raise ValueError("Expected a positive integer Q offer")
    blocks = tuple(tuple(rows) for rows in blocks)
    if not 1 <= len(blocks) <= 2:
        raise ValueError("Expected one or two admitted blocks")
    previous = -1
    for rows in blocks:
        if (not rows or any(type(i) is not int or i < 0 for i in rows)
                or rows[0] <= previous or any(b != a + 1 for a, b in zip(rows, rows[1:]))):
            raise ValueError("Expected ordered nonempty physical spans without overlap")
        previous = rows[-1]
    return blocks, tuple(i for rows in blocks for i in rows)


def fit_active_rows(q, blocks):
    """Ordered absolute rows if *all* admitted physical spans fit, else None."""
    _, rows = _geometry(q, blocks)
    return rows if len(rows) <= q else None


@dataclass(frozen=True)
class Selection:
    rows: tuple
    native_sample: bool
    sparse: Optional[Plan]


def select_active_rows(q, b, blocks, mandatory, unresolved, prefix, *,
                       sampling_open, cold=(), law=Law(), allow_native=True):
    """Full coverage restores native eligibility; otherwise use the common law.

    `sampling_open` describes the controller state *before* deciding whether
    mandatory rows exhaust the offer. A genuine writeback-only phase pays its
    debt and does not sample, even with spare capacity. Verification and
    encoding are separate operations and must be charged by their callers.
    """
    if (type(b) is not int or b < 1 or type(sampling_open) is not bool or not isinstance(law, Law)
            or type(allow_native) is not bool):
        raise ValueError("Invalid physical block size, sampling flag or law")
    spans, rows = _geometry(q, blocks)
    if q > 2*b or any(len(s) > b for s in spans):
        raise ValueError("Invalid offer or active span for this model")
    debt, masks, slots, cold = set(mandatory), set(unresolved), tuple(prefix), set(cold)
    pool = set(slots)
    known = debt | masks | pool | cold
    if (any(type(i) is not int for i in known) or not known.issubset(rows)
            or len(slots) != len(pool) or pool & (debt | masks | cold) or debt & cold):
        raise ValueError("Invalid row roles or row outside the admitted spans")
    if sampling_open and allow_native and len(rows) <= q:
        return Selection(rows, True, None)
    p = (choose(q, b, debt, masks, slots, cold=cold, law=law) if sampling_open
         else choose(q, b, debt, (), (), law=law))
    return Selection(p.rows, False, p)


def _drain_choice(coverage, q):
    """``choose(q, b, dirty, (), (), law)`` without touching masks or prefix."""
    d = coverage.sorted_dirty[:q]
    return Plan(tuple(sorted(d)), d, (), (), (), bool(d))


@dataclass(frozen=True)
class OrdinaryCall:
    rows: tuple
    sampled: tuple
    paid_dirty: tuple
    optional_prefix: tuple
    full: bool


@dataclass(frozen=True)
class Coverage:
    """q-independent part of one ordinary decision on a fixed block set."""

    spans: tuple
    dirty: frozenset
    masks: frozenset
    missing: frozenset
    cold: tuple
    prefix: tuple
    rank: tuple
    rows: tuple = ()
    slots: tuple = ()
    cold_set: frozenset = frozenset()
    sorted_dirty: tuple = ()
    sorted_cold: tuple = ()
    mask_sorted: tuple = ()
    right_refresh: Optional[int] = None


def prepare_coverage(blocks, b, *, frontier_width, separate_first_visits, refresh_right=False):
    """Set unions and sorts that do not depend on the Q offer.

    The allocator quotes several offers against the same blocks; only
    ``select_active_rows`` depends on q, so this runs once per wave instead of
    once per offer.  ``refresh_right`` is the opt-in small-Q experiment: the
    returned coverage remembers one clean right-of-first-MASK row.
    """
    from .unified_rows import Block
    blocks = tuple(blocks)
    if (type(b) is not int or any(not isinstance(x, Block) for x in blocks)
            or type(frontier_width) is not int or not 0 <= frontier_width <= b
            or type(separate_first_visits) is not bool):
        raise ValueError("Invalid ordinary call profile or block")
    spans = [range(x.start, x.start+x.size) for x in blocks]
    dirty = set().union(*(x.dirty for x in blocks))
    masks = set().union(*(x.masks for x in blocks))
    missing = set().union(*(set(s)-x.resident for x, s in zip(blocks, spans)))
    prefix, rank = [], []
    right = None
    for x in blocks:
        anchor = min(x.masks, default=x.start)
        clean = x.resident-x.dirty
        prefix.extend(sorted((i for i in clean if i < anchor), reverse=True))
        if frontier_width:
            end = anchor+frontier_width
            rank.extend(sorted(x.masks-dirty, key=lambda i: (i >= end, i >= end and i in x.resident, i)))
        else:
            rank.extend(sorted(x.masks-dirty))
        if refresh_right and len(blocks) == 1 and len(rank) > 1:
            right = first_right_refresh(anchor, x.start+x.size, clean, x.masks)
    rows = tuple(i for span in spans for i in span)
    slots = tuple(prefix)
    cold_set = frozenset(missing-dirty if separate_first_visits else ())
    if not _FAST_VALIDATE:
        known = frozenset(dirty | masks | set(slots) | cold_set)
        if (any(type(i) is not int for i in known) or not known.issubset(rows)
                or len(slots) != len(set(slots)) or set(slots) & (dirty | masks | cold_set)
                or dirty & cold_set):
            raise ValueError("Invalid row roles or row outside the admitted spans")
    return Coverage(tuple(spans), frozenset(dirty), frozenset(masks), frozenset(missing),
                    tuple(cold_set), slots, tuple(rank), rows, slots, cold_set,
                    tuple(sorted(dirty)), tuple(sorted(cold_set)), tuple(sorted(masks-dirty)), right)


def choose_from_coverage(coverage, q, b, *, law=Law()):
    """``choose`` with the q-independent sorts already done."""
    if not _FAST_VALIDATE and (type(q) is not int or type(b) is not int
                               or not 0 < q <= 2*b or not isinstance(law, Law)):
        raise ValueError("Invalid budget, block width or allocation law")
    d = coverage.sorted_dirty[:q]
    room = q - len(d)
    c = m = p = ()
    if room and coverage.sorted_cold:
        c = coverage.sorted_cold[:room]
    elif room and (coverage.masks or coverage.dirty) and not coverage.sorted_cold:
        if coverage.masks and _FAST_VALIDATE:
            # coverage.prefix is strictly descending and duplicate-free, so the
            # ascending sort in ranked_mask_and_prefix is exactly a reversal.
            n = ranked_prefix_count(room, b, len(coverage.mask_sorted), len(coverage.prefix), law)
            p = tuple(reversed(coverage.prefix[:n]))
            m = coverage.mask_sorted[:room-len(p)]
        else:
            m, p = ranked_mask_and_prefix(room, b, coverage.mask_sorted, coverage.prefix,
                                          bool(coverage.masks), law)
    return Plan(tuple(sorted((*d, *c, *m, *p))), d, c, m, p,
                bool(d) and not (c or m or p))


def select_from_coverage(coverage, q, b, *, sampling_open, law, allow_native=True):
    """The q-dependent half of ``select_active_rows`` on prepared coverage."""
    if (type(q) is not int or type(b) is not int or type(sampling_open) is not bool
            or not isinstance(law, Law) or type(allow_native) is not bool):
        raise ValueError("Invalid physical block size, sampling flag or law")
    if q > 2*b or any(len(s) > b for s in coverage.spans):
        raise ValueError("Invalid offer or active span for this model")
    if sampling_open and allow_native and len(coverage.rows) <= q:
        return Selection(coverage.rows, True, None)
    p = (choose_from_coverage(coverage, q, b, law=law) if sampling_open
         else _drain_choice(coverage, q))
    return Selection(p.rows, False, p)


def ordinary_from_coverage(coverage, q, b, *, sampling_open, law, separate_first_visits,
                           resample_paid, allow_subblock_full=False):
    if (type(q) is not int or type(b) is not int or type(allow_subblock_full) is not bool
            or not isinstance(coverage, Coverage) or type(sampling_open) is not bool
            or not isinstance(law, Law) or type(separate_first_visits) is not bool
            or type(resample_paid) is not bool):
        raise ValueError("Invalid ordinary call profile or coverage")
    spans, dirty, masks, missing = coverage.spans, coverage.dirty, coverage.masks, coverage.missing
    prefix, rank = coverage.prefix, coverage.rank
    decision = select_from_coverage(coverage, q, b, sampling_open=sampling_open, law=law,
                                    allow_native=allow_subblock_full or q >= b)
    if decision.native_sample:
        cold = tuple(i for i in decision.rows if i in missing and i not in dirty)
        sampled = cold if cold and separate_first_visits else decision.rows
        return OrdinaryCall(decision.rows, sampled, tuple(sorted(dirty)), (), True)
    p = decision.sparse
    # A right refresh replaces one already-selected MASK.  Cold debt is a
    # separate role; do not silently drop it when an adapter enables this path.
    right = (coverage.right_refresh
             if q < b and len(p.mask) > 1 and not p.cold else None)
    if right is not None:
        selected = coverage.rank[:len(p.mask)-1]
        rows = tuple(sorted((*p.dirty, *p.prefix, *selected, right)))
        sampled = (*p.dirty, *p.prefix, *selected) if resample_paid else (*selected, *p.prefix)
        return OrdinaryCall(rows, tuple(sorted(sampled)), p.dirty, p.prefix, False)
    selected = tuple(sorted(rank[:len(p.mask)]))
    rows = tuple(sorted((*p.dirty, *p.cold, *p.prefix, *selected)))
    if not sampling_open or p.drain_only:
        sampled = ()
    elif p.cold:
        sampled = p.cold
    elif resample_paid:
        sampled = rows
    else:
        sampled = tuple(sorted((*selected, *p.prefix)))
    return OrdinaryCall(rows, sampled, p.dirty, p.prefix, False)


def ordinary_call(q, b, blocks, *, sampling_open, law, frontier_width,
                  separate_first_visits, resample_paid, allow_subblock_full=False):
    """Select one real projection on already admitted, sampler-eligible blocks."""
    coverage = prepare_coverage(blocks, b, frontier_width=frontier_width,
                                separate_first_visits=separate_first_visits)
    return ordinary_from_coverage(coverage, q, b, sampling_open=sampling_open, law=law,
                                  separate_first_visits=separate_first_visits,
                                  resample_paid=resample_paid,
                                  allow_subblock_full=allow_subblock_full)
