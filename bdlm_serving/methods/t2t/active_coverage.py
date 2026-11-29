"""Choose physical Q rows for one sampling opportunity on admitted blocks.

Block admission, immutable prompt rows, masks, and which real logits the model
may sample belong to the adapter. This module does not advance a sampler,
select tokens, change an attention mask, or fabricate a verification step.
"""
from dataclasses import dataclass
from typing import Optional

from .budget_family import Law, Plan, choose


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
                       sampling_open, cold=(), law=Law()):
    """Full coverage restores native eligibility; otherwise use the common law.

    `sampling_open` describes the controller state *before* deciding whether
    mandatory rows exhaust the offer. A genuine writeback-only phase pays its
    debt and does not sample, even with spare capacity. Verification and
    encoding are separate operations and must be charged by their callers.
    """
    if type(b) is not int or b < 1 or type(sampling_open) is not bool or not isinstance(law, Law):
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
    if sampling_open and len(rows) <= q:
        return Selection(rows, True, None)
    p = (choose(q, b, debt, masks, slots, cold=cold, law=law) if sampling_open
         else choose(q, b, debt, (), (), law=law))
    return Selection(p.rows, False, p)
