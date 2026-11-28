"""Opt-in mask ranking ablation; the frozen planner owns all seat counts."""
from dataclasses import replace

from .unified_rows import Params, plan_rows as _stock_plan


def plan_rows(q, b, head, next_block=None, *, opened=False, params=Params()):
    """Prefer unresolved rows in the first q-wide physical interval at the frontier.

    The anchor is the first unresolved row, including one owed a writeback.
    Debt never becomes a sample. On a common state the two policies choose
    exactly the same number of MASK rows per block. Holes can be backfilled
    outside the interval; outside it the frozen cold-first order is unchanged.
    """
    stock = _stock_plan(q, b, head, next_block, opened=opened, params=params)
    if not stock.mask:
        return stock
    chosen, cold = [], []
    for block in (head, next_block):
        if block is None or not block.masks:
            continue
        count = sum(i in block.masks for i in stock.mask)
        if not count:
            continue
        stop = min(block.start + block.size, min(block.masks) + q)
        eligible = block.masks - block.dirty
        rows = sorted(eligible, key=lambda i: (i >= stop, i >= stop and i in block.resident, i))[:count]
        chosen.extend(rows)
        cold.extend(i for i in rows if i not in block.resident)
    mask = tuple(sorted(chosen))
    sample = tuple(sorted((*mask, *stock.prefix)))
    return replace(stock, mask=mask, cold=tuple(sorted(cold)), sampled=sample,
                   rows=tuple(sorted((*stock.dirty, *sample))))
