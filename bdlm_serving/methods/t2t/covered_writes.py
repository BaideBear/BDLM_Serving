"""Sampling eligibility on an ordinary forward; never selects physical rows."""


def reusable_rows(decision, head, successor=None):
    """Return already-billed writes from a fully reprojected, still-active block.

    A stale upstream block may be read by a successor, not vice versa. Only
    unpaid *earlier* debt disqualifies the next block. Unvisited rows do not
    count as the previous inputs of a warm block.
    """
    paid = frozenset(decision.rows)
    written = frozenset(decision.dirty)
    ready, overdue = [], False
    for block in (head, successor if decision.open_next else None):
        if block is None:
            continue
        span = frozenset(range(block.start, block.start + block.size))
        if not overdue and block.masks and span == block.resident == block.dirty and span <= written & paid:
            ready.extend(range(block.start, block.start + block.size))
        overdue |= bool(block.dirty - paid)
    return tuple(ready)
