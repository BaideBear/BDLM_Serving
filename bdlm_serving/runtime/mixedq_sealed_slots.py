"""Slot metadata for append-only private request leases; no KV tensor copies."""

def sealed_residents(live, block_size):
    from .mixedq_plan import CommittedPrefix, ResidentSlot

    state = live.state
    prefix = live.committed_prefix
    start = len(prefix.slots) if prefix is not None else 0
    head = state.head
    if live.released or not start <= head <= len(live.slots) or any(p < head for p in state.dirty):
        raise RuntimeError("invalid sealed boundary for private lease")
    initialized = state.ctrl.initialized
    if head > start:
        if any(p not in initialized for p in range(start, head)):
            raise RuntimeError("cannot seal uninitialized KV")
        added = tuple(ResidentSlot(p, live.slots[p], 0, read_only=True) for p in range(start, head))
        prefix = CommittedPrefix((prefix.residents if prefix is not None else ()) + added, epoch=0)
        live.committed_prefix = prefix
    active = tuple(ResidentSlot(p, live.slots[p], 0, dirty=p in state.dirty)
                   for p in range(head, min(head + 2 * block_size, len(live.slots))) if p in initialized)
    if head + len(active) != len(initialized):
        raise RuntimeError("initialized KV outside the sealed prefix and two active blocks")
    return prefix, (prefix.residents if prefix is not None else ()) + active


def sealed_slot_prefix(live):
    from .mixedq_private_layout import SlotPrefix

    cached = live.slot_prefix
    start = len(cached.slots) if cached is not None else 0
    state = live.state
    head = state.head
    if live.released or not start <= head <= len(live.slots):
        raise RuntimeError("invalid sealed boundary for private lease")
    if any(p < head for p in state.dirty):
        raise RuntimeError("cannot seal dirty KV")
    if head == start:
        return cached
    if any(p not in state.ctrl.initialized for p in range(start, head)):
        raise RuntimeError("cannot seal uninitialized KV")
    added = tuple(live.slots[start:head])
    if any(type(slot) is not int or slot <= 0 for slot in added):
        raise RuntimeError("invalid private KV slot")
    slots = cached.slots + added if cached is not None else added
    live.slot_prefix = SlotPrefix(slots, frozenset(range(head)))
    return live.slot_prefix
