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
    # ResidentSlot is immutable and its epoch is always 0 here, so the only
    # things that can change per wave are the physical slot and the dirty bit.
    # Reuse the object when both match: a full batch otherwise rebuilds up to
    # 64 of them per request per wave.
    cache = live.__dict__.setdefault("_resident_slot_cache", {})
    dirty_set = state.dirty

    def resident(p):
        slot = live.slots[p]
        dirty = p in dirty_set
        hit = cache.get(p)
        if hit is not None and hit[0] == slot and hit[1] == dirty:
            return hit[2]
        value = ResidentSlot(p, slot, 0, dirty=dirty)
        cache[p] = (slot, dirty, value)
        return value

    active = tuple(resident(p)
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
