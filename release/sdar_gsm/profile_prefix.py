"""SDAR diagnostic: retain descriptors for the immutable KV prefix of a private lease."""
from functools import wraps


def install(req):
    init = req._Driver.__init__

    @wraps(init)
    def prefix_init(driver, *args, **kwargs):
        kwargs.update(use_committed_prefix=True, setwise_slot_checks=True, reuse_read_prefix=True)
        return init(driver, *args, **kwargs)

    def committed(live):
        state = live.state
        head = state.head
        cache = live.committed_prefix
        start = len(cache.slots) if cache is not None else 0
        if start > head or head > len(live.slots):
            raise RuntimeError("private prefix lease regressed")
        if head == start:
            return cache
        # Only this request owns its slots. They are append-only until release.
        if any(p not in state.ctrl.initialized or p in state.dirty for p in range(start, head)):
            raise RuntimeError("cannot seal an unpaid SDAR block")
        added = tuple(req.ResidentSlot(p, live.slots[p], 0, read_only=True) for p in range(start, head))
        cache = req.CommittedPrefix((cache.residents if cache is not None else ()) + added, epoch=0)
        live.committed_prefix = cache
        return cache

    original_slots = req._resident_slots

    def resident(live, frozen, reuse_committed, prefix=None, **kw):
        if prefix is None:
            return original_slots(live, frozen, reuse_committed, prefix, **kw)
        start = len(prefix.slots)
        state = live.state
        if start != state.head or any(p < start for p in state.dirty):
            raise RuntimeError("attempt to modify sealed SDAR history")
        # Physical SDAR only initializes the head and at most one successor;
        # include *all* initialized active rows, not only this turn's chosen Q.
        stop = min(start + 64, len(live.slots))
        active = tuple(req.ResidentSlot(p, live.slots[p], 0, dirty=p in state.dirty)
                       for p in range(start, stop) if p in state.ctrl.initialized)
        if len(prefix.residents) + len(active) != len(state.ctrl.initialized):
            raise RuntimeError("initialized KV outside the two-block SDAR window")
        return prefix.residents + active

    req._Driver.__init__ = prefix_init
    req._committed_prefix = committed
    req._resident_slots = resident
