"""Private variable-length slot leases; never relocate a live encoder/cache."""


class NativeSlotPool:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("invalid native slot capacity")
        self.capacity, self.highwater = capacity, 0
        self.holes, self.leases = [], {}

    def acquire(self, owner, size):
        if owner in self.leases or type(size) is not int or size < 1:
            raise ValueError("duplicate owner or invalid native slot lease")
        candidates = [(b - a, a, b, i) for i, (a, b) in enumerate(self.holes) if b - a >= size]
        if candidates:
            _, start, stop, i = min(candidates)
            del self.holes[i]
            if start + size < stop:
                self.holes.append((start + size, stop))
        else:
            start = self.highwater
            if start + size > self.capacity:
                raise RuntimeError("fragmented native private slot capacity exhausted")
            self.highwater = start + size
        lease = (start, start + size)
        self.leases[owner] = lease
        return lease

    def release(self, owner):
        if owner not in self.leases:
            raise ValueError("unknown native slot lease")
        self.holes.append(self.leases.pop(owner))
        merged = []
        for a, b in sorted(self.holes):
            if merged and merged[-1][1] == a:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        if merged and merged[-1][1] == self.highwater:
            self.highwater = merged.pop()[0]
        self.holes = merged
