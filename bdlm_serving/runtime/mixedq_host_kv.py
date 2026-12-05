"""Host page accounting for a dedicated page-size-one SGLang runner."""
from collections import deque
from itertools import chain


class HostKVLeases:
    def __init__(self, free, released, *, need_sort):
        self.free = deque(free)
        self.released = deque(released)
        self.need_sort = need_sort
        self._live = {}
        if (not need_sort and self.released or
                set(chain(self.free, self.released)) != set(range(1, self.available + 1))):
            raise ValueError("host KV leases require all slots, each exclusively available")

    @property
    def available(self):
        return len(self.free) + len(self.released)

    def alloc(self, count):
        if count <= 0:
            raise ValueError("expected a nonempty KV lease")
        if self.need_sort and count > len(self.free) and self.released:
            self.free = deque(sorted(chain(self.free, self.released)))
            self.released.clear()
        if count > len(self.free):
            return None
        lease = tuple(self.free.popleft() for _ in range(count))
        self._live[id(lease)] = lease
        return lease

    def release(self, lease):
        if self._live.pop(id(lease), None) is not lease:
            raise RuntimeError("unknown or already freed host KV lease")
        (self.released if self.need_sort else self.free).extend(lease)

    def finish(self):
        if self._live:
            raise RuntimeError("cannot return the allocator with live KV leases")
        return list(self.free), list(self.released)
