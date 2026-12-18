"""Append free KV pages in place until an allocator queue needs a new buffer."""

from contextlib import contextmanager


class FreePageAppender:
    """Keep issued page views valid by writing only to never-used storage."""

    def __init__(self, allocator):
        self.allocator = allocator
        self.queue = "release_pages" if allocator.need_sort else "free_pages"
        self.buffer = None
        self.tail = 0
        self.free_calls = 0
        self.buffer_rebuilds = 0
        self.prior_rows_copied = 0
        self.returned_rows = 0

    def free(self, indices):
        rows = indices.numel()
        if rows == 0:
            return
        if not self.allocator.is_not_in_free_group:
            self.allocator.free_group.append(indices)
            return
        current = getattr(self.allocator, self.queue)
        reusable = (
            self.buffer is not None
            and current.untyped_storage().data_ptr() == self.buffer.untyped_storage().data_ptr()
            and current.storage_offset() + current.numel() == self.tail
            and self.tail + rows <= self.buffer.numel()
        )
        if reusable:
            head = current.storage_offset()
            tail = self.tail
            buffer = self.buffer
        else:
            # A consumed slice keeps its allocation live, so do not wrap around.
            # A new buffer also handles an allocator clear, sort, or state restore.
            head = 0
            tail = current.numel()
            buffer = current.new_empty(max(2 * self.allocator.size, tail + rows))
            if tail:
                buffer[:tail].copy_(current)
            self.buffer_rebuilds += 1
            self.prior_rows_copied += tail
        buffer[tail:tail + rows].copy_(indices)
        self.tail = tail + rows
        self.buffer = buffer
        setattr(self.allocator, self.queue, buffer[head:self.tail])
        self.free_calls += 1
        self.returned_rows += rows

    def counters(self):
        return {
            "need_sort": self.allocator.need_sort,
            "free_calls": self.free_calls,
            "buffer_rebuilds": self.buffer_rebuilds,
            "prior_rows_copied": self.prior_rows_copied,
            "returned_rows": self.returned_rows,
        }


@contextmanager
def append_free_pages(allocator):
    from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator

    if type(allocator) is not TokenToKVPoolAllocator or "free" in vars(allocator):
        raise ValueError("buffered KV reclamation requires the unmodified page-size-one allocator")
    if not allocator.is_not_in_free_group:
        raise ValueError("cannot change KV reclamation inside an open free group")
    appender = FreePageAppender(allocator)
    allocator.free = appender.free
    try:
        yield appender
    finally:
        del allocator.free
