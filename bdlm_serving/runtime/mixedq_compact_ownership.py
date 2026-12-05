"""Validate current KV ownership with compact metadata from a private layout."""


def pack_ownership(groups, maximal, owners, table_width):
    headers, sparse, slots, offsets = [], [], [], {}
    for group in groups:
        offsets[id(group)] = len(slots)
        slots.extend(group.read.slots)
    largest = checked = 0
    for group in maximal:
        read = group.read
        length, dense = read.kv_len, read.dense_prefix
        if not 0 <= dense <= length or read.positions[-1] >= table_width:
            raise ValueError("absolute position outside request-to-token table")
        headers.extend((owners[group.request_index], offsets[id(group)], length, dense, len(sparse)))
        sparse.extend(read.positions[dense:])
        largest = max(largest, length)
        checked += length
    return headers + sparse, slots, largest, checked


class CompactReadOwnership:
    """Use one shared slot array but retain an independent live table comparison."""

    def __init__(self, plan, owners, table, maximal):
        import torch

        fields, slots, largest, self.checked_rows = pack_ownership(plan.groups, maximal, owners, table.shape[1])
        self.slots = table.new_tensor(slots)
        self.fields = torch.tensor(fields, dtype=torch.int32, device=table.device)
        self.groups = len(maximal)
        self.largest = largest

    def live_matches(self, table):
        import torch
        import triton
        from .mixedq_ownership_kernel import check_ownership

        tile = 128
        tiles = triton.cdiv(self.largest, tile)
        flags = torch.empty((self.groups, tiles), dtype=torch.bool, device=table.device)
        check_ownership[(tiles, self.groups)](
            table, self.slots, self.fields, flags, self.groups * 5, tiles, table.stride(0), table.stride(1), tile)
        return flags.all()
