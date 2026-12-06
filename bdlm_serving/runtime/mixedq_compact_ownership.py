"""Validate current KV ownership with compact metadata from a private layout."""

from os import environ

from .mixedq_private_layout import SplitPrefixRead


def pack_ownership(groups, checked_groups, owners, table_width):
    headers, sparse, slots, offsets = [], [], [], {}
    for group in groups:
        offsets[id(group)] = len(slots)
        slots.extend(group.read.slots)
    largest = checked = 0
    for group in checked_groups:
        read = group.read
        length, dense = read.kv_len, read.dense_prefix
        if isinstance(read, SplitPrefixRead):
            suffix, last = read.active_positions, read.last_position
        else:
            suffix, last = read.positions[dense:], read.positions[-1]
        if not 0 <= dense <= length or len(suffix) != length-dense or last >= table_width:
            raise ValueError("absolute position outside request-to-token table")
        headers.extend((owners[group.request_index], offsets[id(group)], length, dense, len(sparse)))
        sparse.extend(suffix)
        largest = max(largest, length)
        checked += length
    return headers + sparse, slots, largest, checked


class CompactReadOwnership:
    """Use one shared slot array but retain an independent live table comparison."""

    representation = "compact"

    def __init__(self, plan, owners, table, checked_groups):
        import torch

        fields, slots, largest, self.checked_rows = pack_ownership(
            plan.groups, checked_groups, owners, table.shape[1])
        self.shape = table.shape
        self.packed_upload = environ.get("SCHEDULER_PACK_COMPACT_OWNERSHIP") == "1"
        if self.packed_upload:
            if table.dtype != torch.int32:
                raise ValueError("packed compact ownership requires an int32 request table")
            n_fields = len(fields)
            fields.extend(slots)
            operands = torch.tensor(fields, dtype=torch.int32, device="cpu").to(
                table.device, non_blocking=True)
            self.fields, self.slots = operands.split((n_fields, len(slots)))
        else:
            self.slots = table.new_tensor(slots)
            self.fields = torch.tensor(fields, dtype=torch.int32, device=table.device)
        self.groups = len(checked_groups)
        self.largest = largest

    def matches(self, table):
        return (table.shape == self.shape and table.device == self.slots.device
                and table.dtype == self.slots.dtype and bool(self.live_matches(table).item()))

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
