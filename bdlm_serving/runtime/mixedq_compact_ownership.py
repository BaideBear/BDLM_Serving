"""Validate current KV ownership with compact metadata from a private layout."""

from os import environ

from .mixedq_private_layout import SplitPrefixRead


def pack_ownership(groups, checked_groups, owners, table_width):
    return _pack_ownership(groups, checked_groups, owners, table_width, typed_prefix=False)[:4]


def _pack_ownership(groups, checked_groups, owners, table_width, *, typed_prefix):
    headers, sparse, offsets = [], [], {}
    if typed_prefix:
        import numpy as np

        slots = np.empty(sum(group.read.kv_len for group in groups), dtype=np.int32)
    else:
        slots = []
    offset = typed_rows = 0
    for group in groups:
        read = group.read
        offsets[id(group)] = offset
        end = offset + read.kv_len
        if not typed_prefix:
            slots.extend(read.slots)
        elif isinstance(read, SplitPrefixRead) and read.prefix is not None:
            dense = read.dense_prefix
            if not 0 < dense <= read.kv_len or read.slots[:dense] != read.prefix.slots:
                raise ValueError("typed KV prefix differs from the validated read order")
            slots[offset:offset+dense] = read.prefix.int32_slots
            slots[offset+dense:end] = read.slots[dense:]
            typed_rows += dense
        else:
            slots[offset:end] = read.slots
        offset = end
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
    return headers + sparse, slots, largest, checked, typed_rows


class CompactReadOwnership:
    """Use one shared slot array but retain an independent live table comparison."""

    representation = "compact"

    def __init__(self, plan, owners, table, checked_groups):
        import torch

        self.shape = table.shape
        self.packed_upload = environ.get("SCHEDULER_PACK_COMPACT_OWNERSHIP") == "1"
        typed_prefix = environ.get("SCHEDULER_TYPED_KV_PREFIX") == "1"
        if typed_prefix and (self.packed_upload or table.dtype != torch.int32):
            raise ValueError("typed KV prefix requires separate operands and an int32 request table")
        fields, slots, largest, self.checked_rows, self.typed_prefix_rows = _pack_ownership(
            plan.groups, checked_groups, owners, table.shape[1], typed_prefix=typed_prefix)
        if self.packed_upload:
            if table.dtype != torch.int32:
                raise ValueError("packed compact ownership requires an int32 request table")
            n_fields = len(fields)
            fields.extend(slots)
            operands = torch.tensor(fields, dtype=torch.int32, device="cpu").to(
                table.device, non_blocking=True)
            self.fields, self.slots = operands.split((n_fields, len(slots)))
        else:
            self.slots = torch.from_numpy(slots).to(table.device) if typed_prefix else table.new_tensor(slots)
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
