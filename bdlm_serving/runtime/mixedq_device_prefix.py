"""Stage immutable prefix slot IDs independently of the live SGLang table."""

from typing import NamedTuple

from .mixedq_compact_ownership import CompactReadOwnership
from .mixedq_private_layout import SplitPrefixRead


class PrefixWave(NamedTuple):
    fields: list
    payload: list
    sources: list
    copies: list
    updates: dict
    largest: int
    checked: int
    staged_rows: int
    reused_rows: int


def pack_prefix_wave(groups, owners, width, cached):
    headers, positions, suffix_slots, sources, copies, prefix_values = [], [], [], [], [], []
    updates = {}
    largest = checked = reused = 0
    for group in groups:
        read = group.read
        owner = owners[group.request_index]
        prefix = read.prefix if type(read) is SplitPrefixRead else None
        dense = read.dense_prefix
        sparse = read.active_positions if type(read) is SplitPrefixRead else read.positions[dense:]
        size = read.kv_len
        last = sparse[-1] if sparse else dense-1
        if not 0 <= dense <= size or len(sparse) != size-dense or last >= width:
            raise ValueError("absolute position outside request-to-token table")
        if prefix is not None and len(prefix.slots) != dense:
            raise ValueError("committed prefix length differs from the read layout")
        # Only the compiled layout can supply a canonical prefix witness.
        if owner not in updates:
            updates[owner] = prefix
            old = cached.get(owner)
            if prefix is not None and old is not prefix:
                start = (len(old.slots) if old is not None and
                         prefix.slots[:len(old.slots)] == old.slots else 0)
                if start < dense:
                    copies.extend((owner, start, dense-start, len(prefix_values)))
                    prefix_values.extend(prefix.slots[start:])
        elif updates[owner] is not prefix:
            raise ValueError("groups disagree on the request's committed prefix")
        skipped = dense if prefix is not None else 0
        headers.extend((owner, checked, size, dense, len(positions)))
        positions.extend(sparse)
        sources.extend((skipped, len(suffix_slots)))
        suffix_slots.extend(read.slots[skipped:])
        checked += size
        reused += skipped
        largest = max(largest, size)
    return PrefixWave(headers + positions, suffix_slots + prefix_values, sources,
                      copies, updates, largest, checked, len(prefix_values), reused-len(prefix_values))


class DevicePrefixCache:
    """One private cache per synchronous runner and request-to-token pool."""

    def __init__(self, table):
        import torch

        if not table.is_cuda or table.dtype != torch.int32:
            raise ValueError("device prefix cache requires a CUDA int32 request table")
        if table.numel() * table.element_size() > 128 << 20:
            raise ValueError("device prefix cache exceeds its 128 MiB limit")
        self.table = table
        self.mirror = torch.empty(table.shape, dtype=table.dtype, device=table.device)
        self.stream = torch.cuda.current_stream(table.device)
        self.cached = {}

    def invalidate(self, owner):
        self.cached.pop(owner, None)

    def prepare(self, plan, owners, table):
        import torch
        import triton

        from .mixedq_ownership_kernel import assemble_prefix_slots, stage_prefix_slots

        if table is not self.table or torch.cuda.current_stream(table.device) != self.stream:
            raise ValueError("device prefix cache cannot move between tables or streams")
        width = table.shape[1]
        wave = pack_prefix_wave(plan.groups, owners, width, self.cached)
        n_groups, n_fields, n_copies = len(plan.groups), len(wave.fields), len(wave.copies)//4
        suffix_rows = len(wave.payload)-wave.staged_rows
        copy_base = n_fields+2*n_groups
        payload_base = copy_base+4*n_copies
        # An enqueue failure must not leave host metadata certifying overwritten rows.
        for owner, prefix in wave.updates.items():
            if self.cached.get(owner) is not prefix:
                self.invalidate(owner)
        device = table.device
        operands = torch.tensor(wave.fields + wave.sources + wave.copies + wave.payload,
                                dtype=torch.int32, device="cpu").to(device, non_blocking=True)
        fields = operands[:n_fields]
        live_slots = torch.empty(wave.checked, dtype=table.dtype, device=device)
        tile = 128
        if n_copies:
            max_delta = max(wave.copies[2::4])
            stage_prefix_slots[(triton.cdiv(max_delta, tile), n_copies)](
                self.mirror, operands, width, copy_base, payload_base+suffix_rows, tile)
        assemble_prefix_slots[(triton.cdiv(wave.largest, tile), n_groups)](
            self.mirror, operands, live_slots, width, n_fields, payload_base, tile)
        self.cached.update((owner, prefix) for owner, prefix in wave.updates.items() if prefix is not None)
        return DevicePrefixReadOwnership(table, fields, live_slots, n_groups, wave)


class DevicePrefixReadOwnership(CompactReadOwnership):
    def __init__(self, table, fields, slots, groups, wave):
        self.shape = table.shape
        self.fields, self.slots = fields, slots
        self.groups, self.largest, self.checked_rows = groups, wave.largest, wave.checked
        self.prefix_stats = dict(reused_rows=wave.reused_rows, staged_rows=wave.staged_rows,
                                 suffix_rows=len(wave.payload)-wave.staged_rows)
