"""Compile one ordered frozen LLaDA wave from its live private KV leases."""
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property
from time import thread_time_ns
from typing import NamedTuple

from .mixedq_budget_input import InvalidBudgetVector
from .mixedq_llada_v1 import Projection
from .mixedq_plan import CrossRequestAlias, LLADA_BLOCK, MalformedReceipt, PlanLimitExceeded, q_tiers


class _Read(NamedTuple):
    end: int
    positions: tuple
    slots: tuple
    dense_prefix: int = 0

    @property
    def kv_len(self):
        return len(self.slots)


class SplitPrefixRead(NamedTuple):
    end: int
    dense_prefix: int
    active_positions: tuple
    slots: tuple
    prefix: "SlotPrefix | None" = None

    @property
    def positions(self):
        return (*range(self.dense_prefix), *self.active_positions)

    @property
    def last_position(self):
        return self.active_positions[-1] if self.active_positions else self.dense_prefix-1

    @property
    def kv_len(self):
        return len(self.slots)


class _Group(NamedTuple):
    request_index: int
    kind: str
    query_positions: tuple
    read: _Read | SplitPrefixRead


class _Request(NamedTuple):
    requested_q: int
    block_start: int
    actual_q: int
    head_q: int
    tail_q: int


@dataclass(frozen=True)
class SlotPrefix:
    """Private, dense clean prefix with implicit position, epoch and flags."""

    slots: tuple
    position_set: frozenset

    @cached_property
    def positions(self):
        return tuple(range(len(self.slots)))

    @cached_property
    def slot_set(self):
        return frozenset(self.slots)

    @cached_property
    def slot_bounds(self):
        return min(self.slots), max(self.slots)

    @cached_property
    def int32_slots(self):
        import numpy as np

        return np.frombuffer(np.asarray(self.slots, dtype=np.int32).tobytes(), dtype=np.int32)


class SampleMap(NamedTuple):
    indices: tuple
    offsets: tuple
    old_ids: tuple


class PrivateDecoderLayout(NamedTuple):
    requests: tuple
    groups: tuple
    positions: tuple
    write_slots: tuple
    request_qo_indptr: tuple
    input_ids: tuple
    owners: tuple
    sequence_ends: tuple
    prefix_groups: int
    slot_prefix_groups: int = 0
    sample_map: SampleMap | None = None

    @property
    def flat_size(self):
        return len(self.positions)


class PrefixAliasIndex:
    """Track disjoint immutable prefix slots for the current request roster."""

    def __init__(self):
        self._rows = {}
        self.slots = set()
        self.reused_slots = 0

    def update(self, owners_and_prefixes, max_slot):
        rows = {}
        for owner, prefix in owners_and_prefixes:
            if type(owner) is not int or owner < 0 or owner in rows:
                raise MalformedReceipt("private decoder pool rows must be unique")
            if prefix is not None:
                if type(prefix) is not SlotPrefix or not prefix.slots:
                    raise MalformedReceipt("expected an immutable dense slot prefix")
                low, high = prefix.slot_bounds
                if low <= 0 or high > max_slot:
                    raise MalformedReceipt("out-of-pool or dummy slot in private decoder layout")
            rows[owner] = prefix
        slots = self.slots
        self.reused_slots = 0
        for owner, old in self._rows.items():
            if old is not None and rows.get(owner) is not old:
                slots.difference_update(old.slot_set)
        for owner, prefix in rows.items():
            if prefix is not None:
                if self._rows.get(owner) is prefix:
                    self.reused_slots += len(prefix.slots)
                    continue
                values = prefix.slot_set
                if len(values) != len(prefix.slots) or not slots.isdisjoint(values):
                    self._rows = {}
                    slots.clear()
                    raise CrossRequestAlias("private read or write slots alias a different KV position")
                slots.update(values)
        self._rows = rows


def compile_private_layout(selected, *, committed_prefix, max_slot, reuse_prefix_facts=False,
                           split_read_prefix=False, bounded_prefix_scan=False, phase_profile=None,
                           prefix_alias_index=None, checked_layouts=None, share_sample_map=False):
    """Resolve physical groups independently of the frozen projection's read witness."""
    if bounded_prefix_scan and not split_read_prefix:
        raise ValueError("bounded prefix scan requires split read prefixes")
    seen_requests, seen_owners, occupied = set(), set(), set()
    requests, groups, positions, writes, inputs, owners, ends = [], [], [], [], [], [], []
    qptr = [0]
    if share_sample_map:
        sampled_indices, sample_offsets, old_ids = [], [0], []
    prefix_groups = slot_prefix_groups = 0
    block = LLADA_BLOCK
    tiers = q_tiers()
    if phase_profile is not None:
        phases = dict.fromkeys(("projection", "prefix", "slots_and_aliases", "visibility", "read_groups",
                                "request_output"), 0)
        stamp = thread_time_ns()

        def phase(name):
            nonlocal stamp
            now = thread_time_ns()
            phases[name] += now-stamp
            stamp = now
    else:
        phase = None
    indexed_slots = None
    prefixes = None
    if prefix_alias_index is not None:
        if not split_read_prefix or phase_profile is not None:
            raise ValueError("prefix alias index requires an uninstrumented split prefix layout")
        selected = tuple(selected)
        prefixes = tuple(committed_prefix(live) for live, _, _ in selected)
        prefix_alias_index.update(((live.row, prefix)
                                   for (live, _, _), prefix in zip(selected, prefixes, strict=True)),
                                  max_slot)
        indexed_slots = prefix_alias_index.slots
    for request_index, (live, call, end) in enumerate(selected):
        state = live.state
        ctrl = state.ctrl
        rid = state.spec.request_id
        if (live.released or ctrl is None or ctrl.done or ctrl.failed or type(call) is not Projection
                or call.request_id != rid or type(call.revision) is not int or call.revision != ctrl.version):
            raise InvalidBudgetVector("private layout requires a live projection at the current revision")
        if (type(rid) is not str or not rid or rid in seen_requests or type(live.row) is not int
                or live.row < 0 or live.row in seen_owners):
            raise MalformedReceipt("private decoder requests and pool rows must be unique")
        seen_requests.add(rid)
        seen_owners.add(live.row)

        head = state.head
        if type(head) is not int or head < 0 or head % block or type(end) is not int:
            raise MalformedReceipt("invalid frozen decoder block or sequence end")
        head_end = head+block
        rows = call.rows
        if (call.requested_q not in tiers or type(call.requested_q) is not int
                or not rows or len(rows) > call.requested_q
                or any(type(p) is not int for p in rows)
                or any(a >= b for a, b in zip(rows, rows[1:]))
                or rows[0] < max(head, state.origin) or rows[-1] >= min(head_end+block, ctrl.end)):
            raise MalformedReceipt("invalid ordered decoder query rows")
        split = bisect_left(rows, head_end)
        has_tail = split < len(rows)
        if has_tail and (call.requested_q != 2*block or not state.may_execute_2b()):
            raise InvalidBudgetVector("tail query rows require a legal 2B grant")
        row_set = set(rows)
        if (tuple(ctrl.ids[p] for p in rows) != call.inputs or not row_set.issuperset(call.sampled)
                or tuple(sorted(ctrl.dirty.intersection(row_set))) != call.paid_dirty):
            raise InvalidBudgetVector("decoder inputs, sampling rows or paid debt disagree with the live projection")
        if phase:
            phase("projection")

        prefix = committed_prefix(live) if prefixes is None else prefixes[request_index]
        split_prefix = split_read_prefix and type(prefix) is SlotPrefix
        if prefix is None:
            active = ctrl.initialized
            prefix_positions = prefix_slots = ()
            prefix_slot_set = frozenset()
        else:
            prefix_positions = () if split_prefix else prefix.positions
            prefix_slots, prefix_slot_set = prefix.slots, prefix.slot_set
            if bounded_prefix_scan and split_prefix and len(prefix_slots) == head:
                # The prefix provider has already checked that [0, head) is clean and resident.
                active = ctrl.initialized.intersection(range(head, head_end+block))
                if len(ctrl.initialized) != head+len(active):
                    active = ctrl.initialized.difference(prefix.position_set)
            else:
                active = ctrl.initialized.difference(prefix.position_set)
        prefix_len = len(prefix_slots)
        if split_prefix and prefix_len != head:
            raise MalformedReceipt("split read prefix must end at the active block")
        if phase:
            phase("prefix")
        occupied_positions = active | row_set
        if (len(active)+prefix_len > 65536 or min(occupied_positions) < prefix_len
                or max(occupied_positions) >= len(live.slots)):
            raise MalformedReceipt("decoder position outside the allocated lease")
        slots = live.slots
        local_slots = {slots[p] for p in occupied_positions}
        bad_prefix_alias = (
            (len(prefix_slot_set) != len(prefix_slots) or not local_slots.isdisjoint(prefix_slot_set)
             or not occupied.isdisjoint(prefix_slot_set)) if indexed_slots is None
            else not indexed_slots.isdisjoint(local_slots))
        if len(local_slots) != len(occupied_positions) or not occupied.isdisjoint(local_slots) or bad_prefix_alias:
            raise CrossRequestAlias("private read or write slots alias a different KV position")
        if indexed_slots is not None:
            prefix_outside = False  # Rechecked against the live pool while building the index.
        elif (reuse_prefix_facts and prefix is not None) or (bounded_prefix_scan and split_prefix):
            prefix_min, prefix_max = prefix.slot_bounds
            prefix_outside = prefix_min <= 0 or prefix_max > max_slot
        else:
            prefix_outside = prefix_slots and (min(prefix_slots) <= 0 or max(prefix_slots) > max_slot)
        if (any(type(slot) is not int for slot in local_slots)
                or min(local_slots) <= 0 or max(local_slots) > max_slot or
                prefix_outside):
            raise MalformedReceipt("out-of-pool or dummy slot in private decoder layout")
        if indexed_slots is None:
            occupied.update(prefix_slot_set)
        occupied.update(local_slots)
        if phase:
            phase("slots_and_aliases")

        visible_end = head_end+block if has_tail else head_end
        ordered = sorted(p for p in ((active-ctrl.dirty) | row_set) if p < visible_end)
        if phase:
            phase("visibility")
        all_slots = prefix_slots+tuple(slots[p] for p in ordered)
        if split_prefix:
            # Active positions are unique and disjoint from the dense prefix.
            if (len(call.keys) != prefix_len+len(ordered) or not prefix.position_set.issubset(call.keys)
                    or not call.keys.issuperset(ordered)
                    or end != call.end or end != (ordered[-1]+1 if ordered else prefix_len)):
                raise MalformedReceipt("compiled read positions differ from the frozen projection")
            if split:
                head_reads = bisect_left(ordered, head_end)
                groups.append(_Group(request_index, "head", rows[:split],
                                     SplitPrefixRead(head_end, prefix_len, tuple(ordered[:head_reads]),
                                                     all_slots[:prefix_len+head_reads], prefix)))
            if has_tail:
                groups.append(_Group(request_index, "tail", rows[split:],
                                     SplitPrefixRead(visible_end, prefix_len, tuple(ordered), all_slots, prefix)))
        else:
            all_positions = prefix_positions+tuple(ordered)
            keys = (prefix.position_set.union(ordered) if reuse_prefix_facts and prefix is not None
                    else frozenset(all_positions))
            if not all_positions or keys != call.keys or end != call.end or end != all_positions[-1]+1:
                raise MalformedReceipt("compiled read positions differ from the frozen projection")
            if split:
                head_reads = bisect_left(all_positions, head_end)
                groups.append(_Group(request_index, "head", rows[:split],
                                     _Read(head_end, all_positions[:head_reads], all_slots[:head_reads], prefix_len)))
            if has_tail:
                groups.append(_Group(request_index, "tail", rows[split:],
                                     _Read(visible_end, all_positions, all_slots, prefix_len)))
        if phase:
            phase("read_groups")
        prefix_groups += (bool(split)+has_tail) if prefix is not None else 0
        if type(prefix) is SlotPrefix:
            slot_prefix_groups += bool(split)+has_tail
        effective_q = call.requested_q if has_tail else min(block, call.requested_q)
        requests.append(_Request(effective_q, head, len(rows), split, len(rows)-split))
        if share_sample_map:
            base = len(positions)
            if call.sampled == rows:
                sampled_indices.extend(range(base, base+len(rows)))
                old_ids.append(call.inputs)
            elif call.sampled:
                local = tuple(map(rows.index, call.sampled))
                sampled_indices.extend(base+i for i in local)
                old_ids.append(tuple(map(call.inputs.__getitem__, local)))
            else:
                old_ids.append(())
            sample_offsets.append(len(sampled_indices))
        positions.extend(rows)
        writes.extend(slots[p] for p in rows)
        inputs.extend(call.inputs)
        owners.append(live.row)
        ends.append(end)
        qptr.append(len(positions))
        if phase:
            phase("request_output")

    if not groups or len(positions) > 8192 or len(groups) > 2048:
        raise PlanLimitExceeded("private decoder batch lies outside the bounded layout")
    layout = PrivateDecoderLayout(tuple(requests), tuple(groups), tuple(positions), tuple(writes), tuple(qptr),
                                  tuple(inputs), tuple(owners), tuple(ends), prefix_groups, slot_prefix_groups,
                                  SampleMap(tuple(sampled_indices), tuple(sample_offsets), tuple(old_ids))
                                  if share_sample_map else None)
    if checked_layouts is not None:
        checked_layouts.append((layout, max_slot))
    if phase:
        phase_profile.update(phases, final_output=thread_time_ns()-stamp, requests=len(requests))
    return layout


def verify_private_layout(layout, reference):
    """Assert the native decoder consumes the same layout as the general receipt path."""
    requests = tuple((r.requested_q, r.block_start, r.actual_q, r.head_q, r.tail_q) for r in reference.requests)
    groups = tuple((g.request_index, g.kind, g.query_positions, (g.read.end, g.read.positions, g.read.slots))
                   for g in reference.groups)
    physical = tuple((g.request_index, g.kind, g.query_positions, (g.read.end, g.read.positions, g.read.slots))
                     for g in layout.groups)
    if (layout.requests != requests or physical != groups
            or layout.positions != reference.flat_positions or layout.write_slots != reference.writes.slots
            or layout.request_qo_indptr != reference.request_qo_indptr
            or reference.request_order_to_flat != tuple(range(layout.flat_size))):
        raise RuntimeError("compiled layout differs from the independently validated physical receipt")
    for group in layout.groups:
        read = group.read
        if not 0 <= read.dense_prefix <= read.kv_len or (
                read.positions[:read.dense_prefix] != tuple(range(read.dense_prefix))):
            raise RuntimeError("compiled dense prefix differs from the physical read positions")
