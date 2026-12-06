from types import SimpleNamespace

import pytest
import torch

from bdlm_serving.runtime.mixedq_compact_ownership import CompactReadOwnership, pack_ownership
from bdlm_serving.runtime.mixedq_private_layout import SlotPrefix, SplitPrefixRead, _Group, _Read
from bdlm_serving.runtime.mixedq_srt import PreparedReadOwnership, _private_ownership_groups


def groups_for_check():
    prefix = tuple(range(260))
    slots = tuple(range(600, 860))
    return (
        _Group(0, "head", (270,), _Read(288, prefix+(270,), slots+(909,), len(prefix))),
        _Group(0, "tail", (300,), _Read(320, prefix+(270, 300), slots+(909, 999), len(prefix))),
        _Group(1, "head", (2,), _Read(32, (2, 6), (7, 15))),
    )


def split_groups_for_check():
    head, tail, short = groups_for_check()
    dense = head.read.dense_prefix
    prefix = SlotPrefix(head.read.slots[:dense], frozenset(range(dense)))
    return tuple(group._replace(read=SplitPrefixRead(group.read.end, dense, group.read.positions[dense:],
                                                    group.read.slots, prefix))
                 for group in (head, tail)) + (short,)


def test_compact_ownership_packing_keeps_fa2_slots_and_covers_maximal_read_maps():
    groups = groups_for_check()
    fields, slots, largest, checked = pack_ownership(groups, _private_ownership_groups(groups), (2, 0), 336)
    assert fields == [2, 261, 262, 260, 0, 0, 523, 2, 0, 2, 270, 300, 2, 6]
    assert slots == [slot for group in groups for slot in group.read.slots]
    assert largest == 262 and checked == 264
    with pytest.raises(ValueError, match="outside"):
        pack_ownership(groups, _private_ownership_groups(groups), (2, 0), 300)


def test_compact_ownership_packing_preserves_full_separate_check_coverage():
    groups = groups_for_check()
    fields, slots, largest, checked = pack_ownership(groups, groups, (2, 0), 336)
    assert fields == [2, 0, 261, 260, 0, 2, 261, 262, 260, 1, 0, 523, 2, 0, 3, 270, 270, 300, 2, 6]
    assert slots == [slot for group in groups for slot in group.read.slots]
    assert largest == 262 and checked == len(slots) == 525


def test_packed_operands_preserve_fields_slots_and_table_dtype(monkeypatch):
    groups = groups_for_check()
    plan = SimpleNamespace(groups=groups)
    table = torch.zeros((3, 336), dtype=torch.int32)
    ref = CompactReadOwnership(plan, (2, 0), table, groups)
    monkeypatch.setenv("SCHEDULER_PACK_COMPACT_OWNERSHIP", "1")
    packed = CompactReadOwnership(plan, (2, 0), table, groups)
    assert packed.packed_upload
    assert torch.equal(ref.fields, packed.fields) and torch.equal(ref.slots, packed.slots)
    assert packed.fields.untyped_storage().data_ptr() == packed.slots.untyped_storage().data_ptr()
    with pytest.raises(ValueError, match="int32 request table"):
        CompactReadOwnership(plan, (2, 0), table.to(torch.int64), groups)


def test_typed_prefix_reuses_int32_prefix_without_changing_slot_order(monkeypatch):
    groups = split_groups_for_check()
    plan = SimpleNamespace(groups=groups)
    table = torch.zeros((3, 336), dtype=torch.int32)
    ref = CompactReadOwnership(plan, (2, 0), table, groups)
    monkeypatch.setenv("SCHEDULER_TYPED_KV_PREFIX", "1")
    candidate = CompactReadOwnership(plan, (2, 0), table, groups)
    prefix = groups[0].read.prefix
    assert prefix.int32_slots is groups[1].read.prefix.int32_slots
    assert not prefix.int32_slots.flags.writeable
    assert candidate.typed_prefix_rows == 520
    assert torch.equal(ref.fields, candidate.fields) and torch.equal(ref.slots, candidate.slots)
    group = groups[0]
    wrong = group.read._replace(slots=(901, *group.read.slots[1:]))
    with pytest.raises(ValueError, match="differs from the validated read order"):
        CompactReadOwnership(SimpleNamespace(groups=(group._replace(read=wrong),)), (2, 0), table, ())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("deduplicate", [False, True])
@pytest.mark.parametrize("mode", ["original", "packed", "typed"])
def test_compact_ownership_matches_reference_and_rechecks_stale_device_slots(deduplicate, mode, monkeypatch):
    monkeypatch.setenv("SCHEDULER_PACK_COMPACT_OWNERSHIP", str(int(mode == "packed")))
    monkeypatch.setenv("SCHEDULER_TYPED_KV_PREFIX", str(int(mode == "typed")))
    groups = split_groups_for_check() if mode == "typed" else groups_for_check()
    owners = (2, 0)
    plan = SimpleNamespace(groups=groups)
    table = torch.zeros((336, 3), dtype=torch.int32, device="cuda").T
    for group in _private_ownership_groups(groups):
        table[owners[group.request_index], list(group.read.positions)] = torch.tensor(
            group.read.slots, dtype=table.dtype, device=table.device)
    ref = PreparedReadOwnership(plan, owners, table, deduplicate=deduplicate)
    checked_groups = _private_ownership_groups(groups) if deduplicate else groups
    compact = CompactReadOwnership(plan, owners, table, checked_groups)
    assert torch.equal(ref.slots, compact.slots)
    assert ref.checked_rows == compact.checked_rows
    assert ref.matches(table) and compact.matches(table)
    assert not compact.matches(table[:, :-1])
    assert ref.live_matches(table).item() and compact.live_matches(table).item()
    for owner, position in [(2, 0), (2, 129), (2, 259), (2, 300), (0, 6)]:
        prior = int(table[owner, position].item())
        table[owner, position] = -1
        assert not compact.matches(table)
        assert not compact.live_matches(table).item()
        assert not ref.live_matches(table).item()
        table[owner, position] = prior
