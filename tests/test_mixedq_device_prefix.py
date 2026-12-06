from types import SimpleNamespace
from unittest import SkipTest

from bdlm_serving.runtime.mixedq_compact_ownership import pack_ownership
from bdlm_serving.runtime.mixedq_device_prefix import DevicePrefixCache, pack_prefix_wave
from bdlm_serving.runtime.mixedq_private_layout import SlotPrefix, SplitPrefixRead, _Group, _Read


def prefix(start, stop):
    slots = tuple(range(start, stop))
    return SlotPrefix(slots, frozenset(range(len(slots))))


def groups(p):
    n = len(p.slots)
    head = _Group(0, "head", (n+1,), SplitPrefixRead(n+32, n, (n+1,), p.slots+(702,), p))
    tail = _Group(0, "tail", (n+33,), SplitPrefixRead(n+64, n, (n+1, n+33), p.slots+(702, 801), p))
    fallback = _Group(1, "head", (2,), _Read(32, (0, 2), (9, 99), 1))
    return head, tail, fallback


def test_prefix_stage_colds_hits_growth_and_reassignment():
    p = prefix(100, 260)
    grown = prefix(100, 292)
    first = groups(p)
    owners = (2, 0)
    cold = pack_prefix_wave(first, owners, 384, {})
    assert cold.copies == [2, 0, 160, 0]
    assert cold.sources == [160, 0, 160, 1, 0, 3]
    assert cold.payload[:5] == [702, 702, 801, 9, 99]
    assert cold.payload[5:] == list(p.slots)
    expected_fields, expected_slots, *_ = pack_ownership(first, first, owners, 384)
    assert cold.fields == expected_fields and cold.checked == len(expected_slots)
    assert cold.reused_rows == 160  # The same prefix serves both the head and tail.
    hot = pack_prefix_wave(first, owners, 384, {2: p})
    assert not hot.copies and hot.reused_rows == 320
    assert hot.payload == cold.payload[:5]
    delta = pack_prefix_wave(groups(grown), owners, 384, {2: p})
    assert delta.copies == [2, 160, 32, 0] and delta.staged_rows == 32
    assert delta.payload[5:] == list(grown.slots[160:])
    replacement = prefix(400, 560)
    reassigned = pack_prefix_wave(groups(replacement), owners, 384, {2: grown})
    assert reassigned.copies == [2, 0, 160, 0]
    plain = _Group(0, "head", (1,), _Read(32, (0, 1), (19, 299), 1))
    dirty = pack_prefix_wave((plain,), owners, 384, {2: p})
    assert dirty.updates == {2: None} and not dirty.copies
    assert dirty.sources == [0, 0] and dirty.payload == [19, 299]


def test_device_prefix_reconstructs_fa2_indices_and_rechecks_live_table():
    import torch

    if not torch.cuda.is_available():
        raise SkipTest("requires CUDA and Triton")
    table = torch.zeros((384, 3), dtype=torch.int32, device="cuda").T
    cache = DevicePrefixCache(table)
    p = prefix(100, 260)
    grown = prefix(100, 292)
    owners = (2, 0)

    def wave(reads, staged, *, seed_table=True):
        if seed_table:
            table.zero_()
            for group in reads:
                table[owners[group.request_index], list(group.read.positions)] = torch.tensor(
                    group.read.slots, dtype=table.dtype, device=table.device)
        ref_fields, flat, _, checked = pack_ownership(reads, reads, owners, table.shape[1])
        candidate = cache.prepare(SimpleNamespace(groups=reads), owners, table)
        assert candidate.fields.tolist() == ref_fields
        assert candidate.slots.tolist() == flat
        assert candidate.checked_rows == checked
        assert candidate.prefix_stats["staged_rows"] == staged
        return candidate

    assert wave(groups(p), 160).matches(table)
    assert wave(groups(p), 0).matches(table)
    assert wave(groups(grown), 32).matches(table)
    for owner, pos in ((2, 2), (2, 143), (2, len(grown.slots)+33), (0, 0)):
        table[owner, pos] = -1
        assert not wave(groups(grown), 0, seed_table=False).matches(table)
        assert wave(groups(grown), 0).matches(table)
    dirty = _Group(0, "head", (1,), _Read(32, (0, 1), (19, 299), 1))
    assert wave((dirty,), 0).matches(table)
    assert 2 not in cache.cached
    assert wave(groups(p), 160).matches(table)
    cache.invalidate(2)
    assert wave(groups(p), 160).matches(table)


def test_batched_retirement_clears_exact_ranges_on_cuda():
    import torch

    from bdlm_serving.runtime.mixedq_host_kv import clear_request_rows

    if not torch.cuda.is_available():
        raise SkipTest("requires CUDA and Triton")
    table = torch.full((608, 5), 71, dtype=torch.int32, device="cuda").T
    assert clear_request_rows(table, [(3, 271), (0, 517), (2, 0)])
    expected = torch.full_like(table, 71)
    expected[3, :271] = 0
    expected[0, :517] = 0
    assert torch.equal(table, expected)
    assert not clear_request_rows(table, [(2, 0)])
    for malformed in ([(3, 1), (3, 2)], [(1, 609)], [(5, 10)]):
        try:
            clear_request_rows(table, malformed)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid clear was accepted")
    assert torch.equal(table, expected)


if __name__ == "__main__":
    test_prefix_stage_colds_hits_growth_and_reassignment()
    test_device_prefix_reconstructs_fa2_indices_and_rechecks_live_table()
    test_batched_retirement_clears_exact_ranges_on_cuda()
    print("device prefix ownership and exact batched row clearing passed")
