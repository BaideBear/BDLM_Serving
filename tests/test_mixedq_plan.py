import dataclasses

import pytest

from bdlm_serving.runtime.mixedq_plan import (
    CommittedPrefix,
    CommittedRequestReceipt,
    CrossRequestAlias,
    IllegalQLegality,
    LLADA_MODEL_ID,
    MalformedReceipt,
    MixedQReceipt,
    PlanLimitExceeded,
    QLegality,
    QLegalityError,
    ReadMap,
    RequestReceipt,
    ResidentSlot,
    SetwiseJointReadReceipt,
    SetwiseJointReadPrefixReceipt,
    SetwiseReadPrefixReceipt,
    SetwiseSlotCheckReceipt,
    SharedJointReadReceipt,
    TailState,
    UnknownQLegality,
    WriteSlot,
    build_plan,
    classify_q,
    q_tiers,
    validate_receipt,
)


def _request(request_id, requested_q, positions, *, block_start=5, slot_base=1000,
             tail_state=TailState.CLOSED, tail_end=None, kv_epoch=0,
             allow_dirty_reads=False, writes=None, resident=None,
             omit=(), stale=(), dirty=(), shared_prefix=True,
             sampler_eligible=True, required_next_op="decoder_forward",
             model_id=LLADA_MODEL_ID):
    """Build a consistent receipt with optional resident holes/stale/dirty rows."""

    tail_state = TailState.coerce(tail_state)
    head_end = block_start + 32
    if tail_state is TailState.OPEN:
        tail_end = head_end + 32 if tail_end is None else tail_end
    else:
        tail_end = None
    positions = tuple(positions)
    if writes is None:
        writes = tuple(WriteSlot(p, slot_base + p) for p in positions)
    if resident is None:
        resident = []
        if shared_prefix:
            resident.extend(
                ResidentSlot(p, p, kv_epoch, read_only=True)
                for p in range(block_start))
        block_end = tail_end if tail_state is TailState.OPEN else head_end
        for p in range(block_start, block_end):
            if p in omit:
                continue
            resident.append(ResidentSlot(
                p, slot_base + p, 0 if p in stale else kv_epoch,
                dirty=p in dirty))
    return RequestReceipt(
        request_id=request_id,
        requested_q=requested_q,
        query_positions=positions,
        block_start=block_start,
        head_end=head_end,
        prefix_end=block_start,
        kv_epoch=kv_epoch,
        writes=writes,
        resident=tuple(resident),
        tail_state=tail_state,
        tail_end=tail_end,
        allow_dirty_reads=allow_dirty_reads,
        sampler_eligible=sampler_eligible,
        required_next_op=required_next_op,
        model_id=model_id,
    )


def _receipt(*requests, setwise_slot_checks=False, **kwargs):
    receipt = SetwiseSlotCheckReceipt if setwise_slot_checks else MixedQReceipt
    return receipt(requests=tuple(requests), **kwargs)


def _mixed_receipt():
    # Four logical groups, 104 actual rows: the explicit unaligned-start case.
    return _receipt(
        _request("r0", 8, range(5, 13), block_start=5, slot_base=1000),
        _request("r1", 32, range(11, 43), block_start=11, slot_base=2000),
        _request(
            "r2", 64, tuple(range(37, 69)) + tuple(range(69, 101)),
            block_start=37, slot_base=3000, tail_state=TailState.OPEN),
    )


@pytest.mark.parametrize("receipt_type", (MixedQReceipt, SetwiseSlotCheckReceipt, SetwiseReadPrefixReceipt))
def test_committed_prefix_is_bound_to_the_current_receipt(receipt_type):
    raw = _request("prefix", 64, (5, 37), tail_state=TailState.OPEN, kv_epoch=1,
                   stale={8}, dirty={40})
    prefix = CommittedPrefix(raw.resident[:raw.block_start], epoch=raw.kv_epoch)
    cached = CommittedRequestReceipt(**vars(raw), committed_prefix=prefix)
    candidate = build_plan(receipt_type((cached,)))
    assert dataclasses.replace(candidate, receipt=_receipt(raw)) == build_plan(_receipt(raw))

    remapped = dataclasses.replace(raw.resident[0], slot=659)
    stale_hint = dataclasses.replace(cached, resident=(remapped, *raw.resident[1:]))
    with pytest.raises(MalformedReceipt, match="Committed prefix does not match"):
        build_plan(receipt_type((stale_hint,)))

    alias = _request("alias", 4, (5,), slot_base=3000, writes=(WriteSlot(5, prefix.slots[0]),))
    with pytest.raises(CrossRequestAlias, match="read-only prefix"):
        build_plan(receipt_type((cached, alias)))

    duplicate_slot = dataclasses.replace(raw.resident[-1], slot=prefix.slots[-1])
    malformed = dataclasses.replace(cached, resident=(*raw.resident[:-1], duplicate_slot))
    with pytest.raises(MalformedReceipt, match="Duplicate resident slots"):
        build_plan(receipt_type((malformed,)))


def test_read_map_validates_only_the_suffix_when_given_a_committed_prefix():
    prefix = CommittedPrefix((ResidentSlot(0, 9, 0, read_only=True),), epoch=0)
    read = ReadMap(4, (2, 3), (16, 17), committed_prefix=prefix)
    assert read == ReadMap(4, (0, 2, 3), (9, 16, 17))
    with pytest.raises(MalformedReceipt, match="Read position outside"):
        ReadMap(4, (0, 2), (9, 16), committed_prefix=prefix)
    with pytest.raises(MalformedReceipt, match="Read positions/slots"):
        ReadMap(4, (2,), (False,), committed_prefix=prefix)
    prefix_class = type("ForeignPrefix", (CommittedPrefix,), {})
    with pytest.raises(MalformedReceipt, match="validated span"):
        ReadMap(4, (2,), (16,), committed_prefix=prefix_class(prefix.residents, epoch=0))
    raw = _request("native-proof", 4, (1,), block_start=1, kv_epoch=0)
    foreign = prefix_class(raw.resident[:1], epoch=0)
    observed = CommittedRequestReceipt(**vars(raw), committed_prefix=foreign)
    with pytest.raises(MalformedReceipt, match="Committed prefix does not match"):
        validate_receipt(SetwiseReadPrefixReceipt((observed,)))


def test_head_tail_pack_preserves_request_order_and_has_no_padding():
    receipt = _mixed_receipt()
    checks = validate_receipt(receipt)
    assert [c.legality for c in checks] == [QLegality.LEGAL] * 3
    assert [c.tier for c in checks] == ["B/4", "B", "2B"]

    plan = build_plan(receipt)
    assert plan.actual_q == 104
    assert plan.padding_rows == plan.padded_query_rows == 0
    assert plan.qo_indptr == (0, 8, 40, 72, 104)
    assert plan.group_qlens == (8, 32, 32, 32)
    assert tuple(len(slots) for slots in plan.group_read_slots) == (37, 43, 69, 101)
    assert plan.request_qo_indptr == (0, 8, 40, 104)
    assert plan.group_permutation == (0, 1, 2, 3)
    assert plan.inverse_group_permutation == (0, 1, 2, 3)
    assert plan.request_order_to_flat == tuple(range(104))
    assert plan.flat_to_request_order == tuple(range(104))
    assert plan.writes.rows == tuple(range(104))
    assert plan.writes.positions == plan.flat_positions
    assert plan.phases[0] is plan.writes
    assert all(g.flat_end == plan.qo_indptr[i + 1]
               for i, g in enumerate(plan.groups))
    assert sum(g.flat_end - g.flat_start for g in plan.groups) == plan.flat_size
    assert plan.flat_positions == plan.request_order_positions
    assert plan.flat_positions == tuple(
        p for r in receipt.requests for p in r.query_positions)

    head, tail = plan.groups[2], plan.groups[3]
    assert (head.kind, head.visible_end, head.bidirectional) == ("head", 69, True)
    assert (tail.kind, tail.visible_end, tail.bidirectional) == ("tail", 101, True)
    assert all(p < 69 for p in head.read.positions)
    assert set(range(69, 101)) <= set(tail.read.positions)
    assert head.read.dense and tail.read.dense
    assert plan.requests[2].head_q == plan.requests[2].tail_q == 32
    assert plan.requests[2].actual_q == 64


def test_this_step_writes_are_all_before_reads_and_shadow_holes():
    block_start = 9
    head_end = block_start + 32
    tail_end = head_end + 32
    positions = tuple(range(block_start, tail_end))
    # No block residents at all: reads must be supplied by the write phase.
    request = _request(
        "r", 64, positions, block_start=block_start, slot_base=4000,
        tail_state=TailState.OPEN, omit=set(positions))
    plan = build_plan(_receipt(request))

    assert plan.phases[0] is plan.writes
    assert plan.writes.rows == tuple(range(64))
    assert plan.writes.positions == plan.flat_positions
    head, tail = plan.groups
    head_slots = {4000 + p for p in range(block_start, head_end)}
    tail_slots = {4000 + p for p in range(head_end, tail_end)}
    assert set(head.read.slots) == head_slots | set(range(block_start))
    assert set(head.read.slots).isdisjoint(tail_slots)
    assert set(tail.read.slots) == head_slots | tail_slots | set(range(block_start))
    assert head.read.dense and tail.read.dense


def test_write_phase_shadows_stale_or_unpermitted_resident_at_the_same_position():
    request = _request(
        "r", 4, range(5, 9), block_start=5, kv_epoch=2,
        stale={6}, dirty={7}, allow_dirty_reads=False)
    plan = build_plan(_receipt(request))
    read = plan.groups[0].read
    assert 6 in read.positions and 7 in read.positions
    assert read.excluded == ()
    slots = dict(zip(read.positions, read.slots))
    assert slots[6] == 1006 and slots[7] == 1007


@pytest.mark.parametrize("allow_dirty", [False, True])
def test_shared_joint_map_keeps_head_and_tail_slots_and_exclusions(allow_dirty):
    raw = _request("same", 64, (5, 37), tail_state=TailState.OPEN, kv_epoch=2,
                   omit={13, 43}, stale={5, 9, 42}, dirty={11, 37, 45},
                   allow_dirty_reads=allow_dirty)
    prefix = CommittedPrefix(raw.resident[:raw.block_start], epoch=raw.kv_epoch)
    # The old path records excluded slots in resident order, which need not be sorted.
    props = dict(vars(raw), resident=prefix.residents + raw.resident[raw.block_start:][::-1])
    request = CommittedRequestReceipt(**props, committed_prefix=prefix)
    ordinary = _receipt(request)
    reference = build_plan(ordinary, group_order=(1, 0))
    for receipt_type in (SharedJointReadReceipt, SetwiseJointReadReceipt, SetwiseJointReadPrefixReceipt):
        shared = receipt_type((request,))
        assert dataclasses.replace(shared, requests=(request,)).__class__ is receipt_type
        result = build_plan(shared, group_order=(1, 0))
        assert dataclasses.replace(result, receipt=ordinary) == reference


def test_stale_and_dirty_residents_are_filtered_but_permitted_dirty_is_read():
    common = dict(
        block_start=8, slot_base=500, kv_epoch=3,
        omit={28, 31}, stale={29}, dirty={30})
    allowed = _request("a", 16, range(8, 24), allow_dirty_reads=True, **common)
    blocked = _request("b", 16, range(8, 24), allow_dirty_reads=False, **common)

    plan_a = build_plan(_receipt(allowed))
    read_a = plan_a.groups[0].read
    assert 30 in read_a.positions and 530 in read_a.slots
    assert 28 not in read_a.positions
    assert 29 not in read_a.positions
    assert 31 not in read_a.positions
    assert read_a.missing_count == 3
    assert read_a.padding_rows == 0
    assert [(e.position, e.reason) for e in read_a.excluded] == [(29, "stale_epoch")]

    plan_b = build_plan(_receipt(blocked))
    read_b = plan_b.groups[0].read
    assert 30 not in read_b.positions
    assert read_b.missing_count == 4
    assert read_b.padding_rows == 0
    assert [(e.position, e.reason) for e in read_b.excluded] == [
        (29, "stale_epoch"), (30, "dirty_unpermitted")]
    assert read_b.kv_len == len(read_b.positions) == len(read_b.slots)


def test_group_permutation_exposes_inverse_and_restores_output_rows():
    receipt = _mixed_receipt()
    base = build_plan(receipt)
    order = (3, 1, 0, 2)
    plan = build_plan(receipt, group_order=order)

    assert plan.group_permutation == order
    assert all(plan.inverse_group_permutation[b] == p
               for p, b in enumerate(order))
    assert plan.flat_size == base.flat_size == 104
    assert plan.qo_indptr[-1] == 104
    assert all(plan.request_order_to_flat[plan.flat_to_request_order[i]] == i
               for i in range(104))
    assert plan.restore_request_order(plan.flat_positions) == base.flat_positions
    values = tuple(f"row-{i}" for i in range(104))
    assert plan.pack_request_order(plan.restore_request_order(values)) == values
    assert plan.request_order_positions == base.flat_positions


def test_request_order_projection_preserves_exact_receipt_row_order():
    original = (37, 38, 39, 40, 5, 6, 7, 8)
    request = _request(
        "x", 64, original, block_start=5, slot_base=7000,
        tail_state=TailState.OPEN)
    plan = build_plan(_receipt(request))
    assert plan.flat_positions == (5, 6, 7, 8, 37, 38, 39, 40)
    assert plan.request_order_positions == original
    assert plan.restore_request_order(plan.flat_positions) == original
    assert plan.pack_request_order(original) == plan.flat_positions


def test_unknown_2b_is_telemetry_only_and_never_scheduled():
    unknown = _request(
        "u", 64, range(5, 21), block_start=5, tail_state=TailState.UNKNOWN)
    check = classify_q(unknown)
    assert check.legality is QLegality.UNKNOWN
    assert (check.actual_q, check.head_q, check.tail_q) == (16, 16, 0)
    assert check.underfilled == 48
    assert validate_receipt(_receipt(unknown))[0].legality is QLegality.UNKNOWN

    with pytest.raises(UnknownQLegality, match="tail opening gate|never scheduled"):
        build_plan(_receipt(unknown))
    with pytest.raises(TypeError):
        build_plan(_receipt(unknown), allow_unknown_q=True)

    closed = _request("c", 64, range(5, 21), block_start=5,
                      tail_state=TailState.CLOSED)
    assert validate_receipt(_receipt(closed))[0].legality is QLegality.ILLEGAL
    with pytest.raises(IllegalQLegality, match="closed"):
        build_plan(_receipt(closed))

    legal = _request(
        "l", 64, range(5, 69), block_start=5,
        tail_state=TailState.OPEN)
    assert validate_receipt(_receipt(legal))[0].legality is QLegality.LEGAL
    legal_plan = build_plan(_receipt(legal))
    assert legal_plan.actual_q == 64
    with pytest.raises(QLegalityError, match="legal Q checks"):
        dataclasses.replace(legal_plan, checks=(check,))

    underfilled = _request(
        "h", 64, range(5, 21), block_start=5, tail_state=TailState.OPEN)
    checked = validate_receipt(_receipt(underfilled))[0]
    assert checked.legality is QLegality.LEGAL and checked.underfilled == 48
    assert build_plan(_receipt(underfilled)).actual_q == 16


def test_tail_rows_require_2b_and_tail_query_rows_require_open_tail():
    sub_tier_with_tail = _request(
        "s", 32, tuple(range(5, 21)) + tuple(range(37, 41)),
        block_start=5, tail_state=TailState.OPEN)
    assert validate_receipt(_receipt(sub_tier_with_tail))[0].legality is QLegality.ILLEGAL
    with pytest.raises(IllegalQLegality, match="2B"):
        build_plan(_receipt(sub_tier_with_tail))

    unknown_with_tail = _request(
        "x", 64, tuple(range(5, 21)) + tuple(range(37, 41)),
        block_start=5, tail_state=TailState.UNKNOWN)
    with pytest.raises(MalformedReceipt, match="outside"):
        validate_receipt(_receipt(unknown_with_tail))


def test_duplicate_query_and_write_rows_are_rejected():
    duplicate_q = _request(
        "d", 8, (5, 6, 6, 7, 8, 9, 10, 11), block_start=5)
    with pytest.raises(MalformedReceipt, match="Duplicate query"):
        validate_receipt(_receipt(duplicate_q))

    request = _request("w", 4, range(5, 9), block_start=5)
    duplicate_write = dataclasses.replace(
        request,
        writes=(WriteSlot(5, 1005), WriteSlot(6, 1005), WriteSlot(7, 1007),
                WriteSlot(8, 1008)))
    with pytest.raises(MalformedReceipt, match="Duplicate write slots"):
        validate_receipt(_receipt(duplicate_write))

    over_budget = _request("o", 4, range(5, 10), block_start=5)
    with pytest.raises(MalformedReceipt, match="exceed requested_q"):
        validate_receipt(_receipt(over_budget))


@pytest.mark.parametrize("mutation, message", [
    (lambda r: dataclasses.replace(r, head_end=r.head_end + 1), "head_end"),
    (lambda r: dataclasses.replace(r, prefix_end=r.prefix_end - 1), "prefix_end"),
    (lambda r: dataclasses.replace(r, tail_end=99), "tail_end"),
    (lambda r: dataclasses.replace(r, model_id="gemma"), "LLaDA"),
    (lambda r: dataclasses.replace(r, writes=r.writes[:-1]), "one write"),
    (lambda r: dataclasses.replace(r, requested_q=12), "Q tier"),
    (lambda r: dataclasses.replace(r, query_positions=(4, 5, 6, 7)), "Frozen-prefix"),
])
def test_malformed_receipts_are_rejected(mutation, message):
    request = _request("r", 4, range(5, 9), block_start=5)
    with pytest.raises(MalformedReceipt, match=message):
        validate_receipt(_receipt(mutation(request)))


def test_tail_endpoint_and_tail_state_must_agree():
    open_tail = _request(
        "r", 64, range(5, 69), block_start=5, tail_state=TailState.OPEN)
    with pytest.raises(MalformedReceipt, match="tail_end"):
        validate_receipt(_receipt(dataclasses.replace(open_tail, tail_end=100)))
    with pytest.raises(MalformedReceipt, match="Closed/unknown"):
        validate_receipt(_receipt(dataclasses.replace(
            open_tail, tail_state=TailState.CLOSED, tail_end=69)))


def test_future_epoch_and_read_only_active_slot_are_malformed():
    request = _request("r", 4, range(5, 9), block_start=5, kv_epoch=2)
    future = dataclasses.replace(
        request,
        resident=request.resident + (ResidentSlot(50, 900, 3),))
    with pytest.raises(MalformedReceipt, match="newer"):
        validate_receipt(_receipt(future))

    bad_read_only = dataclasses.replace(
        request,
        resident=tuple(
            ResidentSlot(r.position, r.slot, r.epoch, r.dirty, read_only=True)
            if r.position == 6 else r for r in request.resident))
    with pytest.raises(MalformedReceipt, match="[Rr]ead-only"):
        validate_receipt(_receipt(bad_read_only))


def test_duplicate_resident_identity_is_malformed():
    request = _request("r", 4, range(5, 9), block_start=5)
    duplicate_position = dataclasses.replace(
        request, resident=request.resident + (ResidentSlot(6, 777, 0),))
    with pytest.raises(MalformedReceipt, match="Duplicate resident positions"):
        validate_receipt(_receipt(duplicate_position))
    duplicate_slot = dataclasses.replace(
        request, resident=request.resident + (ResidentSlot(50, 1006, 0),))
    with pytest.raises(MalformedReceipt, match="Duplicate resident slots"):
        validate_receipt(_receipt(duplicate_slot))


def test_same_request_write_cannot_alias_a_resident_at_another_position():
    request = _request("r", 4, range(5, 9), block_start=5, slot_base=1000)
    # Resident slot 1020 belongs to position 20; writing it at position 6
    # would silently rewrite a different absolute KV row.
    aliased = dataclasses.replace(
        request,
        writes=(WriteSlot(5, 1005), WriteSlot(6, 1020), WriteSlot(7, 1007),
                WriteSlot(8, 1008)))
    with pytest.raises(MalformedReceipt, match="aliases a different position"):
        validate_receipt(_receipt(aliased))

    stale_request = _request(
        "s", 4, range(5, 9), block_start=5, slot_base=1000,
        kv_epoch=2, stale={20})
    stale_aliased = dataclasses.replace(
        stale_request,
        writes=(WriteSlot(5, 1005), WriteSlot(6, 1020), WriteSlot(7, 1007),
                WriteSlot(8, 1008)))
    with pytest.raises(MalformedReceipt, match="aliases a different position"):
        validate_receipt(_receipt(stale_aliased))

    # Aliasing is not made safe merely because the resident is outside the
    # current visible range or is stale.
    outside = dataclasses.replace(
        request, resident=request.resident + (ResidentSlot(50, 9000, 0),))
    outside_write = dataclasses.replace(
        outside,
        writes=(WriteSlot(5, 1005), WriteSlot(6, 9000), WriteSlot(7, 1007),
                WriteSlot(8, 1008)))
    with pytest.raises(MalformedReceipt, match="aliases a different position"):
        validate_receipt(_receipt(outside_write))


def test_same_position_write_may_use_a_new_slot_and_old_value_is_not_read():
    request = _request("r", 4, range(5, 9), block_start=5, slot_base=1000)
    replaced = dataclasses.replace(
        request,
        writes=(WriteSlot(5, 1005), WriteSlot(6, 9000), WriteSlot(7, 1007),
                WriteSlot(8, 1008)))
    plan = build_plan(_receipt(replaced))
    read = plan.groups[0].read
    slot_at_six = dict(zip(read.positions, read.slots))[6]
    assert slot_at_six == 9000
    assert 1006 not in read.slots


@pytest.mark.parametrize("setwise", (False, True))
def test_cross_request_write_alias_and_shared_read_only_prefix_are_refused(setwise):
    first = _request("a", 4, range(5, 9), block_start=5, slot_base=1000)
    same_slots = _request("b", 4, range(5, 9), block_start=5, slot_base=1000)
    with pytest.raises(CrossRequestAlias, match="more than one row|shared"):
        validate_receipt(_receipt(first, same_slots, setwise_slot_checks=setwise))

    prefix_write = dataclasses.replace(
        first,
        writes=(WriteSlot(5, 0), WriteSlot(6, 1006), WriteSlot(7, 1007),
                WriteSlot(8, 1008)))
    with pytest.raises(CrossRequestAlias, match="read-only prefix"):
        validate_receipt(_receipt(prefix_write, setwise_slot_checks=setwise))

    other = _request("b", 4, range(5, 9), block_start=5, slot_base=2000)
    aliased_private = dataclasses.replace(
        other,
        writes=(WriteSlot(5, 2005), WriteSlot(6, 1020), WriteSlot(7, 2007),
                WriteSlot(8, 2008)))
    with pytest.raises(CrossRequestAlias, match="aliases request"):
        validate_receipt(_receipt(first, aliased_private, setwise_slot_checks=setwise))


@pytest.mark.parametrize("setwise", (False, True))
def test_shared_read_only_prefix_is_allowed_only_at_the_same_position(setwise):
    first = _request("a", 4, range(5, 9), block_start=5, slot_base=1000)
    second = _request("b", 4, range(6, 10), block_start=6, slot_base=2000)
    plan = build_plan(_receipt(first, second, setwise_slot_checks=setwise))
    assert plan.actual_q == 8
    assert 0 in plan.groups[0].read.positions

    moved_prefix = dataclasses.replace(
        second,
        resident=tuple(
            ResidentSlot(p, p - 1, 0, read_only=True) for p in range(1, 6)
        ) + tuple(r for r in second.resident if not r.read_only))
    with pytest.raises(CrossRequestAlias, match="different positions"):
        validate_receipt(_receipt(first, moved_prefix, setwise_slot_checks=setwise))

    private_share = dataclasses.replace(
        second, resident=second.resident + (ResidentSlot(50, 1006, 0),))
    with pytest.raises(CrossRequestAlias, match="without read-only"):
        validate_receipt(_receipt(first, private_share, setwise_slot_checks=setwise))


def test_bounds_duplicate_ids_and_batch_width_are_rejected():
    request = _request("r", 4, range(5, 9), block_start=5)
    other = _request("r2", 4, range(5, 9), block_start=5, slot_base=2000)
    with pytest.raises(PlanLimitExceeded, match="row limit"):
        validate_receipt(_receipt(request, max_query_rows=3))
    with pytest.raises(PlanLimitExceeded, match="group limit"):
        validate_receipt(_receipt(request, other, max_groups=1))
    with pytest.raises(MalformedReceipt, match="Duplicate request id"):
        validate_receipt(_receipt(request, request))
    with pytest.raises(MalformedReceipt, match="LLaDA B=32"):
        MixedQReceipt(requests=(request,), block_size=256)
    with pytest.raises(MalformedReceipt, match="active LLaDA 2.1"):
        validate_receipt(_receipt(
            dataclasses.replace(request, model_id="llada20")))
    assert q_tiers() == (4, 8, 16, 32, 64)
    with pytest.raises(MalformedReceipt, match="LLaDA B=32"):
        q_tiers(256)


def test_bounded_receipt_packs_a_full_256_request_flowblock_window():
    requests = tuple(
        _request(f"r{index}", 64, range(64), block_start=0, slot_base=64 * index,
                 tail_state=TailState.OPEN)
        for index in range(256)
    )
    receipt = _receipt(*requests, setwise_slot_checks=True)
    with pytest.raises(PlanLimitExceeded, match="row limit"):
        build_plan(receipt)
    plan = build_plan(dataclasses.replace(receipt, max_query_rows=256 * 2 * 32))
    assert (len(plan.groups), plan.flat_size) == (512, 16384)


def test_schema_is_frozen_and_normalizes_sequences_to_tuples():
    request = _request("r", 4, range(5, 9), block_start=5)
    assert isinstance(request.query_positions, tuple)
    assert isinstance(request.writes, tuple)
    assert isinstance(request.resident, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.request_id = "other"

    plan = build_plan(_receipt(request))
    assert isinstance(plan.groups, tuple)
    assert isinstance(plan.flat_positions, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.flat_positions = ()


def test_missing_block_resident_is_a_hole_not_padding():
    request = _request(
        "r", 8, range(5, 10), block_start=5, omit={12, 13, 14, 15})
    plan = build_plan(_receipt(request))
    read = plan.groups[0].read
    assert read.end == 37
    assert read.missing_count == 4
    assert read.padding_rows == 0
    assert read.kv_len == len(read.positions)
    assert plan.flat_size == 5
    assert plan.padding_rows == plan.padded_query_rows == 0
