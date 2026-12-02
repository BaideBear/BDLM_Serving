"""Independent geometry review of the packed Gemma fixture.

Every expectation below is derived from the documented fixture contract
(origins, canvas-relative offsets, slot formula, and wave semantics), not from
calling the fixture's helpers a second time.
"""

import pytest

from bdlm_serving.runtime.mixedq_gemma import (
    GEMMA_BLOCK,
    GEMMA_MODEL_ID,
    GemmaMixedQPlan,
)
from bdlm_serving.runtime.mixedq_plan import QLegality, TailState
from tools.mixedq_gemma_packed_fixture import (
    all_tier_fixture,
    five_tier_fixture,
    fixture,
)


A = "a"
B = "b"
ORIGINS = (1500, 700)
ORIGIN = {A: ORIGINS[0], B: ORIGINS[1]}
REQUESTED_Q = {A: 32, B: 64}

WAVE1_OFFSETS = {
    A: tuple(range(0, 64, 2)),
    B: tuple(range(0, 128, 2)),
}
WAVE2_OFFSETS = {
    A: tuple(range(32, 96, 2)),
    B: tuple(range(64, 192, 2)),
}

EPOCH = 1
CANVAS_BASE = sum(ORIGINS)
ENCODER_BASE = {A: 0, B: ORIGINS[0]}
FULL_LAYERS = {5, 11, 17, 23, 29}
SLIDING_WINDOW = 1024
REQUEST_INDEX = {A: 0, B: 1}

FIVE_ORIGINS = (1500, 700, 1100, 300, 900)
FIVE_IDS = ("q32", "q64", "q128", "q256", "q512")
FIVE_Q = (32, 64, 128, 256, 512)
FIVE_LABELS = ("B/8", "B/4", "B/2", "B", "2B")


def _positions(request_id, offsets):
    return tuple(ORIGIN[request_id] + offset for offset in offsets)


def _canvas_slot(request_id, position):
    return (
        CANVAS_BASE
        + 2 * (position - ORIGIN[request_id])
        + REQUEST_INDEX[request_id]
    )


def _encoder_slot(request_id, position):
    return ENCODER_BASE[request_id] + position


def _five_canvas_slot(request_index, position):
    return (
        sum(FIVE_ORIGINS)
        + len(FIVE_ORIGINS) * (position - FIVE_ORIGINS[request_index])
        + request_index
    )


def _five_encoder_base(request_index):
    return sum(FIVE_ORIGINS[:request_index])


def _five_positions(request_index):
    origin = FIVE_ORIGINS[request_index]
    return tuple(range(origin, origin + FIVE_Q[request_index]))


def _complement(origin, visible):
    visible = set(visible)
    return tuple(
        position
        for position in range(origin, origin + GEMMA_BLOCK)
        if position not in visible
    )


def _request(plan, request_id):
    matches = [row for row in plan.requests if row.request_id == request_id]
    assert len(matches) == 1
    return matches[0]


def _receipt_request(plan, request_id):
    matches = [
        row for row in plan.receipt.requests if row.request_id == request_id
    ]
    assert len(matches) == 1
    return matches[0]


def _group(plan, request_id):
    matches = [group for group in plan.groups if group.request_id == request_id]
    assert len(matches) == 1
    return matches[0]


def _write_slot_map(plan):
    return {
        (request_id, position): slot
        for request_id, position, slot in zip(
            plan.writes.request_ids,
            plan.writes.positions,
            plan.writes.slots,
        )
    }


def _expected_encoder_start(request_id, layer_index):
    if layer_index in FULL_LAYERS:
        return 0
    return max(0, ORIGIN[request_id] - (SLIDING_WINDOW - 1))


def test_fixture_interface_returns_two_sparse_plans_with_expected_tiers():
    plans = fixture(ORIGINS)

    assert isinstance(plans, tuple)
    assert len(plans) == 2
    assert all(isinstance(plan, GemmaMixedQPlan) for plan in plans)

    for plan in plans:
        assert plan.mode == "sparse"
        assert plan.request_count == 2
        assert plan.padding_rows == plan.padded_query_rows == 0
        assert [row.request_id for row in plan.requests] == [A, B]
        assert [row.model_id for row in plan.requests] == [
            GEMMA_MODEL_ID, GEMMA_MODEL_ID
        ]
        assert [row.requested_q for row in plan.requests] == [32, 64]
        assert [row.actual_q for row in plan.requests] == [32, 64]
        assert [row.head_q for row in plan.requests] == [32, 64]
        assert [row.tail_q for row in plan.requests] == [0, 0]
        assert [row.encoder_kv_len for row in plan.requests] == [1500, 700]
        assert [check.tier for check in plan.checks] == ["B/8", "B/4"]
        assert all(check.legality is QLegality.LEGAL for check in plan.checks)
        assert [receipt.tail_state for receipt in plan.receipt.requests] == [
            TailState.CLOSED, TailState.CLOSED
        ]


def test_wave1_packing_projection_and_interleaved_physical_slots():
    wave1, _ = fixture(ORIGINS)

    expected_flat = _positions(B, WAVE1_OFFSETS[B]) + _positions(
        A, WAVE1_OFFSETS[A]
    )
    assert wave1.flat_positions == expected_flat
    assert wave1.flat_request_ids == (B,) * 64 + (A,) * 32
    assert wave1.flat_group_indices == (0,) * 64 + (1,) * 32
    assert wave1.group_qlens == (64, 32)
    assert wave1.qo_indptr == (0, 64, 96)
    assert wave1.request_qo_indptr == (0, 32, 96)

    assert [group.request_id for group in wave1.groups] == [B, A]
    assert [group.base_index for group in wave1.groups] == [1, 0]
    assert [group.index for group in wave1.groups] == [0, 1]
    assert [
        (group.flat_start, group.flat_end) for group in wave1.groups
    ] == [(0, 64), (64, 96)]

    # Request order is a,b while packed order is b,a.
    assert wave1.request_order_to_flat == tuple(range(64, 96)) + tuple(range(64))
    assert wave1.flat_to_request_order == tuple(range(32, 96)) + tuple(
        range(32)
    )
    assert wave1.restore_request_order(wave1.flat_positions) == (
        _positions(A, WAVE1_OFFSETS[A]) + _positions(B, WAVE1_OFFSETS[B])
    )
    assert (
        wave1.restore_request_order(range(wave1.flat_size))
        == wave1.request_order_to_flat
    )

    assert wave1.writes.positions == expected_flat
    assert wave1.writes.request_ids == (B,) * 64 + (A,) * 32
    assert wave1.writes.rows == tuple(range(96))
    assert wave1.writes.epochs == (EPOCH,) * 96
    expected_slots = tuple(
        _canvas_slot(request_id, position)
        for request_id, position in zip(
            wave1.writes.request_ids, wave1.writes.positions
        )
    )
    assert wave1.writes.slots == expected_slots
    assert len(set(expected_slots)) == 96
    encoder_slots = {
        row.slot
        for request in wave1.receipt.requests
        for row in request.resident
    }
    assert encoder_slots == set(range(sum(ORIGINS)))
    assert max(encoder_slots) + 1 == sum(ORIGINS)
    assert min(wave1.writes.slots) == sum(ORIGINS)
    assert max(wave1.writes.slots) < sum(ORIGINS) + 2 * GEMMA_BLOCK

    # Request a owns even physical slots and b owns odd slots.  At each
    # shared relative offset the b address is adjacent to the a address, so
    # the first 64 physical addresses alternate a, b, a, b, ...
    a_slots = [
        _canvas_slot(A, position) for position in _positions(A, WAVE1_OFFSETS[A])
    ]
    b_slots = [
        _canvas_slot(B, position) for position in _positions(B, WAVE1_OFFSETS[B])
    ]
    assert all(slot % 2 == 0 for slot in a_slots)
    assert all(slot % 2 == 1 for slot in b_slots)
    assert all(
        b_slots[index] == a_slots[index] + 1
        for index in range(len(a_slots))
    )
    merged_owners = [
        request_id
        for _, request_id in sorted(
            [(slot, A) for slot in a_slots] + [(slot, B) for slot in b_slots]
        )
    ]
    assert merged_owners[:64] == [A, B] * 32


def test_wave1_sparse_visibility_u_holes_and_per_layer_encoder_windows():
    wave1, _ = fixture(ORIGINS)

    for request_id in (A, B):
        selected = _positions(request_id, WAVE1_OFFSETS[request_id])
        group = _group(wave1, request_id)
        assert group.kind == "head"
        assert group.bidirectional is True
        assert group.canvas_positions == selected
        assert group.write_positions == selected
        assert group.own_write_positions == selected
        assert group.resident_positions == ()
        assert group.dirty_positions == ()
        assert group.uninitialized_positions == _complement(
            ORIGIN[request_id], selected
        )
        assert len(group.uninitialized_positions) == (
            224 if request_id == A else 192
        )
        assert len(group.layer_reads) == 30

        for layer in group.layer_reads:
            start = _expected_encoder_start(request_id, layer.layer_index)
            assert layer.layer_type == (
                "full_attention"
                if layer.layer_index in FULL_LAYERS
                else "sliding_attention"
            )
            assert layer.encoder_positions == tuple(
                range(start, ORIGIN[request_id])
            )
            assert layer.encoder_slots == tuple(
                _encoder_slot(request_id, position)
                for position in range(start, ORIGIN[request_id])
            )
            assert layer.canvas_positions == group.canvas_positions
            assert layer.canvas_slots == tuple(
                _canvas_slot(request_id, position)
                for position in group.canvas_positions
            )
            assert layer.write_positions == selected
            assert layer.own_write_positions == selected
            assert layer.resident_positions == ()
            assert layer.dirty_positions == ()
            assert layer.uninitialized_positions == group.uninitialized_positions
            assert layer.query_positions == selected
            assert layer.block_causal is True
            assert layer.same_block_bidirectional is True
            assert layer.canvas_non_causal is True

        request = _request(wave1, request_id)
        assert request.write_rows == REQUESTED_Q[request_id]
        assert request.resident_rows == 0
        assert request.visible_canvas_rows == REQUESTED_Q[request_id]
        assert request.uninitialized_rows == (
            GEMMA_BLOCK - REQUESTED_Q[request_id]
        )
        assert request.dirty_rows == 0

    assert wave1.actual_q == 96
    assert wave1.write_rows == 96
    assert wave1.visible_canvas_rows == 96
    assert wave1.uninitialized_canvas_rows == 416
    assert wave1.dirty_rows == 0
    assert wave1.group_count == 2


def test_wave2_retains_unselected_kv_refreshes_dirty_rows_and_writes_fresh_rows():
    wave1, wave2 = fixture(ORIGINS)
    wave1_slots = _write_slot_map(wave1)
    wave2_slots = _write_slot_map(wave2)

    for request_id in (A, B):
        first = set(_positions(request_id, WAVE1_OFFSETS[request_id]))
        second = set(_positions(request_id, WAVE2_OFFSETS[request_id]))
        retained = first - second
        refreshed = first & second
        fresh = second - first

        expected_counts = (16, 16, 16) if request_id == A else (32, 32, 32)
        assert (len(retained), len(refreshed), len(fresh)) == expected_counts
        assert retained and refreshed and fresh
        assert second == refreshed | fresh
        assert first == retained | refreshed
        assert first != second and first & second

        wave1_group = _group(wave1, request_id)
        assert fresh <= set(wave1_group.uninitialized_positions)
        assert not ((retained | refreshed) & set(
            wave1_group.uninitialized_positions
        ))

        group = _group(wave2, request_id)
        assert group.kind == "head"
        assert group.write_positions == tuple(sorted(second))
        assert group.own_write_positions == tuple(sorted(second))
        assert group.resident_positions == tuple(sorted(retained))
        assert group.dirty_positions == tuple(sorted(refreshed))
        assert group.canvas_positions == tuple(sorted(second | retained))
        assert not (set(group.write_positions) & set(group.resident_positions))
        assert group.uninitialized_positions == _complement(
            ORIGIN[request_id], second | retained
        )
        assert not ((retained | fresh) & set(group.uninitialized_positions))

        request = _request(wave2, request_id)
        assert request.write_rows == len(second)
        assert request.resident_rows == len(retained)
        assert request.visible_canvas_rows == len(second | retained)
        assert request.uninitialized_rows == (
            GEMMA_BLOCK - len(second | retained)
        )
        assert request.dirty_rows == len(refreshed)

        # The receipt must carry every wave-1 write as a writable,
        # same-epoch resident.  Retained rows stay clean; refreshed rows are
        # dirty and therefore must also appear in this wave's writes.
        residents = {
            row.position: row
            for row in _receipt_request(wave2, request_id).resident
            if row.position >= ORIGIN[request_id]
        }
        assert set(residents) == retained | refreshed
        for position in retained | refreshed:
            assert residents[position].slot == wave1_slots[
                (request_id, position)
            ]
            assert residents[position].epoch == EPOCH
            assert residents[position].read_only is False
        assert all(residents[position].dirty is False for position in retained)
        assert all(residents[position].dirty is True for position in refreshed)
        assert not (fresh & set(residents))

        # Physical addresses are stable for retained/refreshed rows and new
        # for fresh rows.
        for position in second:
            assert wave2_slots[(request_id, position)] == _canvas_slot(
                request_id, position
            )
            if position in refreshed:
                assert wave2_slots[(request_id, position)] == wave1_slots[
                    (request_id, position)
                ]
            else:
                assert (request_id, position) not in wave1_slots

        for layer in group.layer_reads:
            start = _expected_encoder_start(request_id, layer.layer_index)
            assert layer.encoder_positions == tuple(
                range(start, ORIGIN[request_id])
            )
            assert layer.canvas_positions == group.canvas_positions
            assert layer.write_positions == group.write_positions
            assert layer.own_write_positions == group.own_write_positions
            assert layer.resident_positions == tuple(sorted(retained))
            assert layer.dirty_positions == tuple(sorted(refreshed))
            assert set(retained) <= set(layer.canvas_positions)
            assert not (set(retained) & set(layer.write_positions))
            assert layer.uninitialized_positions == group.uninitialized_positions
            assert layer.query_positions == tuple(sorted(second))

    assert wave2.actual_q == 96
    assert wave2.write_rows == 96
    assert wave2.visible_canvas_rows == 144
    assert wave2.uninitialized_canvas_rows == 368
    assert wave2.dirty_rows == 48
    assert wave2.group_count == 2


def test_wave2_projection_uses_packed_a_then_b_without_retaining_wave1_order():
    wave1, wave2 = fixture(ORIGINS)

    expected_flat = _positions(A, WAVE2_OFFSETS[A]) + _positions(
        B, WAVE2_OFFSETS[B]
    )
    assert wave2.flat_positions == expected_flat
    assert wave2.flat_request_ids == (A,) * 32 + (B,) * 64
    assert wave2.flat_group_indices == (0,) * 32 + (1,) * 64
    assert wave2.group_qlens == (32, 64)
    assert wave2.qo_indptr == (0, 32, 96)
    assert wave2.request_qo_indptr == (0, 32, 96)

    assert [group.request_id for group in wave2.groups] == [A, B]
    assert [group.base_index for group in wave2.groups] == [0, 1]
    assert [group.index for group in wave2.groups] == [0, 1]

    assert wave2.request_order_to_flat == tuple(range(96))
    assert wave2.flat_to_request_order == tuple(range(96))
    assert wave2.restore_request_order(wave2.flat_positions) == expected_flat
    assert wave1.request_order_to_flat != wave2.request_order_to_flat

    assert wave2.writes.positions == expected_flat
    assert wave2.writes.request_ids == (A,) * 32 + (B,) * 64
    assert wave2.writes.rows == tuple(range(96))
    assert wave2.writes.epochs == (EPOCH,) * 96
    assert min(wave2.writes.slots) >= sum(ORIGINS)
    assert max(wave2.writes.slots) < sum(ORIGINS) + 2 * GEMMA_BLOCK


def test_projection_round_trip_is_consistent_for_both_waves():
    for plan in fixture(ORIGINS):
        request_order = [
            (request.request_id, position)
            for request in plan.receipt.requests
            for position in request.query_positions
        ]
        assert len(request_order) == plan.flat_size
        assert plan.restore_request_order(plan.flat_positions) == tuple(
            position for _, position in request_order
        )
        assert (
            plan.restore_request_order(range(plan.flat_size))
            == plan.request_order_to_flat
        )
        assert sorted(plan.request_order_to_flat) == list(range(plan.flat_size))
        assert sorted(plan.flat_to_request_order) == list(range(plan.flat_size))

        for flat, (request_id, position) in enumerate(
            zip(plan.flat_request_ids, plan.flat_positions)
        ):
            request_index = plan.flat_to_request_order[flat]
            assert request_order[request_index] == (request_id, position)

        for request_index, flat in enumerate(plan.request_order_to_flat):
            request_id, position = request_order[request_index]
            assert plan.flat_request_ids[flat] == request_id
            assert plan.flat_positions[flat] == position

        for group in plan.groups:
            width = group.flat_end - group.flat_start
            assert width == group.actual_q == len(group.query_positions)
            assert plan.flat_positions[group.flat_start:group.flat_end] == (
                group.query_positions
            )
            assert plan.flat_request_ids[group.flat_start:group.flat_end] == (
                group.request_id,
            ) * width
            assert plan.flat_group_indices[group.flat_start:group.flat_end] == (
                group.index,
            ) * width


def test_five_tier_fixture_is_a_legal_q512_head_tail_plan():
    origin = 1500
    plan = five_tier_fixture(origin=origin)
    request = plan.requests[0]
    receipt = plan.receipt.requests[0]

    assert plan.mode == "sparse"
    assert plan.request_count == 1
    assert request.request_id == "q512"
    assert request.requested_q == 512
    assert request.actual_q == 512
    assert request.head_q == 256
    assert request.tail_q == 256
    assert request.q.tier == "2B"
    assert request.q.legality is QLegality.LEGAL
    assert "block-causal" in request.q.reason
    assert request.required_next_op == "decoder_forward"
    assert request.sampler_eligible is True

    assert receipt.tail_state is TailState.OPEN
    assert receipt.tail_end == origin + 512
    assert receipt.block_start == origin
    assert receipt.head_end == origin + 256
    assert receipt.canvas_end == origin + 512
    assert receipt.write_mode == "sparse"
    assert len(receipt.canvas_positions) == 512

    assert plan.flat_size == 512
    assert plan.group_qlens == (256, 256)
    assert plan.group_count == 2
    assert plan.qo_indptr == (0, 256, 512)
    assert plan.request_qo_indptr == (0, 512)
    assert plan.request_order_to_flat == tuple(range(512))
    assert plan.flat_to_request_order == tuple(range(512))
    assert plan.restore_request_order(plan.flat_positions) == tuple(
        range(origin, origin + 512)
    )

    assert plan.flat_positions == tuple(range(origin, origin + 512))
    assert plan.flat_request_ids == ("q512",) * 512
    assert plan.flat_group_indices == (0,) * 256 + (1,) * 256
    assert plan.writes.positions == tuple(range(origin, origin + 512))
    assert plan.writes.request_ids == ("q512",) * 512
    assert plan.writes.rows == tuple(range(512))
    assert plan.writes.epochs == (EPOCH,) * 512
    # One request: encoder slots are 0 .. origin-1 and canvas slots start at
    # origin with one slot per canvas offset.
    assert {row.slot for row in receipt.resident} == set(range(origin))
    assert max(row.slot for row in receipt.resident) + 1 == min(
        plan.writes.slots
    )
    assert plan.writes.slots == tuple(range(origin, origin + 512))
    assert len(set(plan.writes.slots)) == 512
    assert min(plan.writes.slots) == origin
    assert max(plan.writes.slots) == origin + 511

    head, tail = plan.groups
    head_block = set(range(origin, origin + 256))
    tail_block = set(range(origin + 256, origin + 512))
    assert (head.kind, tail.kind) == ("head", "tail")
    assert (head.request_id, tail.request_id) == ("q512", "q512")
    assert (head.flat_start, head.flat_end) == (0, 256)
    assert (tail.flat_start, tail.flat_end) == (256, 512)

    assert set(head.canvas_positions) == head_block
    assert set(head.write_positions) == head_block
    assert set(head.own_write_positions) == head_block
    assert set(tail.canvas_positions) == head_block | tail_block
    assert set(tail.write_positions) == head_block | tail_block
    assert set(tail.own_write_positions) == tail_block
    assert not set(head.canvas_positions) & tail_block
    assert head.resident_positions == tail.resident_positions == ()
    assert head.uninitialized_positions == tail.uninitialized_positions == ()

    for group in (head, tail):
        for layer in group.layer_reads:
            start = (
                0
                if layer.layer_index in FULL_LAYERS
                else max(0, origin - (SLIDING_WINDOW - 1))
            )
            assert layer.encoder_positions == tuple(range(start, origin))
            assert layer.encoder_slots == tuple(range(start, origin))
            assert layer.canvas_positions == group.canvas_positions
            assert layer.write_positions == group.write_positions
            assert layer.own_write_positions == group.own_write_positions
            assert layer.resident_positions == ()
            assert layer.dirty_positions == ()
            assert layer.uninitialized_positions == ()
            assert layer.query_positions == group.query_positions
            assert layer.block_causal is True
            assert layer.same_block_bidirectional is True
            assert layer.canvas_non_causal is True

    assert plan.actual_q == 512
    assert plan.write_rows == 512
    assert plan.visible_canvas_rows == 512
    assert plan.uninitialized_canvas_rows == 0
    assert plan.dirty_rows == 0
    assert request.write_rows == 512
    assert request.resident_rows == 0
    assert request.visible_canvas_rows == 512
    assert request.uninitialized_rows == 0


def test_all_tier_fixture_has_five_requests_and_compact_disjoint_slots():
    plan = all_tier_fixture(FIVE_ORIGINS)

    assert isinstance(plan, GemmaMixedQPlan)
    assert plan.mode == "sparse"
    assert plan.request_count == 5
    assert plan.group_count == 6
    assert [row.request_id for row in plan.requests] == list(FIVE_IDS)
    assert [row.requested_q for row in plan.requests] == list(FIVE_Q)
    assert [row.actual_q for row in plan.requests] == list(FIVE_Q)
    assert [row.head_q for row in plan.requests] == [32, 64, 128, 256, 256]
    assert [row.tail_q for row in plan.requests] == [0, 0, 0, 0, 256]
    assert [check.tier for check in plan.checks] == list(FIVE_LABELS)
    assert all(check.legality is QLegality.LEGAL for check in plan.checks)
    assert [receipt.tail_state for receipt in plan.receipt.requests] == (
        [TailState.CLOSED] * 4 + [TailState.OPEN]
    )
    assert plan.receipt.requests[-1].tail_end == FIVE_ORIGINS[-1] + 512

    assert plan.actual_q == 992
    assert plan.write_rows == 992
    assert plan.visible_canvas_rows == 992
    assert plan.uninitialized_canvas_rows == 544
    assert plan.dirty_rows == 0
    assert plan.group_qlens == (32, 64, 128, 256, 256, 256)
    assert plan.qo_indptr == (0, 32, 96, 224, 480, 736, 992)
    assert plan.request_qo_indptr == (0, 32, 96, 224, 480, 992)

    expected_flat = tuple(
        position
        for request_index in range(5)
        for position in _five_positions(request_index)
    )
    assert plan.flat_positions == expected_flat
    assert plan.flat_request_ids == tuple(
        request_id
        for request_id, requested_q in zip(FIVE_IDS, FIVE_Q)
        for _ in range(requested_q)
    )
    assert plan.flat_group_indices == (
        (0,) * 32
        + (1,) * 64
        + (2,) * 128
        + (3,) * 256
        + (4,) * 256
        + (5,) * 256
    )
    assert plan.request_order_to_flat == tuple(range(992))
    assert plan.flat_to_request_order == tuple(range(992))
    assert plan.restore_request_order(plan.flat_positions) == expected_flat

    assert plan.writes.positions == expected_flat
    assert plan.writes.request_ids == tuple(
        request_id
        for request_id, requested_q in zip(FIVE_IDS, FIVE_Q)
        for _ in range(requested_q)
    )
    assert plan.writes.rows == tuple(range(992))
    assert plan.writes.epochs == (EPOCH,) * 992

    # Encoder-prefix slots are disjoint, compact, and cover 0..sum-1.
    encoder_slots = set()
    for request_index, receipt in enumerate(plan.receipt.requests):
        base = _five_encoder_base(request_index)
        expected = set(range(base, base + FIVE_ORIGINS[request_index]))
        actual = {row.slot for row in receipt.resident}
        assert actual == expected
        assert all(row.read_only and row.epoch == EPOCH for row in receipt.resident)
        assert not (encoder_slots & actual)
        encoder_slots |= actual
    assert encoder_slots == set(range(sum(FIVE_ORIGINS)))
    assert max(encoder_slots) == sum(FIVE_ORIGINS) - 1

    # Canvas slots start after the encoder region and interleave all five
    # requests; every address is small enough for a compact test slab.
    canvas_base = sum(FIVE_ORIGINS)
    expected_slots = tuple(
        _five_canvas_slot(request_index, position)
        for request_index in range(5)
        for position in _five_positions(request_index)
    )
    assert plan.writes.slots == expected_slots
    assert len(set(expected_slots)) == 992
    assert min(plan.writes.slots) == canvas_base
    assert max(plan.writes.slots) == canvas_base + 5 * 511 + 4
    assert max(plan.writes.slots) < canvas_base + 5 * 512
    assert max(plan.writes.slots) < 8000
    assert not (encoder_slots & set(plan.writes.slots))

    first_five = sorted(zip(plan.writes.slots, plan.writes.request_ids))[:5]
    assert [request_id for _, request_id in first_five] == list(FIVE_IDS)

    for request_index, request_id in enumerate(FIVE_IDS):
        groups = [
            group for group in plan.groups if group.request_id == request_id
        ]
        if request_index < 4:
            assert len(groups) == 1
            group = groups[0]
            selected = _five_positions(request_index)
            assert group.kind == "head"
            assert group.query_positions == selected
            assert group.canvas_positions == selected
            assert group.write_positions == selected
            assert group.own_write_positions == selected
            assert group.resident_positions == ()
            assert group.dirty_positions == ()
            assert group.uninitialized_positions == _complement(
                FIVE_ORIGINS[request_index], selected
            )
            assert len(group.uninitialized_positions) == (
                GEMMA_BLOCK - FIVE_Q[request_index]
            )
            row = plan.requests[request_index]
            assert row.visible_canvas_rows == FIVE_Q[request_index]
            assert row.uninitialized_rows == GEMMA_BLOCK - FIVE_Q[request_index]
            assert row.resident_rows == 0
            assert row.dirty_rows == 0
        else:
            assert len(groups) == 2
            head, tail = groups
            origin = FIVE_ORIGINS[request_index]
            head_block = set(range(origin, origin + 256))
            tail_block = set(range(origin + 256, origin + 512))
            assert (head.kind, tail.kind) == ("head", "tail")
            assert set(head.query_positions) == head_block
            assert set(tail.query_positions) == tail_block
            assert set(head.canvas_positions) == head_block
            assert set(head.write_positions) == head_block
            assert set(head.own_write_positions) == head_block
            assert set(tail.canvas_positions) == head_block | tail_block
            assert set(tail.write_positions) == head_block | tail_block
            assert set(tail.own_write_positions) == tail_block
            assert not (set(head.canvas_positions) & tail_block)
            assert head.uninitialized_positions == tail.uninitialized_positions == ()
            row = plan.requests[request_index]
            assert row.visible_canvas_rows == 512
            assert row.uninitialized_rows == 0
            assert row.resident_rows == 0
            assert row.dirty_rows == 0

        for group in groups:
            origin = FIVE_ORIGINS[request_index]
            encoder_base = _five_encoder_base(request_index)
            for layer in group.layer_reads:
                start = (
                    0
                    if layer.layer_index in FULL_LAYERS
                    else max(0, origin - (SLIDING_WINDOW - 1))
                )
                assert layer.encoder_positions == tuple(range(start, origin))
                assert layer.encoder_slots == tuple(
                    range(encoder_base + start, encoder_base + origin)
                )
                assert layer.canvas_positions == group.canvas_positions
                assert layer.write_positions == group.write_positions
                assert layer.own_write_positions == group.own_write_positions
                assert layer.resident_positions == ()
                assert layer.dirty_positions == ()
                assert layer.uninitialized_positions == (
                    group.uninitialized_positions
                )
                assert layer.query_positions == group.query_positions


@pytest.mark.parametrize(
    "origins",
    [
        (1, 2, 3, 4),
        (1, 2, 3, 4, 5, 6),
        (-1, 2, 3, 4, 5),
        (1, 2, 3, 4, "5"),
        "1,2,3,4,5",
    ],
)
def test_all_tier_fixture_rejects_an_invalid_origin_interface(origins):
    with pytest.raises(ValueError):
        all_tier_fixture(origins)


@pytest.mark.parametrize(
    "origins",
    [
        (1500,),
        (1500, 700, 300),
        (1500, 1500),
        (-1, 700),
        (1500, "700"),
        "1500,700",
    ],
)
def test_fixture_rejects_an_invalid_origin_interface(origins):
    with pytest.raises(ValueError):
        fixture(origins)
