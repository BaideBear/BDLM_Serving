"""Deterministic CPU fixture for DiffusionGemma packed request projection.

This module only builds receipts with the existing
:class:`bdlm_serving.runtime.mixedq_gemma.GemmaRequestReceipt` and projects
them with the existing ``build_plan``.  It does not import a CUDA backend,
read a checkpoint, allocate GPU memory, or execute a model forward.

Public interface
----------------
``fixture(origins)``
    ``origins`` is a two-item sequence ``(origin_a, origin_b)`` of distinct,
    non-negative absolute canvas starts.  Each origin is also that request's
    persistent encoder-prefix length.  The return value is the tuple
    ``(wave1, wave2)`` of ``GemmaMixedQPlan`` objects.

    Request order is always ``("a", "b")``.  Request ``a`` requests 32 rows
    (tier B/8); request ``b`` requests 64 rows (tier B/4).  Both waves are
    sparse, so each request's writes are exactly its selected Q rows.

    Canvas-relative selections are::

        wave1  a: 0, 2, ..., 62        b: 0, 2, ..., 126
        wave2  a: 32, 34, ..., 94      b: 64, 66, ..., 190

    Thus wave 2 partitions each request's rows into equal-size retained,
    refreshed, and fresh sets:

    * retained: written in wave 1, not selected in wave 2, supplied as clean
      same-epoch canvas residents so their prior K/V stays visible;
    * refreshed: selected in both waves, supplied as dirty residents and
      rewritten in wave 2 (the dirty-write debt is paid in the same forward);
    * fresh: selected only in wave 2, absent from wave 1 and newly written.

    Packing is deliberately adversarial.  ``build_plan`` permutes whole
    head/tail groups, not individual rows, so the two request blocks are
    packed in opposite group order across waves: wave 1 uses ``(b, a)`` and
    wave 2 uses ``(a, b)``.  Physical addresses are compact.  Let
    ``S = sum(origins)`` and ``S_i = sum(origins[:i])``.  Encoder-prefix slots
    are the disjoint low ranges ``S_i .. S_i + origin_i - 1``, covering
    exactly ``0 .. S - 1``.  Canvas slots start at ``S`` and interleave the
    two requests::

        slot = S + len(origins) * (position - origin_i) + i

    with ``request_index`` 0 for ``a`` and 1 for ``b``.  No address uses a
    large base, so a small test slab is enough.  Both waves use
    ``kv_epoch == 1``; a same-epoch resident is what makes wave-1 KV
    retention observable in wave 2.

``five_tier_fixture(origin=1500, request_id="q512")``
    A separate one-request fixture for the fifth registered tier, Q=512
    (tier ``2B``).  The tail is legally signalled as open
    (``tail_end == origin + 512``), all 512 canvas rows are selected and
    written, and the plan has two groups: 256 head rows followed by 256 tail
    rows.  The tail group sees the head block; the head group does not see
    the tail block.  Its compact slots are encoder ``0 .. origin - 1`` and
    canvas ``origin .. origin + 511``.

``all_tier_fixture(origins)``
    One five-request, all-tier physical-forward plan from five non-negative
    origins.  Requests are ordered Q=32, 64, 128, 256, 512 (tiers ``B/8``
    through ``2B``) with requests ``q32`` ... ``q512``.  The Q512 request has
    an open tail and two groups; the others have closed tails and one head
    group.  Each request selects the prefix ``0 .. Q-1`` of its canvas.

    With ``S = sum(origins)``, encoder-prefix slots are the same compact
    disjoint ranges ``0 .. S - 1``.  Canvas slots start at ``S`` and
    interleave all five requests::

        slot = S + 5 * (position - origin_i) + i

    The largest address is below ``S + 5 * 512``; there are no million-range
    bases or TB-sized slab requirements.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from bdlm_serving.runtime.mixedq_gemma import (
    GEMMA_BLOCK,
    GemmaMixedQPlan,
    GemmaReceipt,
    GemmaRequestReceipt,
    build_plan,
)
from bdlm_serving.runtime.mixedq_plan import ResidentSlot, TailState, WriteSlot


__all__ = [
    "ALL_TIER_Q",
    "DEFAULT_ORIGINS",
    "all_tier_fixture",
    "fixture",
    "five_tier_fixture",
]


DEFAULT_ORIGINS = (1500, 700)
REQUEST_IDS = ("a", "b")
REQUESTED_Q = (32, 64)
EPOCH = 1

ALL_TIER_Q = (32, 64, 128, 256, 512)

# Documented selection contract; see the module docstring.
WAVE1_OFFSETS = (
    tuple(range(0, 64, 2)),
    tuple(range(0, 128, 2)),
)
WAVE2_OFFSETS = (
    tuple(range(32, 96, 2)),
    tuple(range(64, 192, 2)),
)


def fixture(origins: Sequence[int]) -> Tuple[GemmaMixedQPlan, GemmaMixedQPlan]:
    """Return ``(wave1, wave2)`` plans for the documented two-request fixture.

    ``origins`` must contain exactly two distinct non-negative ints.  The
    returned plans are sparse-mode packed plans with request order ``a, b``,
    request tiers 32 and 64, wave-1 group order ``(b, a)`` and wave-2 group
    order ``(a, b)``.  Wave 2 retains wave-1 rows that it does not select,
    refreshes its dirty overlap, and writes the fresh remainder.
    """

    origin_a, origin_b = _two_origins(origins)
    origins_tuple = (origin_a, origin_b)

    wave1_receipt = _wave_receipts(origins_tuple, WAVE1_OFFSETS, previous=None)
    wave1 = build_plan(wave1_receipt, group_order=(1, 0))

    previous_slots = _write_slots(wave1_receipt)
    wave2_receipt = _wave_receipts(
        origins_tuple, WAVE2_OFFSETS, previous=previous_slots
    )
    wave2 = build_plan(wave2_receipt, group_order=(0, 1))
    return wave1, wave2


def five_tier_fixture(
    origin: int = 1500,
    *,
    request_id: str = "q512",
) -> GemmaMixedQPlan:
    """Return one legal Q=512 (tier ``2B``) sparse plan with two groups.

    ``origin`` is both the encoder-prefix length and the absolute canvas
    start.  The tail is explicitly open, so the Q check is legal rather than
    unknown or illegal.  All 512 head/tail canvas rows are selected and
    written; there are no residents, holes, or dirty rows in this fixture.
    """

    if type(origin) is not int or origin < 0:
        raise ValueError("origin must be a non-negative int")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("request_id must be a non-empty string")

    head_end = origin + GEMMA_BLOCK
    tail_end = head_end + GEMMA_BLOCK
    positions = tuple(range(origin, tail_end))
    writes = tuple(
        WriteSlot(position, _canvas_slot((origin,), 0, position))
        for position in positions
    )
    resident = _encoder_residents((origin,), 0, origin)
    request = GemmaRequestReceipt(
        request_id=request_id,
        requested_q=2 * GEMMA_BLOCK,
        query_positions=positions,
        block_start=origin,
        head_end=head_end,
        prefix_end=origin,
        kv_epoch=EPOCH,
        writes=writes,
        resident=resident,
        tail_state=TailState.OPEN,
        tail_end=tail_end,
    )
    return build_plan(GemmaReceipt(requests=(request,)))


def all_tier_fixture(origins: Sequence[int]) -> GemmaMixedQPlan:
    """Return one five-request all-tier physical-forward plan.

    ``origins`` must contain exactly five non-negative ints.  Requests are
    ``q32``, ``q64``, ``q128``, ``q256`` and ``q512`` in that order, with the
    first four heads closed and ``q512`` legally tail-open.  Each request
    selects the prefix of its canvas: offsets ``0 .. Q - 1``.

    Encoder-prefix slots are the disjoint compact ranges
    ``sum(origins[:i]) .. sum(origins[:i + 1]) - 1``, covering exactly
    ``0 .. sum(origins) - 1``.  Canvas slots start at ``sum(origins)`` and
    interleave the five requests:

    ``sum(origins) + 5 * (position - origins[i]) + i``.

    The returned plan is sparse mode with no dense-reference or padding rows.
    """

    values = _five_origins(origins)
    requests = []
    for request_index, (origin, requested_q) in enumerate(
        zip(values, ALL_TIER_Q)
    ):
        tail_open = requested_q == 2 * GEMMA_BLOCK
        head_end = origin + GEMMA_BLOCK
        tail_end = head_end + GEMMA_BLOCK if tail_open else None
        positions = tuple(range(origin, origin + requested_q))
        writes = tuple(
            WriteSlot(
                position,
                _canvas_slot(values, request_index, position),
            )
            for position in positions
        )
        requests.append(
            GemmaRequestReceipt(
                request_id=f"q{requested_q}",
                requested_q=requested_q,
                query_positions=positions,
                block_start=origin,
                head_end=head_end,
                prefix_end=origin,
                kv_epoch=EPOCH,
                writes=writes,
                resident=_encoder_residents(values, request_index, origin),
                tail_state=TailState.OPEN if tail_open else TailState.CLOSED,
                tail_end=tail_end,
            )
        )
    return build_plan(GemmaReceipt(requests=tuple(requests)))


def _two_origins(origins: Sequence[int]) -> Tuple[int, int]:
    if isinstance(origins, (str, bytes)):
        raise ValueError("origins must be a two-item sequence of ints")
    try:
        values = tuple(origins)
    except TypeError as exc:
        raise ValueError("origins must be a two-item sequence of ints") from exc
    if len(values) != 2:
        raise ValueError("origins must contain exactly two values")
    for value in values:
        if type(value) is not int or value < 0:
            raise ValueError("each origin must be a non-negative int")
    if values[0] == values[1]:
        raise ValueError("origins must differ so prompt lengths differ")
    return values


def _five_origins(origins: Sequence[int]) -> Tuple[int, int, int, int, int]:
    if isinstance(origins, (str, bytes)):
        raise ValueError("origins must be a five-item sequence of ints")
    try:
        values = tuple(origins)
    except TypeError as exc:
        raise ValueError("origins must be a five-item sequence of ints") from exc
    if len(values) != len(ALL_TIER_Q):
        raise ValueError("origins must contain exactly five values")
    for value in values:
        if type(value) is not int or value < 0:
            raise ValueError("each origin must be a non-negative int")
    return values


def _canvas_slot(
    origins: Tuple[int, ...],
    request_index: int,
    position: int,
) -> int:
    return (
        sum(origins)
        + len(origins) * (position - origins[request_index])
        + request_index
    )


def _encoder_slot(
    origins: Tuple[int, ...],
    request_index: int,
    position: int,
) -> int:
    return sum(origins[:request_index]) + position


def _encoder_residents(
    origins: Tuple[int, ...],
    request_index: int,
    origin: int,
) -> Tuple[ResidentSlot, ...]:
    return tuple(
        ResidentSlot(
            position=position,
            slot=_encoder_slot(origins, request_index, position),
            epoch=EPOCH,
            read_only=True,
        )
        for position in range(origin)
    )


def _wave_receipts(
    origins: Tuple[int, int],
    offsets: Tuple[Tuple[int, ...], Tuple[int, ...]],
    *,
    previous: dict[tuple[str, int], int] | None,
) -> GemmaReceipt:
    requests = []
    for request_index, (request_id, origin, requested_q, request_offsets) in enumerate(
        zip(REQUEST_IDS, origins, REQUESTED_Q, offsets)
    ):
        positions = tuple(origin + offset for offset in request_offsets)
        writes = tuple(
            WriteSlot(
                position,
                _canvas_slot(origins, request_index, position),
            )
            for position in positions
        )
        resident = list(_encoder_residents(origins, request_index, origin))
        if previous is not None:
            selected = set(positions)
            for position in sorted(
                p for (rid, p) in previous if rid == request_id
            ):
                resident.append(
                    ResidentSlot(
                        position=position,
                        slot=previous[(request_id, position)],
                        epoch=EPOCH,
                        dirty=position in selected,
                        read_only=False,
                    )
                )
        requests.append(
            GemmaRequestReceipt(
                request_id=request_id,
                requested_q=requested_q,
                query_positions=positions,
                block_start=origin,
                head_end=origin + GEMMA_BLOCK,
                prefix_end=origin,
                kv_epoch=EPOCH,
                writes=writes,
                resident=tuple(resident),
                tail_state=TailState.CLOSED,
            )
        )
    return GemmaReceipt(requests=tuple(requests))


def _write_slots(receipt: GemmaReceipt) -> dict[tuple[str, int], int]:
    return {
        (request.request_id, write.position): write.slot
        for request in receipt.requests
        for write in request.writes
    }
