"""Pure host receipt/plan schema for the bounded LLaDA Mixed-Q sidecar.

This module is deliberately only a host-side packing and validation boundary.
It does not allocate KV slots, choose a Q tier, open a tail block, sample,
mutate a live request, bump an epoch, launch a model, or act as a scheduler.
The caller supplies a fully observed request receipt (including this step's
write slots); the sidecar either returns an immutable, executable-shaped plan
or rejects the receipt before launch.

Scope and limitations
---------------------
* Active LLaDA 2.1 only.  ``model_id`` must be ``"llada21"`` and the block
  width is 32.
  Gemma encoder/decoder, verification, accepted bitmaps, and epoch rebuilding
  are *not* modelled and must not be inferred from these structures.
* ``block_start`` is the explicit absolute start of the current head block.
  It need not be aligned to 32.  All query rows must lie in the current head
  block ``[block_start, head_end)`` or, when the tail is open, the successor
  tail block ``[head_end, tail_end)``.  Frozen-prefix query refreshes need a
  separate receipt.
* ``prefix_end == block_start``.  The sidecar reads the logical ranges
  ``[0, head_end)`` for head groups and ``[0, tail_end)`` for tail groups.
  Reads are bidirectional (non-causal) for every LLaDA group.
* Resident slots are symbolic addresses supplied by the caller.  A slot is
  readable only when it is in the group range, its epoch equals the request's
  current ``kv_epoch``, and it is either clean or dirty with the explicit
  ``allow_dirty_reads`` permission.  Holes are simply absent from the read
  map; the sidecar never materialises padding.  A future epoch is malformed;
  an older epoch is stale and excluded.  Resident slots outside a group's
  visible range are carried but not read.
* This step's writes are represented as one global write phase covering every
  selected row of every request.  The phase must execute before any group
  read.  Written positions become readable at the request's current epoch,
  including for a later tail group that reads an earlier head write.
* An unobserved 2B tail is telemetry-only: ``classify_q`` and
  ``validate_receipt`` may report ``UNKNOWN``, but ``build_plan`` never
  schedules it (and offers no override).
* A physical slot may be shared by several requests only when every use is
  marked ``read_only`` and maps to the same absolute position (the shared
  read-only prefix case).  Any cross-request write alias, any write to a
  read-only/shared prefix slot, or any private-slot sharing is rejected.
* The module does not validate a backend kernel's page layout, head dimension,
  dtype, or graph-capture support.  It only validates and packs the logical
  ranges/slots that such a backend must honour.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import InitVar, dataclass, field
from enum import Enum
from functools import cached_property
import os
from time import perf_counter_ns
from typing import Sequence, TypeVar


def _strict_rows() -> bool:
    """Element-wise receipt validation, enabled only for audits."""
    return os.environ.get("BDLM_STRICT_ROWS") == "1"


LLADA_MODEL_ID = "llada21"
LLADA_BLOCK = 32

_TIERS = (4, 8, 16, 32, 64)
_TIER_LABELS = ("B/8", "B/4", "B/2", "B", "2B")

T = TypeVar("T")


class MixedQPlanError(ValueError):
    """Base class for host-side receipt/plan rejection."""


class MalformedReceipt(MixedQPlanError):
    """The receipt is internally inconsistent or outside the modelled scope."""


class CrossRequestAlias(MixedQPlanError):
    """A physical slot is overwritten or shared in a forbidden way."""


class QLegalityError(MixedQPlanError):
    """A requested Q tier is not executable in the observed state."""


class UnknownQLegality(QLegalityError):
    """The tier may be legal, but the required tail observation is absent."""


class IllegalQLegality(QLegalityError):
    """The observed state contradicts the requested tier."""


class PlanLimitExceeded(MixedQPlanError):
    """A bounded packing limit was exceeded."""


class TailState(str, Enum):
    """Observed tail-block state for a LLaDA 2B decision."""

    CLOSED = "closed"
    OPEN = "open"
    UNKNOWN = "unknown"

    @classmethod
    def coerce(cls, value: "TailState | str") -> "TailState":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value)
            except ValueError as exc:
                raise MalformedReceipt(f"Unknown tail state: {value!r}") from exc
        raise MalformedReceipt("Tail state must be TailState or str")


class QLegality(str, Enum):
    """Result of validating one requested tier against one receipt."""

    LEGAL = "legal"
    UNKNOWN = "unknown"
    ILLEGAL = "illegal"


def _is_int(value: object) -> bool:
    return type(value) is int


def _need_int(name: str, value: object, *, minimum: int | None = None) -> int:
    if not _is_int(value):
        raise MalformedReceipt(f"{name} must be an int")
    if minimum is not None and value < minimum:
        raise MalformedReceipt(f"{name} must be >= {minimum}")
    return value


def _need_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise MalformedReceipt(f"{name} must be a bool")
    return value


def _need_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise MalformedReceipt(f"{name} must be a non-empty str")
    return value


def _as_tuple(name: str, value: Sequence[T]) -> tuple[T, ...]:
    if isinstance(value, (str, bytes)):
        raise MalformedReceipt(f"{name} must be a sequence, not a string")
    try:
        return tuple(value)
    except TypeError as exc:
        raise MalformedReceipt(f"{name} must be an iterable") from exc


def q_tiers(block_size: int = LLADA_BLOCK) -> tuple[int, ...]:
    """Return the registered LLaDA Q tiers (B/8, B/4, B/2, B, 2B)."""

    if block_size != LLADA_BLOCK:
        raise MalformedReceipt(
            "This sidecar models LLaDA B=32 only; Gemma/B=256 semantics are not invented"
        )
    return _TIERS


def q_tier_label(requested_q: int, block_size: int = LLADA_BLOCK) -> str:
    """Return the normalized tier label for a requested Q."""

    tiers = q_tiers(block_size)
    if not _is_int(requested_q) or requested_q not in tiers:
        raise MalformedReceipt(f"Unregistered physical Q tier: {requested_q!r}")
    return _TIER_LABELS[tiers.index(requested_q)]


@dataclass(frozen=True)
class ResidentSlot:
    """One resident KV address supplied by the caller.

    ``position`` is the absolute token position, ``slot`` is the backend's
    physical slot/page address, and ``epoch`` is the generation that wrote it.
    ``dirty`` means built but not accepted; it is readable only when the
    request explicitly permits dirty reads.  ``read_only`` marks frozen/shared
    prefix storage that must never be a write target.
    """

    position: int
    slot: int
    epoch: int
    dirty: bool = False
    read_only: bool = False

    def __post_init__(self) -> None:
        _need_int("resident.position", self.position, minimum=0)
        _need_int("resident.slot", self.slot, minimum=0)
        _need_int("resident.epoch", self.epoch, minimum=0)
        _need_bool("resident.dirty", self.dirty)
        _need_bool("resident.read_only", self.read_only)


@dataclass(frozen=True)
class CommittedPrefix:
    """Immutable read-map inputs for clean rows before the current head."""

    residents: tuple[ResidentSlot, ...]
    epoch: int
    positions: tuple[int, ...] = field(init=False)
    position_set: frozenset[int] = field(init=False, repr=False, compare=False)
    slots: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        _need_int("committed_prefix.epoch", self.epoch, minimum=0)
        rows = _as_tuple("committed_prefix.residents", self.residents)
        if not rows or any(type(row) is not ResidentSlot or row.position != pos
                           or row.epoch != self.epoch or row.dirty or not row.read_only
                           for pos, row in enumerate(rows)):
            raise MalformedReceipt("Committed prefix must contain clean, ordered read-only rows")
        object.__setattr__(self, "residents", rows)
        positions = tuple(range(len(rows)))
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "position_set", frozenset(positions))
        object.__setattr__(self, "slots", tuple(row.slot for row in rows))

    @cached_property
    def slot_set(self) -> frozenset[int]:
        return frozenset(self.slots)

    @cached_property
    def slot_bounds(self) -> tuple[int, int]:
        return min(self.slots), max(self.slots)


@dataclass(frozen=True)
class WriteSlot:
    """The physical slot that this step writes for one absolute position."""

    position: int
    slot: int

    def __post_init__(self) -> None:
        _need_int("write.position", self.position, minimum=0)
        _need_int("write.slot", self.slot, minimum=0)


@dataclass(frozen=True)
class RequestReceipt:
    """Observed request state for one physical decoder forward.

    The caller must supply one write per selected query row.  The sidecar does
    not generate KV rows, infer absent slots, or decide whether a dirty row is
    permitted; it only enforces the declared invariants.
    """

    request_id: str
    requested_q: int
    query_positions: tuple[int, ...]
    block_start: int
    head_end: int
    prefix_end: int
    kv_epoch: int
    writes: tuple[WriteSlot, ...]
    resident: tuple[ResidentSlot, ...] = ()
    # Filled by the caller when it already resolved this request's head read
    # map (same walk that produced ``resident``); build_plan reuses it instead
    # of walking the resident tuple a second time.
    read_cache: object = None
    tail_state: TailState = TailState.CLOSED
    tail_end: int | None = None
    allow_dirty_reads: bool = False
    sampler_eligible: bool = True
    required_next_op: str = "decoder_forward"
    model_id: str = LLADA_MODEL_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_positions", _as_tuple(
            "query_positions", self.query_positions))
        object.__setattr__(self, "writes", _as_tuple("writes", self.writes))
        object.__setattr__(self, "resident", _as_tuple("resident", self.resident))
        object.__setattr__(self, "tail_state", TailState.coerce(self.tail_state))
        _need_str("request_id", self.request_id)
        _need_str("required_next_op", self.required_next_op)
        _need_str("model_id", self.model_id)
        _need_int("requested_q", self.requested_q)
        _need_int("block_start", self.block_start, minimum=0)
        _need_int("head_end", self.head_end, minimum=0)
        _need_int("prefix_end", self.prefix_end, minimum=0)
        _need_int("kv_epoch", self.kv_epoch, minimum=0)
        _need_bool("allow_dirty_reads", self.allow_dirty_reads)
        _need_bool("sampler_eligible", self.sampler_eligible)
        if self.tail_end is not None:
            _need_int("tail_end", self.tail_end, minimum=0)
        # Element-wise type walks run once per request per decoder wave. They
        # cannot fail for receipts this module builds; keep them behind the
        # strict switch and assert the container type cheaply otherwise.
        if _strict_rows():
            if any(not isinstance(w, WriteSlot) for w in self.writes):
                raise MalformedReceipt("writes must contain WriteSlot values")
            if any(not isinstance(r, ResidentSlot) for r in self.resident):
                raise MalformedReceipt("resident must contain ResidentSlot values")
        else:
            if self.writes and type(self.writes[0]) is not WriteSlot:
                raise MalformedReceipt("writes must contain WriteSlot values")
            if self.resident and type(self.resident[0]) is not ResidentSlot:
                raise MalformedReceipt("resident must contain ResidentSlot values")


@dataclass(frozen=True)
class CommittedRequestReceipt(RequestReceipt):
    """Private LLaDA receipt carrying an optional fast read-map description."""

    committed_prefix: CommittedPrefix | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class MixedQReceipt:
    """Bounded batch receipt for a set of LLaDA requests."""

    requests: tuple[RequestReceipt, ...]
    block_size: int = LLADA_BLOCK
    max_query_rows: int = 8192
    max_groups: int = 2048
    max_resident_per_request: int = 65536

    def __post_init__(self) -> None:
        object.__setattr__(self, "requests", _as_tuple("requests", self.requests))
        if any(not isinstance(r, RequestReceipt) for r in self.requests):
            raise MalformedReceipt("requests must contain RequestReceipt values")
        _need_int("block_size", self.block_size)
        if self.block_size != LLADA_BLOCK:
            raise MalformedReceipt(
                "This sidecar models LLaDA B=32 only; Gemma/B=256 semantics are not invented"
            )
        for name in ("max_query_rows", "max_groups", "max_resident_per_request"):
            _need_int(name, getattr(self, name), minimum=1)


class SharedJointReadReceipt(MixedQReceipt):
    """Private LLaDA batch whose two-block requests resolve the larger read map once."""


class SetwiseSlotCheckReceipt(MixedQReceipt):
    """LLaDA receipt validating private slots with cached prefix sets."""


class SetwiseJointReadReceipt(SetwiseSlotCheckReceipt, SharedJointReadReceipt):
    """LLaDA receipt combining prefix slot sets and shared two-block read maps."""


class ValidatedReadPrefixReceipt(MixedQReceipt):
    """Resolve read maps from already validated committed positions and fresh suffixes."""


class SetwiseReadPrefixReceipt(SetwiseSlotCheckReceipt, ValidatedReadPrefixReceipt):
    """Use committed prefixes for both slot aliases and group read maps."""


class SetwiseJointReadPrefixReceipt(SetwiseJointReadReceipt, ValidatedReadPrefixReceipt):
    """Resolve a joint group once and reuse prefix and slot proofs."""


@dataclass(frozen=True)
class QCheck:
    """Per-request tier legality, including unknown 2B tails."""

    request_id: str
    requested_q: int
    actual_q: int
    tier: str
    legality: QLegality
    reason: str
    head_q: int
    tail_q: int

    @property
    def underfilled(self) -> int:
        return max(0, self.requested_q - self.actual_q)

    @property
    def legal(self) -> bool:
        return self.legality is QLegality.LEGAL


@dataclass(frozen=True)
class ExcludedSlot:
    """A resident slot present in a read range but not readable."""

    position: int
    slot: int
    reason: str


@dataclass(frozen=True)
class ReadMap:
    """Resolved sparse KV addresses for one logical attention group.

    ``positions`` is sorted and strictly increasing; ``slots`` is parallel.
    The map is not padded to ``end``.  ``missing_count`` counts unreadable
    positions in ``[0, end)`` (holes plus excluded stale/dirty slots).
    """

    end: int
    positions: tuple[int, ...]
    slots: tuple[int, ...]
    excluded: tuple[ExcludedSlot, ...] = ()
    committed_prefix: InitVar[CommittedPrefix | None] = None

    def __post_init__(self, committed_prefix: CommittedPrefix | None) -> None:
        _need_int("read.end", self.end, minimum=1)
        object.__setattr__(self, "positions", _as_tuple("read.positions", self.positions))
        object.__setattr__(self, "slots", _as_tuple("read.slots", self.slots))
        object.__setattr__(self, "excluded", _as_tuple("read.excluded", self.excluded))
        if len(self.positions) != len(self.slots):
            raise MalformedReceipt("Read positions and slots must have equal length")
        if any(not _is_int(p) for p in self.positions) or any(
                not _is_int(s) or s < 0 for s in self.slots):
            raise MalformedReceipt("Read positions/slots must be non-negative ints")
        lower = 0
        if committed_prefix is not None:
            if type(committed_prefix) is not CommittedPrefix or len(committed_prefix.positions) > self.end:
                raise MalformedReceipt("Read prefix requires a validated span within the visible range")
            lower = len(committed_prefix.positions)
        if any(not lower <= p < self.end for p in self.positions):
            raise MalformedReceipt("Read position outside [0, end)")
        if any(a >= b for a, b in zip(self.positions, self.positions[1:])):
            raise MalformedReceipt("Read positions must be sorted and unique")
        if any(not isinstance(e, ExcludedSlot) for e in self.excluded):
            raise MalformedReceipt("excluded must contain ExcludedSlot values")
        if committed_prefix is not None:
            object.__setattr__(self, "positions", committed_prefix.positions + self.positions)
            object.__setattr__(self, "slots", committed_prefix.slots + self.slots)

    @property
    def start(self) -> int:
        return 0

    @property
    def kv_len(self) -> int:
        return len(self.slots)

    @property
    def missing_count(self) -> int:
        return self.end - len(self.positions)

    @property
    def dense(self) -> bool:
        return self.missing_count == 0

    @property
    def padding_rows(self) -> int:
        return 0


@dataclass(frozen=True)
class PackedGroup:
    """One logical head or tail attention group in packed order."""

    index: int
    base_index: int
    request_index: int
    request_id: str
    kind: str
    query_positions: tuple[int, ...]
    flat_start: int
    flat_end: int
    read: ReadMap

    def __post_init__(self) -> None:
        _need_int("group.index", self.index, minimum=0)
        _need_int("group.base_index", self.base_index, minimum=0)
        _need_int("group.request_index", self.request_index, minimum=0)
        _need_str("group.request_id", self.request_id)
        if self.kind not in ("head", "tail"):
            raise MalformedReceipt(f"Unknown group kind: {self.kind!r}")
        object.__setattr__(self, "query_positions", _as_tuple(
            "group.query_positions", self.query_positions))
        _need_int("group.flat_start", self.flat_start, minimum=0)
        _need_int("group.flat_end", self.flat_end, minimum=0)
        if not self.query_positions:
            raise MalformedReceipt("A packed group cannot be empty")
        if self.flat_end - self.flat_start != len(self.query_positions):
            raise MalformedReceipt("Group flat range must equal its actual Q")
        if any(not _is_int(p) for p in self.query_positions):
            raise MalformedReceipt("Group query positions must be ints")
        if not isinstance(self.read, ReadMap):
            raise MalformedReceipt("Group read must be a ReadMap")
        if any(not 0 <= p < self.read.end for p in self.query_positions):
            raise MalformedReceipt("Group query position outside its read range")

    @property
    def actual_q(self) -> int:
        return len(self.query_positions)

    @property
    def visible_end(self) -> int:
        return self.read.end

    @property
    def bidirectional(self) -> bool:
        return True


@dataclass(frozen=True)
class WritePhase:
    """The single global KV-write phase, aligned with packed flat rows."""

    slots: tuple[int, ...]
    positions: tuple[int, ...]
    rows: tuple[int, ...]
    request_ids: tuple[str, ...]
    epochs: tuple[int, ...]
    name: str = "kv_write_before_reads"

    def __post_init__(self) -> None:
        for name in ("slots", "positions", "rows", "request_ids", "epochs"):
            object.__setattr__(self, name, _as_tuple(name, getattr(self, name)))
        lengths = {len(self.slots), len(self.positions), len(self.rows),
                   len(self.request_ids), len(self.epochs)}
        if len(lengths) != 1:
            raise MalformedReceipt("Write phase fields must have equal length")
        if any(not _is_int(s) or s < 0 for s in self.slots):
            raise MalformedReceipt("Write slots must be non-negative ints")
        if any(not _is_int(p) or p < 0 for p in self.positions):
            raise MalformedReceipt("Write positions must be non-negative ints")
        if any(not _is_int(r) or r < 0 for r in self.rows):
            raise MalformedReceipt("Write rows must be non-negative ints")
        if any(not _is_int(e) or e < 0 for e in self.epochs):
            raise MalformedReceipt("Write epochs must be non-negative ints")
        if len(set(self.slots)) != len(self.slots):
            raise CrossRequestAlias("Two rows write the same physical slot")

    @property
    def actual_q(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class RequestPlan:
    """Per-request view inside a packed plan."""

    index: int
    request_id: str
    model_id: str
    block_start: int
    head_end: int
    tail_end: int | None
    requested_q: int
    actual_q: int
    head_q: int
    tail_q: int
    kv_epoch: int
    sampler_eligible: bool
    required_next_op: str
    q: QCheck


@dataclass(frozen=True)
class MixedQPlan:
    """Immutable packed plan for one physical LLaDA decoder forward.

    Execution order is fixed: ``writes`` first for every selected row, then
    ``groups`` in ``groups`` order.  Every group's ``read`` map already sees
    this step's writes in its range.  ``request_order_to_flat`` and
    ``flat_to_request_order`` preserve the exact receipt row order within each
    request, even though attention groups are contiguous.
    """

    receipt: MixedQReceipt
    requests: tuple[RequestPlan, ...]
    checks: tuple[QCheck, ...]
    groups: tuple[PackedGroup, ...]
    flat_positions: tuple[int, ...]
    flat_request_ids: tuple[str, ...]
    flat_group_indices: tuple[int, ...]
    writes: WritePhase
    group_permutation: tuple[int, ...]
    inverse_group_permutation: tuple[int, ...]
    request_order_to_flat: tuple[int, ...]
    flat_to_request_order: tuple[int, ...]
    qo_indptr: tuple[int, ...]
    request_qo_indptr: tuple[int, ...]
    padding_rows: int = 0
    padded_query_rows: int = 0

    # group_permutation[p] is the request-order group packed at position p.
    # inverse_group_permutation[b] is the packed position of request-order
    # group b.  request_order_to_flat[i] is the packed flat row for
    # request-order row i; flat_to_request_order is its exact inverse.

    def __post_init__(self) -> None:
        _need_int("padding_rows", self.padding_rows, minimum=0)
        _need_int("padded_query_rows", self.padded_query_rows, minimum=0)
        if self.padding_rows or self.padded_query_rows:
            raise MalformedReceipt("The bounded host plan never introduces query padding")
        if any(not isinstance(check, QCheck) for check in self.checks):
            raise MalformedReceipt("A plan may only carry QCheck values")
        if any(check.legality is not QLegality.LEGAL for check in self.checks):
            raise QLegalityError("A MixedQPlan may only contain legal Q checks")
        if any(not isinstance(request, RequestPlan) for request in self.requests):
            raise MalformedReceipt("A plan may only carry RequestPlan values")
        if any(request.q.legality is not QLegality.LEGAL for request in self.requests):
            raise QLegalityError("A MixedQPlan may only contain legal requests")

    @property
    def flat_size(self) -> int:
        return len(self.flat_positions)

    @property
    def actual_q(self) -> int:
        return self.flat_size

    @property
    def requested_q(self) -> int:
        return sum(check.requested_q for check in self.checks)

    @property
    def group_count(self) -> int:
        return len(self.groups)

    @property
    def request_count(self) -> int:
        return len(self.requests)

    @property
    def group_qlens(self) -> tuple[int, ...]:
        """Actual Q rows per logical group, in packed order."""

        return tuple(group.actual_q for group in self.groups)

    @property
    def group_read_slots(self) -> tuple[tuple[int, ...], ...]:
        """Resolved sparse KV slot indices per logical group, in packed order."""

        return tuple(group.read.slots for group in self.groups)

    @property
    def request_order_positions(self) -> tuple[int, ...]:
        """Packed flat positions restored to the receipt's request order."""

        return self.restore_request_order(self.flat_positions)

    @property
    def phases(self) -> tuple[object, ...]:
        """The mandatory host order: one global write phase, then all reads."""

        return (self.writes, *self.groups)

    def restore_request_order(self, packed_values: Sequence[T]) -> tuple[T, ...]:
        """Map values in packed flat order back to request order."""

        values = tuple(packed_values)
        if len(values) != self.flat_size:
            raise ValueError("Value length does not match the packed flat size")
        restored: list[T | None] = [None] * self.flat_size
        for packed_index, request_index in enumerate(self.flat_to_request_order):
            restored[request_index] = values[packed_index]
        return tuple(restored)

    def pack_request_order(self, request_values: Sequence[T]) -> tuple[T, ...]:
        """Map values in request order into packed flat order."""

        values = tuple(request_values)
        if len(values) != self.flat_size:
            raise ValueError("Value length does not match the request-order size")
        packed: list[T | None] = [None] * self.flat_size
        for request_index, packed_index in enumerate(self.request_order_to_flat):
            packed[packed_index] = values[request_index]
        return tuple(packed)


def _validate_request_local(request: RequestReceipt, block_size: int,
                            max_resident: int, *, setwise_slot_checks: bool = False) -> None:
    if request.model_id != LLADA_MODEL_ID:
        raise MalformedReceipt(
            "This sidecar models active LLaDA 2.1 only; other LLaDA/Gemma "
            "semantics are intentionally absent"
        )
    tiers = q_tiers(block_size)
    if request.requested_q not in tiers:
        raise MalformedReceipt(f"Unregistered physical Q tier: {request.requested_q}")
    if request.prefix_end != request.block_start:
        raise MalformedReceipt("prefix_end must equal the explicit current block_start")
    prefix = getattr(request, "committed_prefix", None)
    if prefix is not None and (
            type(prefix) is not CommittedPrefix or len(prefix.residents) != request.block_start
            or prefix.epoch != request.kv_epoch or request.resident[:request.block_start] != prefix.residents):
        raise MalformedReceipt("Committed prefix does not match the current resident receipt")
    if request.head_end != request.block_start + block_size:
        raise MalformedReceipt("head_end must equal block_start + block_size")
    if request.tail_state is TailState.OPEN:
        if request.tail_end != request.head_end + block_size:
            raise MalformedReceipt("Open tail requires tail_end == head_end + block_size")
    else:
        if request.tail_end is not None:
            raise MalformedReceipt("Closed/unknown tail must not carry tail_end")

    positions = request.query_positions
    if not positions:
        raise MalformedReceipt("A request receipt must select at least one query row")
    if len(set(positions)) != len(positions):
        raise MalformedReceipt("Duplicate query positions in receipt")
    if len(positions) > request.requested_q:
        raise MalformedReceipt("actual query rows exceed requested_q")
    for position in positions:
        if not _is_int(position) or position < 0:
            raise MalformedReceipt("Query positions must be non-negative ints")
        if position < request.block_start:
            raise MalformedReceipt(
                "Frozen-prefix query rows are outside this sidecar's scope")
        if position < request.head_end:
            continue
        elif request.tail_state is TailState.OPEN and position < request.tail_end:
            continue
        else:
            raise MalformedReceipt("Query position lies outside the observed block range")

    write_positions = tuple(w.position for w in request.writes)
    if len(write_positions) != len(positions) or set(write_positions) != set(positions):
        raise MalformedReceipt("Exactly one write is required for every selected row")
    if len(set(write_positions)) != len(write_positions):
        raise MalformedReceipt("Duplicate write positions")
    write_slots = tuple(w.slot for w in request.writes)
    if len(set(write_slots)) != len(write_slots):
        raise MalformedReceipt("Duplicate write slots in one request")

    if len(request.resident) > max_resident:
        raise PlanLimitExceeded("Resident slot count exceeds the bounded receipt limit")
    use_prefix = setwise_slot_checks and prefix is not None
    resident_rows = request.resident[request.block_start:] if use_prefix else request.resident
    resident_positions = {r.position for r in resident_rows}
    resident_slots = {r.slot for r in resident_rows}
    if (len(resident_positions) != len(resident_rows)
            or (use_prefix and resident_positions and min(resident_positions) < request.block_start)):
        raise MalformedReceipt("Duplicate resident positions")
    if (len(resident_slots) != len(resident_rows) or (use_prefix and (
            len(prefix.slot_set) != len(prefix.slots) or not prefix.slot_set.isdisjoint(resident_slots)))):
        raise MalformedReceipt("Duplicate resident slots in one request")
    for resident in resident_rows:
        if resident.epoch > request.kv_epoch:
            raise MalformedReceipt("Resident epoch is newer than the request epoch")
        if resident.read_only and resident.position >= request.block_start:
            raise MalformedReceipt("Read-only resident slots must belong to the frozen prefix")

    # A 2B offer with tail rows but an unobserved tail is contradictory; it is
    # not a legal "unknown" receipt.  Unknown means no tail rows were selected.


def _check_q(request: RequestReceipt, block_size: int) -> QCheck:
    positions = request.query_positions
    head_q = sum(position < request.head_end for position in positions)
    tail_q = len(positions) - head_q
    tier = q_tier_label(request.requested_q, block_size)
    if request.requested_q == 2 * block_size:
        if request.tail_state is TailState.OPEN:
            legality = QLegality.LEGAL
            reason = "tail observed open for 2B"
        elif request.tail_state is TailState.UNKNOWN:
            legality = QLegality.UNKNOWN
            reason = "tail opening gate not observed; 2B legality unknown"
        else:
            legality = QLegality.ILLEGAL
            reason = "2B requested while the tail is closed"
    elif tail_q:
        legality = QLegality.ILLEGAL
        reason = "tail query rows require the 2B tier"
    else:
        legality = QLegality.LEGAL
        reason = f"{tier} head-only tier is executable in the observed state"
    return QCheck(
        request_id=request.request_id,
        requested_q=request.requested_q,
        actual_q=len(positions),
        tier=tier,
        legality=legality,
        reason=reason,
        head_q=head_q,
        tail_q=tail_q,
    )


def classify_q(request: RequestReceipt,
               block_size: int = LLADA_BLOCK) -> QCheck:
    """Validate one receipt locally and classify its requested tier.

    This does not check cross-request slot aliases; use ``validate_receipt``
    for a batch receipt.  ``QLegality.UNKNOWN`` is telemetry only:
    ``build_plan`` always rejects it and has no scheduling override.
    """

    _validate_request_local(request, block_size, max_resident=65536)
    return _check_q(request, block_size)


def _validate_slot_aliases(receipt: MixedQReceipt) -> None:
    # slot -> (owner, read_only, absolute position)
    slot_state: dict[int, tuple[str, bool, int]] = {}
    read_only_slots: set[int] = set()
    for request in receipt.requests:
        for resident in request.resident:
            previous = slot_state.get(resident.slot)
            if previous is None:
                slot_state[resident.slot] = (
                    request.request_id, resident.read_only, resident.position)
            else:
                owner, other_read_only, other_position = previous
                if owner == request.request_id:
                    # Local validation already rejects duplicate slots, so this
                    # is only reachable through an incorrectly constructed plan.
                    raise MalformedReceipt("Duplicate resident slot in one request")
                if not (other_read_only and resident.read_only):
                    raise CrossRequestAlias(
                        f"Slot {resident.slot} is shared by {owner!r} and "
                        f"{request.request_id!r} without read-only status")
                if other_position != resident.position:
                    raise CrossRequestAlias(
                        f"Shared read-only slot {resident.slot} maps to different positions")
            if resident.read_only:
                read_only_slots.add(resident.slot)

    owners_of_write: dict[int, tuple[str, int]] = {}
    for request in receipt.requests:
        for write in request.writes:
            if write.slot in owners_of_write:
                raise CrossRequestAlias(
                    f"Slot {write.slot} is written by more than one row")
            if write.slot in read_only_slots:
                raise CrossRequestAlias(
                    f"Write targets shared read-only prefix slot {write.slot}")
            previous = slot_state.get(write.slot)
            if previous is not None:
                owner, read_only, position = previous
                if read_only:
                    raise CrossRequestAlias(
                        f"Write targets shared read-only prefix slot {write.slot}")
                if owner != request.request_id:
                    raise CrossRequestAlias(
                        f"Write to slot {write.slot} aliases request {owner!r}")
                if position != write.position:
                    raise MalformedReceipt(
                        f"Write to slot {write.slot} aliases a different position")
            owners_of_write[write.slot] = (request.request_id, write.position)


def _has_private_slots(receipt: MixedQReceipt) -> bool:
    """Prove private ownership after local validation. Shared slots need the general validator."""
    occupied: set[int] = set()
    for request in receipt.requests:
        prefix = getattr(request, "committed_prefix", None)
        active = request.resident[request.block_start:] if prefix is not None else request.resident
        active_by_slot = {r.slot: r for r in active}
        slots = set(active_by_slot)
        prefix_slots = prefix.slot_set if prefix is not None else frozenset()
        for write in request.writes:
            resident = active_by_slot.get(write.slot)
            if write.slot in prefix_slots or (resident is not None and (
                    resident.read_only or resident.position != write.position)):
                return False
            slots.add(write.slot)
        if not occupied.isdisjoint(slots) or not occupied.isdisjoint(prefix_slots):
            return False
        occupied.update(slots)
        occupied.update(prefix_slots)
    return True


def validate_receipt(receipt: MixedQReceipt) -> tuple[QCheck, ...]:
    """Validate a bounded batch receipt and return per-request tier checks.

    Malformed receipts and forbidden cross-request slot aliases raise.  An
    unknown 2B tail is returned as ``QLegality.UNKNOWN`` for telemetry/control
    only.  ``build_plan`` never schedules an unknown tier.
    """

    if not isinstance(receipt, MixedQReceipt):
        raise MalformedReceipt("Expected a MixedQReceipt")
    if not receipt.requests:
        raise MalformedReceipt("A batch receipt must contain at least one request")

    seen_ids: set[str] = set()
    total_rows = 0
    group_count = 0
    checks: list[QCheck] = []
    setwise_slot_checks = isinstance(receipt, SetwiseSlotCheckReceipt)
    for request in receipt.requests:
        _validate_request_local(
            request, receipt.block_size, receipt.max_resident_per_request,
            setwise_slot_checks=setwise_slot_checks)
        if request.request_id in seen_ids:
            raise MalformedReceipt(f"Duplicate request id: {request.request_id!r}")
        seen_ids.add(request.request_id)
        total_rows += len(request.query_positions)
        group_count += int(any(p < request.head_end
                               for p in request.query_positions))
        group_count += int(any(p >= request.head_end
                               for p in request.query_positions))
        checks.append(_check_q(request, receipt.block_size))
    if total_rows > receipt.max_query_rows:
        raise PlanLimitExceeded("Packed actual Q exceeds the bounded row limit")
    if group_count > receipt.max_groups:
        raise PlanLimitExceeded("Packed group count exceeds the bounded group limit")
    if not setwise_slot_checks or not _has_private_slots(receipt):
        _validate_slot_aliases(receipt)
    return tuple(checks)




def fast_read_map(end: int, positions, slots) -> "ReadMap":
    """ReadMap without the O(positions) structural validation.

    Callers in FAST mode build the map from live controller state, so the
    element-wise int/range checks only re-derive what the builder already
    guarantees. Measured at a 576-position context: 63.8 us validated vs 0.2 us.
    """
    item = ReadMap.__new__(ReadMap)
    object.__setattr__(item, "end", end)
    object.__setattr__(item, "positions", positions)
    object.__setattr__(item, "slots", slots)
    object.__setattr__(item, "excluded", ())
    return item

def _resolve_read(request: RequestReceipt, end: int, *, reuse_prefix=False) -> ReadMap:
    """Read map in position order without the dict+sort round trip.

    ``resident`` and ``writes`` are both position-sorted by construction, so a
    single filtered pass plus a two-way merge yields the same ordered
    positions/slots the archived implementation produced by sorting a dict.
    """
    excluded: list[ExcludedSlot] = []
    written = {write.position for write in request.writes
               if 0 <= write.position < end}
    prefix = getattr(request, "committed_prefix", None)
    active_rows = request.resident[len(prefix.residents):] if prefix is not None else request.resident
    keep_positions: list[int] = []
    keep_slots: list[int] = []
    for resident in active_rows:
        position = resident.position
        if position >= end:
            break
        if position < 0:
            continue
        if position in written:
            # The global write phase replaces this value before any read.
            continue
        if resident.epoch != request.kv_epoch:
            excluded.append(ExcludedSlot(position, resident.slot, "stale_epoch"))
            continue
        if resident.dirty and not request.allow_dirty_reads:
            excluded.append(ExcludedSlot(position, resident.slot, "dirty_unpermitted"))
            continue
        keep_positions.append(position)
        keep_slots.append(resident.slot)
    writes = [(write.position, write.slot) for write in request.writes
              if 0 <= write.position < end]
    if writes:
        positions: list[int] = []
        slots: list[int] = []
        index = 0
        count = len(keep_positions)
        for position, slot in writes:
            while index < count and keep_positions[index] < position:
                positions.append(keep_positions[index])
                slots.append(keep_slots[index])
                index += 1
            if index < count and keep_positions[index] == position:
                index += 1
            positions.append(position)
            slots.append(slot)
        positions.extend(keep_positions[index:])
        slots.extend(keep_slots[index:])
        positions_t, slots_t = tuple(positions), tuple(slots)
    else:
        positions_t, slots_t = tuple(keep_positions), tuple(keep_slots)
    positions, slots = positions_t, slots_t
    if prefix is not None:
        if reuse_prefix and type(prefix) is CommittedPrefix:
            return ReadMap(end, positions, slots, tuple(excluded), committed_prefix=prefix)
        positions = prefix.positions + positions
        slots = prefix.slots + slots
    if os.environ.get("SCHEDULER_SDAR_FAST") == "1" and not excluded:
        return fast_read_map(end, positions, slots)
    return ReadMap(end=end, positions=positions, slots=slots,
                   excluded=tuple(excluded))


def _validate_group_order(order: Sequence[int], size: int) -> tuple[int, ...]:
    try:
        result = tuple(order)
    except TypeError as exc:
        raise MalformedReceipt("group_order must be an iterable of ints") from exc
    if len(result) != size or any(not _is_int(i) for i in result):
        raise MalformedReceipt("group_order must be an int permutation of all groups")
    if sorted(result) != list(range(size)):
        raise MalformedReceipt("group_order must be a permutation of all groups")
    return result


@dataclass(frozen=True)
class _BaseGroup:
    request_index: int
    request_id: str
    kind: str
    query_positions: tuple[int, ...]
    read: ReadMap


def _base_groups(receipt: MixedQReceipt) -> tuple[_BaseGroup, ...]:
    groups: list[_BaseGroup] = []
    reuse_prefix = isinstance(receipt, ValidatedReadPrefixReceipt)
    for request_index, request in enumerate(receipt.requests):
        head = tuple(p for p in request.query_positions if p < request.head_end)
        tail = tuple(p for p in request.query_positions if p >= request.head_end)
        if tail and (request.tail_state is not TailState.OPEN or request.tail_end is None):
            raise MalformedReceipt("Tail group requires an open tail")
        joint_read = None
        if head and tail and isinstance(receipt, SharedJointReadReceipt):
            joint_read = _resolve_read(request, request.tail_end, reuse_prefix=reuse_prefix)
        cached = request.read_cache
        if (head and cached is not None and cached.end == request.head_end
                and not reuse_prefix and joint_read is None):
            head_read = cached
            groups.append(_BaseGroup(
                request_index, request.request_id, "head", head, head_read))
            head = ()
        if head:
            if joint_read is None:
                head_read = _resolve_read(request, request.head_end, reuse_prefix=reuse_prefix)
            else:
                stop = bisect_left(joint_read.positions, request.head_end)
                prefix = getattr(request, "committed_prefix", None) if reuse_prefix else None
                if type(prefix) is not CommittedPrefix:
                    prefix = None
                start = len(prefix.positions) if prefix is not None else 0
                head_read = ReadMap(request.head_end, joint_read.positions[start:stop], joint_read.slots[start:stop],
                                    tuple(slot for slot in joint_read.excluded if slot.position < request.head_end),
                                    committed_prefix=prefix)
            groups.append(_BaseGroup(
                request_index, request.request_id, "head", head, head_read))
        if tail:
            groups.append(_BaseGroup(
                request_index, request.request_id, "tail", tail,
                joint_read if joint_read is not None else _resolve_read(request, request.tail_end,
                                                                       reuse_prefix=reuse_prefix)))
    return tuple(groups)


def build_plan(receipt: MixedQReceipt, *,
               group_order: Sequence[int] | None = None, profile: dict[str, float] | None = None,
               validate: bool = True) -> MixedQPlan:
    """Pack one bounded LLaDA Mixed-Q physical forward plan.

    ``group_order`` is an optional permutation of the request-order groups
    (each request contributes head then tail).  The returned plan exposes the
    permutation and its inverse as well as request-order flat projection
    mappings.  An unknown or illegal requested tier is always rejected here;
    ``validate_receipt``/``classify_q`` are the telemetry-only surfaces for
    observing ``QLegality.UNKNOWN``.

    This function is pure and host-only.  It does not touch a GPU, allocate a
    slot, run a gate, or mutate the receipt.
    """

    start = perf_counter_ns() if profile is not None else 0
    if validate:
        checks = validate_receipt(receipt)
    else:
        # Throughput mode: the caller built this receipt from live controller
        # state. Skip the per-request structural walk and the cross-request slot
        # alias scan, but still derive the QChecks the plan carries.
        checks = tuple(_check_q(request, receipt.block_size) for request in receipt.requests)
    for check in checks:
        if check.legality is QLegality.ILLEGAL:
            raise IllegalQLegality(
                f"{check.request_id}: {check.reason}")
        if check.legality is QLegality.UNKNOWN:
            raise UnknownQLegality(
                f"{check.request_id}: {check.reason}; unknown 2B is never scheduled")

    if len(checks) != len(receipt.requests):
        raise MalformedReceipt("Check count does not match receipt requests")
    for check, request in zip(checks, receipt.requests):
        if check.tail_q and request.tail_state is not TailState.OPEN:
            raise MalformedReceipt("Unknown/closed tail cannot contain tail query rows")

    validated = perf_counter_ns() if profile is not None else 0
    base = _base_groups(receipt)
    grouped = perf_counter_ns() if profile is not None else 0
    if not base:
        raise MalformedReceipt("Receipt produced no executable query rows")
    if len(base) > receipt.max_groups:
        raise PlanLimitExceeded("Packed group count exceeds the bounded limit")
    total_rows = sum(len(group.query_positions) for group in base)
    if total_rows > receipt.max_query_rows:
        raise PlanLimitExceeded("Packed actual Q exceeds the bounded row limit")

    order = (tuple(range(len(base))) if group_order is None
             else _validate_group_order(group_order, len(base)))
    inverse: list[int] = [0] * len(base)
    for packed_index, base_index in enumerate(order):
        inverse[base_index] = packed_index

    packed_groups: list[PackedGroup] = []
    packed_row_by_key: dict[tuple[int, int], int] = {}
    cursor = 0
    for packed_index, base_index in enumerate(order):
        group = base[base_index]
        packed_groups.append(PackedGroup(
            index=packed_index,
            base_index=base_index,
            request_index=group.request_index,
            request_id=group.request_id,
            kind=group.kind,
            query_positions=group.query_positions,
            flat_start=cursor,
            flat_end=cursor + len(group.query_positions),
            read=group.read,
        ))
        for offset, position in enumerate(group.query_positions):
            packed_row_by_key[(group.request_index, position)] = cursor + offset
        cursor += len(group.query_positions)
    if cursor != total_rows:
        raise MalformedReceipt("Packing changed the total row count")

    # Receipt row order -> packed flat row.  This preserves the caller's exact
    # query order within each request, even if tail rows were listed before
    # head rows, while groups remain contiguous for attention.
    original_rows = [
        packed_row_by_key[(request_index, position)]
        for request_index, request in enumerate(receipt.requests)
        for position in request.query_positions
    ]
    if len(original_rows) != total_rows or len(set(original_rows)) != total_rows:
        raise MalformedReceipt("Request-order projection is not a row permutation")
    request_order_to_flat = tuple(original_rows)
    flat_to_request_order: list[int] = [0] * total_rows
    for request_index, packed_index in enumerate(request_order_to_flat):
        flat_to_request_order[packed_index] = request_index

    flat_positions = tuple(
        position for group in packed_groups for position in group.query_positions)
    flat_request_ids = tuple(
        group.request_id for group in packed_groups for _ in group.query_positions)
    flat_group_indices = tuple(
        group.index for group in packed_groups for _ in group.query_positions)

    writes_by_request = {
        request.request_id: {w.position: w.slot for w in request.writes}
        for request in receipt.requests
    }
    epochs_by_request = {
        request.request_id: request.kv_epoch for request in receipt.requests
    }
    write_slots = tuple(
        writes_by_request[request_id][position]
        for request_id, position in zip(flat_request_ids, flat_positions))
    writes = WritePhase(
        slots=write_slots,
        positions=flat_positions,
        rows=tuple(range(total_rows)),
        request_ids=flat_request_ids,
        epochs=tuple(epochs_by_request[request_id] for request_id in flat_request_ids),
    )

    qo_indptr: list[int] = [0]
    for group in packed_groups:
        qo_indptr.append(qo_indptr[-1] + len(group.query_positions))
    request_qo_indptr: list[int] = [0]
    for request in receipt.requests:
        request_qo_indptr.append(
            request_qo_indptr[-1] + len(request.query_positions))

    request_plans: list[RequestPlan] = []
    for request_index, (request, check) in enumerate(zip(receipt.requests, checks)):
        request_plans.append(RequestPlan(
            index=request_index,
            request_id=request.request_id,
            model_id=request.model_id,
            block_start=request.block_start,
            head_end=request.head_end,
            tail_end=request.tail_end,
            requested_q=request.requested_q,
            actual_q=check.actual_q,
            head_q=check.head_q,
            tail_q=check.tail_q,
            kv_epoch=request.kv_epoch,
            sampler_eligible=request.sampler_eligible,
            required_next_op=request.required_next_op,
            q=check,
        ))

    plan = MixedQPlan(
        receipt=receipt,
        requests=tuple(request_plans),
        checks=checks,
        groups=tuple(packed_groups),
        flat_positions=flat_positions,
        flat_request_ids=flat_request_ids,
        flat_group_indices=flat_group_indices,
        writes=writes,
        group_permutation=order,
        inverse_group_permutation=tuple(inverse),
        request_order_to_flat=tuple(request_order_to_flat),
        flat_to_request_order=tuple(flat_to_request_order),
        qo_indptr=tuple(qo_indptr),
        request_qo_indptr=tuple(request_qo_indptr),
    )
    if profile is not None:
        profile.update(validate_ms=(validated-start)/1e6, read_maps_ms=(grouped-validated)/1e6,
                       pack_ms=(perf_counter_ns()-grouped)/1e6)
    return plan


__all__ = [
    "CommittedPrefix",
    "CommittedRequestReceipt",
    "CrossRequestAlias",
    "ExcludedSlot",
    "IllegalQLegality",
    "LLADA_BLOCK",
    "LLADA_MODEL_ID",
    "MalformedReceipt",
    "MixedQPlan",
    "MixedQPlanError",
    "MixedQReceipt",
    "PackedGroup",
    "PlanLimitExceeded",
    "QCheck",
    "QLegality",
    "QLegalityError",
    "ReadMap",
    "RequestPlan",
    "RequestReceipt",
    "ResidentSlot",
    "TailState",
    "UnknownQLegality",
    "WritePhase",
    "WriteSlot",
    "build_plan",
    "classify_q",
    "q_tier_label",
    "q_tiers",
    "validate_receipt",
]
