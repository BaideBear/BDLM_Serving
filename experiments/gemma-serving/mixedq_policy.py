"""Model-independent Gemma adapter for the frozen LLaDA edge-r2 policy.

This file contains planning and receipt arithmetic only.  It never imports an
executor, starts CUDA, quotes live model state, or runs a forward pass.  The
runner must construct the two explicit inputs below from archived/real data:

``TPFSurface``
    One legal action menu per active request.  An action is
    ``(model_offer, physical_rows, predicted_m2t, phase_flags)``.  For Gemma
    these are model-specific legal actions (normally 32/64/128/256/512 offers
    on a 256-token physical block), predicted from the frozen/sealed response
    evidence or a gain table.  The policy does not invent actions or query a
    model.

``TimeDB``
    Fixed-concurrency full-model decoder timing for the exact serving context.
    A slice is keyed by active concurrency ``n`` and contains measured
    ``(total_physical_q, p50_ms)`` points, blocked Q values, and the edge-r2
    calibration error.  Exact Q and interior interpolation are supported;
    edge-r2 may extrapolate from the first/last eight anchors.  Timings from a
    standalone attention kernel or from another context are not accepted.

The base wave is selected by the frozen Mixed-Q DP in
``bdlm_serving.runtime.mixedq_budget_solver.solve``.  The post-decision soft
headroom search mirrors the frozen ``soft_headroom10/overlay.py`` algorithm.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from os import environ
import sys
from itertools import combinations
from math import ceil, inf, isfinite
from statistics import median
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from bdlm_serving.runtime.mixedq_budget_solver import (
    Action,
    Decision,
    solve,
    solve_priced,
    _numpy_price_vectors,
    _pack_price_inputs,
    _rank_price_vectors,
)


EDGE_R2_PROVENANCE = "archive/mixedq-llada-edge-r2-20261206@f632bff"
FROZEN_BASE_ALLOCATOR = "bdlm_serving.runtime.mixedq_budget_solver.solve_priced"
FROZEN_DP_FALLBACK = "bdlm_serving.runtime.mixedq_budget_solver.solve"
_WARNED_UNSUPPORTED = False
REAL_ENTRY = "tools/mixedq_scheduler32:main"
REAL_LAUNCH_ENTRY = "tools/mixedq_serving_speed_matrix.sh:main"
REAL_LAUNCH_COMMAND = (
    "bash tools/mixedq_serving_speed_matrix.sh RUN GPU 16 32 64 128 256"
)
HEADROOM_ARMS = ("control", "positive", "include_zero")
REFERENCE_CONCURRENCY = 256
REFERENCE_SOFT_ROWS = 2320
LLADA_BLOCK_ROWS = 32
GEMMA_BLOCK_ROWS = 256
GEMMA_ROWS_PER_LLADA_ROW = GEMMA_BLOCK_ROWS // LLADA_BLOCK_ROWS
DEFAULT_LATENCY_MARGIN = 0.10
EDGE_WINDOW = 8
REAL_REFERENCE_PARAMETERS = {
    "cohort": "extension90",
    "seed": 20261206,
    "fixed_request_count": 2048,
    "generation_cap": 512,
    "max_concurrency": (16, 32, 64, 128, 256),
    "decoder_moe_arm": "tuned_decoder_moe",
    "steady_windows": 2,
    "use_price_solver": True,
    "use_shared_quote_menu": True,
    "native_numeric_menus": True,
    "counted_menu": True,
    "gain_table": True,
    "batched_quote": True,
    "packed_paid_head": True,
    "bracket_price": True,
    "timedb_context": "prompt32",
    "timedb_phases": ("head", "joint"),
    "row_target_formula": "max_concurrency * 2320 // 256",
    "headroom_environment": "MIXEDQ_HEADROOM_ARM=control|positive|include_zero",
    "headroom_settings": "experiments/soft_headroom10/settings.json",
}


class PolicyInputError(ValueError):
    """A TimeDB/TPFSurface input is not usable by the frozen policy."""


@dataclass(frozen=True)
class TimePoint:
    total_q: int
    p50_ms: float


@dataclass(frozen=True)
class TimeSlice:
    concurrency: int
    points: tuple[TimePoint, ...] = ()
    blocked: frozenset[int] = frozenset()
    calibration_error_ms: float = inf
    context: str = "prompt32"
    phase: str = "budget_slice"

    def __post_init__(self):
        # The policy touches keys/values hundreds of times per wave; rebuilding
        # them from ``points`` each time dominated the planner's host budget.
        object.__setattr__(self, "_keys", tuple(point.total_q for point in self.points))
        object.__setattr__(self, "_values", tuple(point.p50_ms for point in self.points))

    @property
    def keys(self) -> tuple[int, ...]:
        return self._keys

    @property
    def values(self) -> tuple[float, ...]:
        return self._values


@runtime_checkable
class TimeDB(Protocol):
    """Explicit fixed-concurrency timing input consumed by this policy."""

    runtime_row_limit: int

    def slice_for(self, concurrency: int) -> TimeSlice:
        """Return one measured slice for exactly ``concurrency`` active requests."""

    def blocked_any(self) -> bool:
        """Return archived ``bool(TimeDB._blocked)`` over every active n."""


@dataclass(frozen=True)
class TimeSample:
    concurrency: int
    total_q: int
    p50_ms: float
    context: str = "prompt32"
    phase: str = "head_or_joint"


class StaticTimeDB:
    """Small immutable implementation of the TimeDB input protocol."""

    def __init__(
        self,
        samples: Iterable[TimeSample | Mapping[str, Any]],
        *,
        runtime_row_limit: int,
        blocked: Iterable[tuple[int, int]] = (),
        calibration_errors: Mapping[int, float] | None = None,
    ):
        if type(runtime_row_limit) is not int or runtime_row_limit < 1:
            raise PolicyInputError("runtime_row_limit must be a positive integer")
        self.runtime_row_limit = runtime_row_limit
        grouped: dict[tuple[int, str], dict[int, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        phases: dict[tuple[int, str], set[str]] = defaultdict(set)
        contexts: dict[int, set[str]] = defaultdict(set)
        for raw in samples:
            sample = raw if isinstance(raw, TimeSample) else TimeSample(**raw)
            if type(sample.concurrency) is not int or sample.concurrency < 1:
                raise PolicyInputError("TimeDB concurrency must be a positive integer")
            if type(sample.total_q) is not int or sample.total_q < 1:
                raise PolicyInputError("TimeDB total_q must be a positive integer")
            if not isinstance(sample.p50_ms, (int, float)) or not isfinite(
                float(sample.p50_ms)
            ) or float(sample.p50_ms) <= 0:
                raise PolicyInputError("TimeDB p50_ms must be positive and finite")
            key = sample.concurrency, sample.context
            grouped[key][sample.total_q].append(float(sample.p50_ms))
            phases[key].add(sample.phase)
            contexts[sample.concurrency].add(sample.context)
        if any(len(items) != 1 for items in contexts.values()):
            raise PolicyInputError("each concurrency must have exactly one timing context")
        blocked_map: dict[int, set[int]] = defaultdict(set)
        for concurrency, total_q in blocked:
            if type(concurrency) is not int or type(total_q) is not int:
                raise PolicyInputError("blocked coordinates must be integers")
            blocked_map[concurrency].add(total_q)
        errors = dict(calibration_errors or {})
        self._slices: dict[int, TimeSlice] = {}
        for (concurrency, context), values in grouped.items():
            points = tuple(
                TimePoint(total_q, median(times))
                for total_q, times in sorted(values.items())
            )
            error = errors.get(concurrency, inf)
            if type(error) not in (int, float) or not isfinite(float(error)):
                error = residual_error(points)
            elif float(error) < 0:
                raise PolicyInputError("calibration error cannot be negative")
            phase_set = sorted(phases[concurrency, context])
            phase = phase_set[0] if len(phase_set) == 1 else "head_or_joint"
            self._slices[concurrency] = TimeSlice(
                concurrency=concurrency,
                points=points,
                blocked=frozenset(blocked_map.get(concurrency, set())),
                calibration_error_ms=float(error),
                context=context,
                phase=phase,
            )
        if not self._slices:
            raise PolicyInputError("TimeDB has no samples")
        self._blends: dict[int, TimeSlice] = {}
        self._blocked_any = bool(blocked_map)

    def slice_for(self, concurrency: int) -> TimeSlice:
        if concurrency in self._slices:
            return self._slices[concurrency]
        if environ.get("MIXEDQ_CROSS_N", "1") == "1":
            blended = self._blend_slice(concurrency)
            if blended is not None:
                return blended
        # The archived allocator treats an uncovered active n as an empty slice.
        return TimeSlice(
            concurrency=concurrency,
            points=(),
            context="missing",
            phase="missing",
        )

    @staticmethod
    def _q_value(timing_slice: TimeSlice, q: int):
        """Linear value at q inside the slice support, else None."""
        keys, values = timing_slice.keys, timing_slice.values
        index = bisect_left(keys, q)
        if index < len(keys) and keys[index] == q:
            return values[index]
        if 0 < index < len(keys):
            left, right = keys[index - 1], keys[index]
            return values[index - 1] + (q - left) / (right - left) * (values[index] - values[index - 1])
        return None

    def _blend_slice(self, concurrency: int) -> TimeSlice | None:
        """Neighbour interpolation across measured batches.

        Exact slices are served from ``_slices`` first; an uncovered n takes the
        two bracketing measured batches and blends their Q-interpolated p50 on
        the shared Q support. n outside the measured range clamps to the nearest
        measured batch. Blocked Q values stay blocked if either side blocks them.
        """
        measured = sorted(self._slices)
        if not measured:
            return None
        if concurrency <= measured[0]:
            lo = hi = measured[0]
            weight = 0.0
        elif concurrency >= measured[-1]:
            lo = hi = measured[-1]
            weight = 0.0
        else:
            lo = max(item for item in measured if item < concurrency)
            hi = min(item for item in measured if item > concurrency)
            weight = (concurrency - lo) / (hi - lo)
        if concurrency in self._blends:
            return self._blends[concurrency]
        left, right = self._slices[lo], self._slices[hi]
        low_q = max(left.keys[0], right.keys[0])
        high_q = min(left.keys[-1], right.keys[-1])
        if low_q >= high_q:
            return None
        grid = sorted({q for q in left.keys if low_q <= q <= high_q}
                      | {q for q in right.keys if low_q <= q <= high_q})
        points = []
        for q in grid:
            a, b = self._q_value(left, q), self._q_value(right, q)
            if a is None or b is None:
                continue
            points.append(TimePoint(q, (1.0 - weight) * a + weight * b))
        if len(points) < 2:
            return None
        blended = TimeSlice(
            concurrency=concurrency,
            points=tuple(points),
            blocked=frozenset(left.blocked | right.blocked),
            calibration_error_ms=max(left.calibration_error_ms, right.calibration_error_ms),
            context=f"blend:{lo}+{hi}",
            phase=left.phase if left.phase == right.phase else "head_or_joint",
        )
        self._blends[concurrency] = blended
        return blended

    def blocked_any(self) -> bool:
        return self._blocked_any


def residual_error(points: Sequence[TimePoint]) -> float:
    """The frozen curve's leave-one-anchor residual error for one slice."""

    keys = [point.total_q for point in points]
    values = [point.p50_ms for point in points]
    residuals = []
    for index in range(1, len(keys) - 1):
        weight = (keys[index] - keys[index - 1]) / (keys[index + 1] - keys[index - 1])
        expected = (1 - weight) * values[index - 1] + weight * values[index + 1]
        residuals.append(values[index] - expected)
    pairs = sorted(
        abs(left - right)
        for index, left in enumerate(residuals)
        for right in residuals[index + 1 : index + 9]
    )
    if len(pairs) < 10:
        return inf
    return pairs[ceil(0.95 * len(pairs)) - 1]


def _timing(
    timing_slice: TimeSlice,
    *,
    value: float | None,
    status: str,
    anchors: Sequence[tuple[int, int]],
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "time_ms": value,
        "status": status,
        "anchors": list(anchors),
        "context": timing_slice.context,
        "phase": timing_slice.phase,
        "reason": reason,
    }


def fixed_concurrency_lookup(timedb: TimeDB, concurrency: int, total_q: int) -> dict[str, Any]:
    """Frozen fixed-batch curve lookup: exact or interior interpolation only."""

    timing_slice = timedb.slice_for(concurrency)
    keys, values = timing_slice.keys, timing_slice.values
    index = bisect_left(keys, total_q)
    if index < len(keys) and keys[index] == total_q and total_q not in timing_slice.blocked:
        return _timing(
            timing_slice,
            value=values[index],
            status="exact",
            anchors=((concurrency, total_q),),
        )
    if 0 < index < len(keys) and not any(
        keys[index - 1] <= blocked <= keys[index]
        for blocked in timing_slice.blocked
    ):
        left, right = keys[index - 1 : index + 1]
        fraction = (total_q - left) / (right - left)
        value = values[index - 1] + fraction * (values[index] - values[index - 1])
        return _timing(
            timing_slice,
            value=value,
            status="interp_S",
            anchors=((concurrency, left), (concurrency, right)),
        )
    return _timing(
        timing_slice,
        value=None,
        status="unsupported",
        anchors=(),
        reason="no_fixed_batch_bracket",
    )


def _boundary(timing_slice: TimeSlice, *, low: bool) -> tuple[int, float, float]:
    keys, values = timing_slice.keys, timing_slice.values
    window = list(zip(keys[:EDGE_WINDOW], values[:EDGE_WINDOW]))
    if not low:
        window = list(zip(keys[-EDGE_WINDOW:], values[-EDGE_WINDOW:]))
    slope = max(
        0.0,
        median((right[1] - left[1]) / (right[0] - left[0]) for left, right in combinations(window, 2)),
    )
    anchor_q, anchor_ms = window[0 if low else -1]
    return anchor_q, anchor_ms, min(slope, 0.9 * anchor_ms / anchor_q)


def edge_concurrency_lookup(
    timedb: TimeDB,
    concurrency: int,
    total_q: int,
) -> dict[str, Any]:
    """Frozen edge lookup: interpolation inside support, calibrated edge outside."""

    timing_slice = timedb.slice_for(concurrency)
    if (
        type(total_q) is not int
        or not concurrency <= total_q <= timedb.runtime_row_limit
        or total_q in timing_slice.blocked
    ):
        receipt = fixed_concurrency_lookup(timedb, concurrency, total_q)
        return dict(receipt, status="unsupported", reason="invalid_or_blocked")
    supported = fixed_concurrency_lookup(timedb, concurrency, total_q)
    keys = timing_slice.keys
    if (
        supported["status"] != "unsupported"
        or len(keys) < 2
        or keys[0] <= total_q <= keys[-1]
    ):
        return supported
    low = total_q < keys[0]
    anchor_q, anchor_ms, slope = _boundary(timing_slice, low=low)
    if any(min(total_q, anchor_q) <= blocked <= max(total_q, anchor_q) for blocked in timing_slice.blocked):
        return supported
    return _timing(
        timing_slice,
        value=anchor_ms + (total_q - anchor_q) * slope,
        status="edge_low" if low else "edge_high",
        anchors=((concurrency, anchor_q),),
    )


@runtime_checkable
class TPFSurface(Protocol):
    """Explicit source of model-specific legal actions and predicted M2T."""

    def action_menus(self) -> Sequence[Sequence[Action]]:
        """Return one nonempty legal menu per request planned in this wave."""


@dataclass(frozen=True)
class StaticTPFRequest:
    rid: str
    actions: tuple[Action, ...]

    @property
    def menu(self) -> tuple[Action, ...]:
        return self.actions


@runtime_checkable
class TPFRequestMenu(Protocol):
    rid: str
    actions: Sequence[Action]


class StaticTPFSurface:
    def __init__(self, requests: Sequence[TPFRequestMenu | Mapping[str, Any]]):
        self.requests: tuple[StaticTPFRequest, ...] = tuple(
            raw if isinstance(raw, StaticTPFRequest)
            else StaticTPFRequest(str(raw["rid"]), tuple(raw["actions"]))
            for raw in requests
        )

    def action_menus(self) -> Sequence[Sequence[Action]]:
        return [request.actions for request in self.requests]


def soft_row_target(
    concurrency: int,
    *,
    reference_concurrency: int = REFERENCE_CONCURRENCY,
    reference_rows: int = REFERENCE_SOFT_ROWS,
) -> int:
    if type(concurrency) is not int or concurrency < 1:
        raise PolicyInputError("concurrency must be a positive integer")
    if type(reference_concurrency) is not int or reference_concurrency < 1:
        raise PolicyInputError("reference concurrency must be a positive integer")
    if type(reference_rows) is not int or reference_rows < 1:
        raise PolicyInputError("reference rows must be a positive integer")
    return concurrency * reference_rows // reference_concurrency


def llada_edge_r2_soft_rows(concurrency: int) -> int:
    return soft_row_target(concurrency, reference_concurrency=REFERENCE_CONCURRENCY,
                           reference_rows=REFERENCE_SOFT_ROWS)


def scale_llada_rows_to_gemma(rows: int) -> int:
    if type(rows) is not int or rows < 0:
        raise PolicyInputError("LLaDA rows must be a nonnegative integer")
    return rows * GEMMA_ROWS_PER_LLADA_ROW


def gemma_edge_r2_soft_rows(concurrency: int) -> int:
    return scale_llada_rows_to_gemma(llada_edge_r2_soft_rows(concurrency))


def native_packed_menu_compatible(menus: Sequence[Sequence[Action]]) -> bool:
    """Whether archived NumericPricePlanner._pack_menu can pack these actions.

    The archived LLaDA native buffer has five lanes, at most 64 physical rows
    per action, and flags 0..3.  Gemma's 512-row 2B action exceeds 64, so the
    real call graph falls back from `_choose_numeric` to `_choose` and
    `solve_priced`; it must not be described as the native allocator path.
    """

    return all(
        1 <= len(menu) <= 5
        and all(
            1 <= action.rows <= 64
            and 0 <= action.flags <= 3
            for action in menu
        )
        for menu in menus
    )


def _as_action(value: Any) -> Action:
    if isinstance(value, Action):
        return value
    if isinstance(value, Mapping):
        return Action(
            offer=value["offer"],
            rows=value["rows"],
            gain=value["gain"],
            flags=value.get("flags", 0),
        )
    return Action(
        offer=value.offer,
        rows=value.rows,
        gain=value.gain,
        flags=value.flags,
    )


def _menus_from(surface_or_menus: TPFSurface | Sequence[Sequence[Action]] | Sequence[Mapping[str, Any]]) -> list[list[Action]]:
    if isinstance(surface_or_menus, Mapping):
        raise PolicyInputError("expected menus or TPFSurface, not one request object")
    if isinstance(surface_or_menus, Sequence):
        raw_menus = list(surface_or_menus)
    else:
        raw_menus = list(surface_or_menus.action_menus())
    menus: list[list[Action]] = []
    for raw_menu in raw_menus:
        menus.append([_as_action(action) for action in raw_menu])
    return menus


def no_clock(menus: Sequence[Sequence[Action]], cap: int) -> list[Action]:
    """The frozen no-clock fallback: marginal gain per added row, no latency."""

    chosen = [min(menu, key=lambda action: (action.rows, -action.gain, action.offer)) for menu in menus]
    used = sum(action.rows for action in chosen)
    if used > cap:
        raise PolicyInputError("minimum legal wave exceeds the no-clock cap")
    offers = []
    for index, (chosen_action, menu) in enumerate(zip(chosen, menus)):
        for action in menu:
            if action.rows > chosen_action.rows and action.gain > chosen_action.gain:
                offers.append(
                    (
                        -(action.gain - chosen_action.gain) / (action.rows - chosen_action.rows),
                        index,
                        action.offer,
                        action,
                    )
                )
    for _, index, _, action in sorted(offers, key=lambda item: item[:3]):
        current = chosen[index]
        if action.gain > current.gain and action.rows > current.rows and used + action.rows - current.rows <= cap:
            used += action.rows - current.rows
            chosen[index] = action
    return chosen


def archived_default_offer(
    block_rows: int,
    quoted_offers: Iterable[int],
) -> int:
    """Apply archived ``default_q = B if B in quoted else 2B`` selection."""

    offers = set(quoted_offers)
    if block_rows in offers:
        return block_rows
    if 2 * block_rows in offers:
        return 2 * block_rows
    raise PolicyInputError(
        f"quoted offers have neither B={block_rows} nor 2B={2 * block_rows}"
    )


def frozen_safe_action(
    menu: Sequence[Action],
    *,
    block_rows: int,
    quoted_default: Action | None = None,
) -> Action:
    """Return the archived safe/default action for one model-specific menu.

    Missing predictions do not replace physical quotes with nominal rows.
    """

    by_offer = {action.offer: action for action in menu}
    if quoted_default is None:
        return by_offer[archived_default_offer(block_rows, by_offer)]
    default_offer = archived_default_offer(block_rows, (*by_offer, quoted_default.offer))
    if default_offer != quoted_default.offer or quoted_default.rows < 1:
        raise PolicyInputError("invalid physical default quote")
    predicted = by_offer.get(default_offer)
    if predicted is None:
        return Action(default_offer, quoted_default.rows, 0., quoted_default.flags)
    if (predicted.rows, predicted.flags) != (quoted_default.rows, quoted_default.flags):
        raise PolicyInputError("physical default and predicted action disagree")
    return predicted


def frozen_safe_actions(
    menus: Sequence[Sequence[Action]],
    *,
    block_rows: int,
) -> list[Action]:
    """Select archived Request fallbacks before any cheapest-menu fallback.

    The unsupported-runtime branch uses this safe action unchanged and
    substitutes per-request cheapest rows only when the safe wave exceeds the
    admitted row budget.
    """

    return [
        frozen_safe_action(menu, block_rows=block_rows)
        for menu in menus
    ]


def native_pack_reference_decision(
    menus: Sequence[Sequence[Action]],
    *,
    row_limit: int,
    lookup: Any,
    probes_per_mask: int = 13,
) -> Decision | None:
    """Contract oracle for archived native packing when every action is ≤64.

    Archived ``NativePricePlanner._solve`` is audited against
    ``_numpy_price_vectors`` and both paths rank candidates with
    ``_rank_price_vectors``.  This function therefore provides a no-binary
    oracle for the sub-64 case.  It returns ``None`` exactly when
    ``NativePricePlanner._pack_menu`` would reject a menu.
    """

    if not menus or any(not menu for menu in menus):
        return None
    if any(
        not 1 <= len(menu) <= 5
        or any(
            type(action.rows) is not int
            or not 1 <= action.rows <= 64
            or type(action.flags) is not int
            or not 0 <= action.flags <= 3
            or not isfinite(float(action.gain))
            or float(action.gain) < 0
            for action in menu
        )
        for menu in menus
    ):
        return None
    if type(row_limit) is not int or row_limit < 1:
        return None

    ordered = tuple(tuple(sorted(menu, key=lambda action: action.rows)) for menu in menus)
    width = max(map(len, ordered))
    rows, gains, flags, allowed = _pack_price_inputs(ordered, width)
    request = np.arange(len(ordered))
    candidates: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
    for picks in _numpy_price_vectors(
        rows,
        gains,
        flags,
        allowed,
        row_limit,
        probes_per_mask=probes_per_mask,
    ):
        picked = records = np.zeros(len(ordered), dtype=[("gain", np.float64), ("rows", np.int32), ("flags", np.int32)])
        for request_index, pick in enumerate(picks):
            action = ordered[request_index][pick]
            records[request_index] = action.gain, action.rows, action.flags
        total = int(picked["rows"].sum())
        batch_flags = int(np.bitwise_or.reduce(picked["flags"]))
        value = float(picked["gain"].sum())
        key = total, batch_flags
        if key not in candidates or value > candidates[key][0]:
            candidates[key] = value, tuple(picks)
    decision, _ = _rank_price_vectors(ordered, candidates, lookup)
    return decision


@dataclass
class EdgeR2Policy:
    """Archived edge-r2 allocator for one configured serving concurrency."""

    timedb: TimeDB
    configured_concurrency: int
    arm: str = "include_zero"
    row_target: int | None = None
    reference_concurrency: int = REFERENCE_CONCURRENCY
    reference_rows: int = REFERENCE_SOFT_ROWS
    physical_block_scale: int = GEMMA_ROWS_PER_LLADA_ROW
    model_block_rows: int = GEMMA_BLOCK_ROWS
    latency_margin: float = DEFAULT_LATENCY_MARGIN
    allow_no_clock_fallback: bool = True
    _headroom_last: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _headroom_tick: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.configured_concurrency) is not int or self.configured_concurrency < 1:
            raise PolicyInputError("configured_concurrency must be a positive integer")
        if self.arm not in HEADROOM_ARMS:
            raise PolicyInputError(f"arm must be one of {HEADROOM_ARMS}")
        if (
            type(self.latency_margin) not in (int, float)
            or not isfinite(float(self.latency_margin))
            or float(self.latency_margin) < 0
        ):
            raise PolicyInputError("latency_margin must be nonnegative and finite")
        if self.row_target is not None and (
            type(self.row_target) is not int or self.row_target < 1
        ):
            raise PolicyInputError("row_target must be a positive integer when supplied")
        if type(self.physical_block_scale) is not int or self.physical_block_scale < 1:
            raise PolicyInputError("physical_block_scale must be a positive integer")
        if type(self.model_block_rows) is not int or self.model_block_rows < 1:
            raise PolicyInputError("model_block_rows must be a positive integer")
        if self.row_target is None:
            self.row_target = self.physical_block_scale * soft_row_target(
                self.configured_concurrency,
                reference_concurrency=self.reference_concurrency,
                reference_rows=self.reference_rows,
            )

    @property
    def concurrency(self) -> int:
        """Compatibility alias for the configured maximum, not drain active n."""

        return self.configured_concurrency

    def lookup(
        self,
        rows: int,
        flags: int = 0,
        *,
        active_concurrency: int | None = None,
    ) -> dict[str, Any]:
        # Frozen edge-r2's fixed curve intentionally ignores action phase flags.
        del flags
        concurrency = active_concurrency or self.configured_concurrency
        if not 1 <= concurrency <= self.configured_concurrency:
            raise PolicyInputError("drain active concurrency exceeds configured concurrency")
        return edge_concurrency_lookup(self.timedb, concurrency, rows)

    def plan(
        self,
        source: TPFSurface | Sequence[Sequence[Action]] | Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        menus = _menus_from(source)
        if not 1 <= len(menus) <= self.configured_concurrency:
            raise PolicyInputError(
                f"expected 1..{self.configured_concurrency} active menus, got {len(menus)}"
            )
        requests = source.requests if isinstance(source, StaticTPFSurface) else None
        return self.plan_menus(menus, rids=[request.rid for request in requests] if requests else None)

    def plan_menus(
        self,
        menus: Sequence[Sequence[Action]] | Sequence[Mapping[str, Any]],
        *,
        rids: Sequence[str] | None = None,
        quoted_defaults: Sequence[Action] | None = None,
    ) -> dict[str, Any]:
        converted = _menus_from(menus)
        active_concurrency = len(converted)
        if not 1 <= active_concurrency <= self.configured_concurrency:
            raise PolicyInputError(
                f"expected 1..{self.configured_concurrency} active menus, got {active_concurrency}"
            )
        if rids is not None and len(rids) != len(converted):
            raise PolicyInputError("rid count differs from menu count")
        identifiers = list(rids) if rids is not None else [str(i) for i in range(len(converted))]
        if len(identifiers) != len(set(identifiers)):
            raise PolicyInputError("request rids must be unique")

        timing_slice = self.timedb.slice_for(active_concurrency)
        physical_limit = self.timedb.runtime_row_limit
        minimum = sum(min(action.rows for action in menu) for menu in converted)
        if minimum > physical_limit:
            raise PolicyInputError("minimum legal wave exceeds the TimeDB row limit")
        assert self.row_target is not None
        row_limit = min(physical_limit, max(minimum, self.row_target))
        lookup_cache: dict[tuple[int, int], dict[str, Any]] = {}

        def cached_lookup(rows: int, flags: int) -> dict[str, Any]:
            key = rows, flags
            if key not in lookup_cache:
                lookup_cache[key] = self.lookup(rows, flags, active_concurrency=active_concurrency)
            return lookup_cache[key]

        # An uncovered concurrency has no TimeDB bracket at all: every lookup is
        # unsupported, so both solvers can only return None and the wave is
        # decided by the no-clock fallback. Skip that provably discarded work.
        fast_no_clock = (environ.get("SDAR_PLAN_FAST", "1") == "1"
                         and not timing_slice.points
                         and not self.timedb.blocked_any()
                         and self.allow_no_clock_fallback)
        allow_dp = environ.get("SDAR_PLAN_DP", "0") == "1"
        if fast_no_clock:
            best, coverage, safe_actions = None, {"missing_batch_gain_only": 1}, None
            price_fallback = False
        else:
            priced, coverage = solve_priced(
                converted,
                row_limit=row_limit,
                lookup=cached_lookup,
            )
            price_fallback = priced is None and "over_capacity" not in coverage
            if price_fallback and allow_dp:
                best, coverage = solve(
                    converted,
                    row_limit=row_limit,
                    lookup=cached_lookup,
                    bound_rows=True,
                )
            else:
                best = priced
                if price_fallback:
                    global _WARNED_UNSUPPORTED
                    if not _WARNED_UNSUPPORTED:
                        _WARNED_UNSUPPORTED = True
                        print("mixedq: price solver found no supported vector; "
                              "falling back without the DP", file=sys.stderr)
            safe_actions = (frozen_safe_actions(converted, block_rows=self.model_block_rows)
                            if quoted_defaults is None else [
                                frozen_safe_action(menu, block_rows=self.model_block_rows, quoted_default=quote)
                                for menu, quote in zip(converted, quoted_defaults, strict=True)
                            ])
        actions = best.actions if best is not None else safe_actions
        fallback_reason = None if best is not None else "no_supported_runtime"
        missing_time_slice = not timing_slice.points
        globally_blocked = self.timedb.blocked_any()
        allow_no_clock = bool(self.allow_no_clock_fallback)
        use_no_clock = (
            best is None
            and missing_time_slice
            and not globally_blocked
            and allow_no_clock
        )
        if use_no_clock:
            actions = no_clock(converted, row_limit)
            fallback_reason = "missing_batch_gain_only"
            fallback_start = "cheapest_legal"
            fallback_final = "missing_batch_gain_only"
        elif best is None and sum(action.rows for action in actions) > row_limit:
            actions = [
                min(menu, key=lambda action: (action.rows, -action.gain, action.offer))
                for menu in converted
            ]
            fallback_reason = "no_supported_runtime_use_minimum_legal_rows"
            fallback_start = "safe_default"
            fallback_final = "cheapest_legal"
        elif best is None:
            fallback_start = "safe_default"
            fallback_final = "safe_default"
        else:
            fallback_start = "planner"
            fallback_final = "planner"
        if sum(action.rows for action in actions) > row_limit:
            raise PolicyInputError("minimum legal FIFO wave exceeds the admitted row budget")

        base_actual_q = sum(action.rows for action in actions)
        base_predicted_m2t = sum(action.gain for action in actions)

        traces: list[dict[str, Any]] = []
        for rid, action, menu in zip(identifiers, actions, converted, strict=True):
            traces.append(
                {
                    "rid": rid,
                    "offer": action.offer,
                    "quoted_rows": action.rows,
                    "predicted_m2t": action.gain,
                    "flags": action.flags,
                    "menu_offers": tuple(item.offer for item in menu),
                }
            )
        receipt: dict[str, Any] = {
            "schema": "gemma-serving-mixedq-edge-r2-policy-v1",
            "edge_r2_provenance": EDGE_R2_PROVENANCE,
            "frozen_base_allocator": FROZEN_BASE_ALLOCATOR,
            "frozen_dp_fallback": FROZEN_DP_FALLBACK,
            "native_allocator_compatible": native_packed_menu_compatible(converted),
            "arm": self.arm,
            "configured_concurrency": self.configured_concurrency,
            "active_concurrency": active_concurrency,
            "physical_block_scale": self.physical_block_scale,
            "row_target": self.row_target,
            "legal_row_floor": minimum,
            "row_limit": row_limit,
            "physical_row_limit": physical_limit,
            "timing_context": timing_slice.context,
            "timing_phase": timing_slice.phase,
            "timing_anchors": timing_slice.keys,
            "actions": [dict(trace) for trace in traces],
            "base_actual_q": base_actual_q,
            "base_predicted_m2t": base_predicted_m2t,
            "base_actions": [dict(trace) for trace in traces],
            "actual_q": base_actual_q,
            "predicted_m2t": base_predicted_m2t,
            "coverage": dict(coverage),
            "base_time_receipt": best.time_receipt if best is not None else None,
            "predicted_iter": best.time_receipt if best is not None else None,
            "fallback_reason": fallback_reason,
            "solver": "price",
            "price_fallback": price_fallback,
            "fallback_start": fallback_start,
            "fallback_final": fallback_final,
            "base_allocator_path": (
                "native_numeric_then_solve_priced"
                if native_packed_menu_compatible(converted)
                else "choose_numeric_pack_fails_then_solve_priced"
            ),
            "soft_row_overrun": max(0, sum(action.rows for action in actions) - self.row_target),
        }
        if best is not None:
            headroom, predicted_iter = self._apply_headroom(best, traces, converted)
            receipt["headroom"] = headroom
            if predicted_iter is not None:
                receipt["predicted_iter"] = predicted_iter
            receipt["headroom_applied"] = bool(headroom.get("changed"))
            receipt["soft_row_overrun"] = max(
                0, sum(trace["quoted_rows"] for trace in traces) - self.row_target
            )
        receipt["actions"] = [dict(trace) for trace in traces]
        receipt["actual_q"] = sum(trace["quoted_rows"] for trace in traces)
        receipt["predicted_m2t"] = sum(trace["predicted_m2t"] for trace in traces)
        return receipt

    def _apply_headroom(
        self,
        best: Decision,
        traces: list[dict[str, Any]],
        menus: Sequence[Sequence[Action]],
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Mirror frozen soft_headroom10: post-process only a successful decision."""

        t0 = best.time_receipt
        if t0.get("status") == "unsupported" or t0.get("time_ms") is None:
            receipt = {
                "arm": self.arm,
                "margin": self.latency_margin * 0.0,
                "base_q": sum(trace["quoted_rows"] for trace in traces),
                "changed": 0,
                "lookup": t0.get("status", "unsupported"),
                "reason": "unsupported_base_timing",
            }
            return receipt, None
        margin = self.latency_margin * float(t0["time_ms"])
        timing_slice = self.timedb.slice_for(len(menus))
        calibration_error = timing_slice.calibration_error_ms
        base_q = sum(trace["quoted_rows"] for trace in traces)
        receipt: dict[str, Any] = {
            "arm": self.arm,
            "margin": margin,
            "base_q": base_q,
            "changed": 0,
            "lookup": t0.get("status", "unsupported"),
        }
        if self.arm == "control" or menus is None:
            return receipt, None
        counts = Counter()
        base_actions: list[Action] = []
        for menu, trace in zip(menus, traces, strict=True):
            matches = [action for action in menu if action.offer == trace["offer"]]
            if len(matches) != 1:
                raise PolicyInputError(f"trace offer {trace['offer']} is not a unique menu member")
            action = matches[0]
            base_actions.append(action)
            counts[action.flags] += 1
        rows0 = base_q
        physical_limit = self.timedb.runtime_row_limit
        if not isfinite(calibration_error) or calibration_error > margin:
            receipt["reason"] = "uncalibrated_or_no_slack"
            return receipt, None
        last = dict(self._headroom_last)
        tick = self._headroom_tick + 1
        best_candidate: tuple[tuple[float, float, int], list[tuple[float, int, int, Action]], int, dict[str, Any]] | None = None
        checked = 0
        for depth in (1, 2, 4):
            candidates = []
            for index, (menu, action, trace) in enumerate(zip(menus, base_actions, traces, strict=True)):
                upgrades = sorted(
                    (
                        candidate
                        for candidate in menu
                        if candidate.offer > action.offer and candidate.rows > action.rows
                    ),
                    key=lambda candidate: candidate.offer,
                )
                if not upgrades:
                    continue
                upgraded = upgrades[min(depth, len(upgrades)) - 1]
                gain_delta = upgraded.gain - action.gain
                if gain_delta < 0 or (gain_delta == 0 and self.arm != "include_zero"):
                    continue
                candidates.append(
                    (-gain_delta, last.get(trace["rid"], -1), index, upgraded)
                )
            candidates.sort(key=lambda item: item[:3])
            trial_counts = counts.copy()
            rows = rows0
            gain = 0.0
            for selected_count, (negated_gain, _, index, upgraded) in enumerate(candidates, 1):
                base_action = base_actions[index]
                rows += upgraded.rows - base_action.rows
                if rows > physical_limit:
                    break
                trial_counts[base_action.flags] -= 1
                trial_counts[upgraded.flags] += 1
                flags = 0
                for flag, count in trial_counts.items():
                    if count:
                        flags |= flag
                gain -= negated_gain
                timing = self.lookup(rows, flags, active_concurrency=len(menus))
                if timing["status"] == "unsupported" or timing.get("phase") != t0.get("phase"):
                    continue
                checked += 1
                delta = float(timing["time_ms"]) - float(t0["time_ms"]) + calibration_error
                rank = delta, gain, rows
                if delta <= margin and (best_candidate is None or rank > best_candidate[0]):
                    best_candidate = rank, candidates, selected_count, timing
        receipt.update(
            checked=checked,
            error_ms=calibration_error,
            base_ms=float(t0["time_ms"]),
        )
        if best_candidate is None:
            self._headroom_last = {
                trace["rid"]: last[trace["rid"]]
                for trace in traces
                if trace["rid"] in last
            }
            self._headroom_tick = tick
            return receipt, None
        (delta, gain, rows), options, selected, timing = best_candidate
        for negated_gain, _, index, upgraded in options[:selected]:
            trace = traces[index]
            last[trace["rid"]] = tick
            trace.update(
                offer=upgraded.offer,
                quoted_rows=upgraded.rows,
                predicted_m2t=upgraded.gain,
                flags=upgraded.flags,
            )
        self._headroom_last = {
            trace["rid"]: last[trace["rid"]]
            for trace in traces
            if trace["rid"] in last
        }
        self._headroom_tick = tick
        receipt.update(
            changed=selected,
            zero=sum(negated_gain == 0 for negated_gain, *_ in options[:selected]),
            upper_fraction=delta / float(t0["time_ms"]),
            picked_ms=float(timing["time_ms"]),
            gain=gain,
            actual_q=rows,
        )
        return receipt, timing


