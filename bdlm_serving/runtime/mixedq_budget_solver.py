"""Exact finite-menu scheduler for a two-coordinate batch timing model."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Action:
    offer: int
    rows: int
    gain: float
    flags: int = 0


@dataclass(frozen=True)
class Decision:
    actions: tuple[Action, ...]
    rows: int
    flags: int
    gain: float
    time_ms: float
    coverage: dict[str, int]
    time_receipt: dict


def solve(menus, *, row_limit, lookup, bound_rows=True):
    """Look up only final reachable totals. Flags retain batch phase when costs differ."""
    if not menus or any(not menu for menu in menus):
        raise ValueError("a nonempty legal menu is required for every request")
    if any(a.rows < 1 or a.flags < 0 or not isfinite(a.gain) or a.gain < 0
           for menu in menus for a in menu):
        raise ValueError("invalid action cost, phase or gain")
    minima = [min(a.rows for a in menu) for menu in menus]
    maxima = [max(a.rows for a in menu) for menu in menus]
    floor = sum(minima)
    limit = min(row_limit, sum(maxima))
    if limit < floor:
        return None, {"over_capacity": 1}
    offsets = minima if bound_rows else [0] * len(menus)
    # In the bounded DP, coordinate 0 already pays the processed menus' minima.
    # The remaining excess can never exceed what is left after paying every minimum.
    excess = limit-sum(offsets)
    width = 0 if bound_rows else limit
    dp = {0: np.full(width+1, -np.inf)}
    dp[0][0] = 0.
    parents = []
    for menu, offset, maximum in zip(menus, offsets, maxima, strict=True):
        width = min(excess, width+maximum-offset)
        next_dp, parent = {}, {}
        for flags, scores in dp.items():
            for i, action in enumerate(menu):
                if action.rows > limit:
                    continue
                phase = flags | action.flags
                if phase not in next_dp:
                    # Retain insertion order even if this phase receives no reachable score.
                    next_dp[phase] = np.full(width+1, -np.inf)
                    parent[phase] = np.full((2, width+1), -1, dtype=np.int32)
                shift = action.rows-offset
                if shift > width:
                    continue
                old = scores[:width+1-shift] + action.gain
                end = shift+len(old)
                target = next_dp[phase][shift:end]
                replace = old > target
                target[replace] = old[replace]
                parent[phase][0, shift:end][replace] = flags
                parent[phase][1, shift:end][replace] = i
        dp = next_dp
        parents.append(parent)

    best = None
    coverage = Counter()
    offset = limit-excess
    for flags in sorted(dp):
        scores = dp[flags]
        for coordinate in np.flatnonzero(np.isfinite(scores)).tolist():
            rows = coordinate+offset
            timing = lookup(rows, flags)
            status = timing["status"]
            coverage[status] += 1
            if status == "unsupported":
                continue
            ms = timing["time_ms"]
            if not isfinite(ms) or ms <= 0:
                raise ValueError("supported batch timing must be positive and finite")
            gain = float(scores[coordinate])
            key = (gain/ms, -rows, -flags)
            if best is None or key > best[0]:
                best = key, rows, flags, gain, timing
    if best is None:
        return None, dict(coverage)

    _, rows, flags, gain, timing = best
    remaining, phase = rows-offset, flags
    actions = []
    for menu, parent, minimum in zip(reversed(menus), reversed(parents), reversed(offsets), strict=True):
        phase, index = parent[phase][:, remaining].tolist()
        action = menu[index]
        actions.append(action)
        remaining -= action.rows-minimum
    if remaining or phase:
        raise RuntimeError("scheduler backtracking did not reach the empty batch")
    return Decision(tuple(reversed(actions)), rows, flags, gain, timing["time_ms"],
                    dict(coverage), timing), dict(coverage)
