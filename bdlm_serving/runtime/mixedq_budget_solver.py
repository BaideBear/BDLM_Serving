"""Finite-menu schedulers for a two-coordinate batch timing model."""
from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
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


def _check_menus(menus):
    if not menus or any(not menu for menu in menus):
        raise ValueError("a nonempty legal menu is required for every request")
    if any(a.rows < 1 or a.flags < 0 or not isfinite(a.gain) or a.gain < 0
           for menu in menus for a in menu):
        raise ValueError("invalid action cost, phase or gain")


def profile_row_coordinate(menus, *, row_limit, prefer_flag=0):
    """Select an exact reachable coordinate without consulting the timing model."""
    _check_menus(menus)
    if (type(row_limit) is not int or row_limit < 1 or type(prefer_flag) is not int
            or prefer_flag < 0 or prefer_flag & (prefer_flag - 1)):
        raise ValueError("invalid profiling cap or preferred phase flag")
    if sum(min(a.rows for a in menu) for menu in menus) > row_limit:
        raise ValueError("minimum legal profiling coordinate exceeds the cap")
    mask = (1 << (row_limit + 1)) - 1
    suffix = [(1, 0)]
    for menu in reversed(menus):
        plain, flagged = suffix[-1]
        next_plain = next_flagged = 0
        for action in menu:
            if action.rows > row_limit:
                continue
            if action.flags & prefer_flag:
                next_flagged |= (plain | flagged) << action.rows
            else:
                next_plain |= plain << action.rows
                next_flagged |= flagged << action.rows
        suffix.append((next_plain & mask, next_flagged & mask))
    plain, flagged = suffix[-1]
    needs_flag = bool(flagged)
    total = (flagged or plain).bit_length() - 1
    remaining = total
    result = []
    for menu, (plain, flagged) in zip(menus, reversed(suffix[:-1]), strict=True):
        for action in sorted(menu, key=lambda a: (-a.gain, a.rows, a.offer)):
            if action.rows > remaining:
                continue
            carries_flag = bool(action.flags & prefer_flag)
            feasible = flagged if needs_flag and not carries_flag else plain | flagged
            if feasible & (1 << (remaining - action.rows)):
                result.append(action)
                remaining -= action.rows
                needs_flag = needs_flag and not carries_flag
                break
        else:
            raise RuntimeError("profiling coordinate backtracking did not find a legal action")
    if remaining or needs_flag:
        raise RuntimeError("profiling coordinate backtracking left a debt")
    return tuple(result)


def solve(menus, *, row_limit, lookup, bound_rows=True):
    """Look up only final reachable totals. Flags retain batch phase when costs differ."""
    _check_menus(menus)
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


def _price_candidates(rows, gains, allowed, prices, probes, row_limit):
    """Sample a price curve and split its discrete jump at the row limit."""
    request = np.arange(len(rows))
    cost = rows-rows[:, :1]
    gain = np.where(allowed, gains, -np.inf)

    def choose(lambdas):
        return np.argmax(gain-lambdas[..., None, None]*cost, axis=-1)

    vectors = choose(prices[probes])
    totals = rows[request, vectors].sum(axis=1)
    for vector in vectors[totals <= row_limit]:
        yield vector
    too_large = np.flatnonzero(totals > row_limit)
    feasible = np.flatnonzero(totals <= row_limit)
    if not len(too_large) or not len(feasible):
        return
    low, high = probes[too_large[-1]], probes[feasible[0]]
    over, under = vectors[too_large[-1]], vectors[feasible[0]]
    while high-low > 1:
        mid = (low+high)//2
        trial = choose(prices[mid])
        if rows[request, trial].sum() > row_limit:
            low, over = mid, trial
        else:
            high, under = mid, trial
    yield under
    room = row_limit-int(rows[request, under].sum())
    extra = rows[request, over]-rows[request, under]
    upgrades = request[(extra > 0) & (extra <= room)]
    if len(upgrades):
        steps = extra[upgrades]
        benefit = gains[upgrades, over[upgrades]]-gains[upgrades, under[upgrades]]
        ordered = upgrades[np.lexsort((steps, -benefit/steps))]
        count = np.searchsorted(np.cumsum(extra[ordered]), room, side="right")
        for n in (count, count-1):
            if n < 1:
                continue
            repaired = under.copy()
            chosen = ordered[:n]
            repaired[chosen] = over[chosen]
            yield repaired


def _pack_price_inputs(menus, width):
    """Marshal one record per action instead of assigning NumPy scalar fields."""
    empty = (0, 0., 0)
    records = []
    for menu in menus:
        records.extend((a.rows, a.gain, a.flags) for a in menu)
        records.extend([empty]*(width-len(menu)))
    packed = np.array(records, dtype=[("rows", np.int64), ("gains", np.float64), ("flags", np.int64)])
    packed = packed.reshape(len(menus), width)
    return packed["rows"], packed["gains"], packed["flags"], packed["rows"] > 0


def _numpy_price_vectors(rows, gains, flags, allowed, row_limit, *, probes_per_mask=13):
    width = rows.shape[1]
    scale = max(1., float(gains.max()))
    normalized = gains/scale
    left, right = np.triu_indices(width, 1)
    extra = rows[:, right]-rows[:, left]
    pairs = (extra > 0) & allowed[:, right]
    slopes = (normalized[:, right]-normalized[:, left])[pairs]/extra[pairs]
    prices = np.unique(np.r_[-2., slopes, 0., 2.])
    probes = np.unique(np.r_[np.linspace(0, len(prices)-1, min(len(prices), probes_per_mask), dtype=int),
                             np.searchsorted(prices, 0.)])
    full_flags = int(np.bitwise_or.reduce(flags.ravel()))
    # The unrestricted search and per-phase restrictions can expose different
    # choices when two vectors pay different TimeDB costs at the same total Q.
    for mask in sorted({full_flags, *np.unique(flags)}):
        eligible = allowed & ((flags & ~mask) == 0)
        if not eligible.any(axis=1).all():
            continue
        yield from _price_candidates(rows, normalized, eligible, prices, probes, row_limit)


def _best_price_vector(candidates, lookup):
    best = None
    coverage = Counter()
    for (total, batch_flags), (value, picks) in candidates.items():
        timing = lookup(total, batch_flags)
        status = timing["status"]
        coverage[status] += 1
        if status == "unsupported":
            continue
        ms = timing["time_ms"]
        if not isfinite(ms) or ms <= 0:
            raise ValueError("supported batch timing must be positive and finite")
        rank = (value/ms, -total, -batch_flags)
        if best is None or rank > best[0]:
            best = rank, total, batch_flags, value, timing, picks
    return (best[1:] if best is not None else None), dict(coverage)


def _rank_price_vectors(menus, candidates, lookup, *, materialize=None):
    best, coverage = _best_price_vector(candidates, lookup)
    if best is None:
        return None, coverage
    total, batch_flags, value, timing, picks = best
    actions = (materialize(picks) if materialize is not None
               else tuple(menu[j] for menu, j in zip(menus, picks, strict=True)))
    return Decision(actions, total, batch_flags, value, timing["time_ms"],
                    dict(coverage), timing), coverage


def solve_greedy(menus, *, row_limit, lookup):
    """Greedy marginal M2T/row upgrades, ranked at 13 Q checkpoints and the endpoint."""
    _check_menus(menus)
    picks = [min(range(len(menu)), key=lambda j: (menu[j].rows, -menu[j].gain, menu[j].flags))
             for menu in menus]
    current = [menu[j] for menu, j in zip(menus, picks, strict=True)]
    total = sum(a.rows for a in current)
    if total > row_limit:
        return None, {"over_capacity": 1}
    limit = min(row_limit, sum(max(a.rows for a in menu) for menu in menus))
    checkpoints = iter(sorted({total+(limit-total)*i//12 for i in range(13)}))
    checkpoint = next(checkpoints)
    candidates, heap = {}, []

    def record():
        flags = 0
        for a in current:
            flags |= a.flags
        candidates[total, flags] = (sum(a.gain for a in current), tuple(picks))

    def upgrade(i):
        old = current[i]
        options = [(-((a.gain-old.gain)/(a.rows-old.rows)), a.rows-old.rows, i, j)
                   for j, a in enumerate(menus[i])
                   if 0 < a.rows-old.rows <= limit-total and a.gain > old.gain]
        if options:
            heappush(heap, min(options))

    record()
    checkpoint = next(checkpoints, limit+1)
    for i in range(len(menus)):
        upgrade(i)
    while heap:
        _, extra, i, j = heappop(heap)
        if total+extra > limit:
            upgrade(i)
            continue
        if total < checkpoint < total+extra:
            record()
            while checkpoint < total+extra:
                checkpoint = next(checkpoints, limit+1)
        picks[i], current[i] = j, menus[i][j]
        total += extra
        if total == checkpoint:
            record()
            checkpoint = next(checkpoints, limit+1)
        upgrade(i)
    record()
    return _rank_price_vectors(menus, candidates, lookup)


def solve_priced(menus, *, row_limit, lookup, pack_records=False, probes_per_mask=13):
    """Try common row prices, then score the legal vectors with the original TimeDB."""
    _check_menus(menus)
    menus = tuple(tuple(sorted(menu, key=lambda a: a.rows)) for menu in menus)
    if sum(menu[0].rows for menu in menus) > row_limit:
        return None, {"over_capacity": 1}
    width = max(map(len, menus))
    if pack_records:
        rows, gains, flags, allowed = _pack_price_inputs(menus, width)
    else:
        rows = np.zeros((len(menus), width), dtype=np.int64)
        gains = np.zeros(rows.shape, dtype=np.float64)
        flags = np.zeros_like(rows)
        allowed = np.zeros_like(rows, dtype=bool)
        for i, menu in enumerate(menus):
            for j, action in enumerate(menu):
                rows[i, j], gains[i, j], flags[i, j], allowed[i, j] = action.rows, action.gain, action.flags, True
    request = np.arange(len(menus))
    candidates = {}
    for picks in _numpy_price_vectors(rows, gains, flags, allowed, row_limit, probes_per_mask=probes_per_mask):
        total = int(rows[request, picks].sum())
        batch_flags = int(np.bitwise_or.reduce(flags[request, picks]))
        value = float(gains[request, picks].sum())
        key = total, batch_flags
        if key not in candidates or value > candidates[key][0]:
            candidates[key] = value, picks
    return _rank_price_vectors(menus, candidates, lookup)
