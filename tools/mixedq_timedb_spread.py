"""Select bounded fixed-batch TimeDB cases from actual per-request quotes."""

from collections import Counter
from dataclasses import dataclass
from math import comb, log2


TAIL, DRAIN = 1, 2
PHASES = {0: "head", TAIL: "joint", TAIL | DRAIN: "joint_writeback", DRAIN: "special"}
PHASE_FLAGS = {phase: flags for flags, phase in PHASES.items()}


@dataclass(frozen=True)
class Quote:
    offer: int
    rows: int
    flags: int = 0


def quotas(counts, cap, tiers):
    """Share the registered case ceiling across batches, saturating small batches first."""
    limits = {n: min(30, comb(n+len(tiers)-1, len(tiers)-1)) for n in counts}
    allocated = dict.fromkeys(counts, 0)
    if cap >= sum(limits[n] for n in counts if n <= 2)+sum(n > 2 for n in counts):
        for n in counts:
            if n <= 2:
                allocated[n] = limits[n]
                cap -= limits[n]
    for _ in range(max(limits.values())):
        for n in counts:
            if not cap:
                return allocated
            if allocated[n] < limits[n]:
                allocated[n] += 1
                cap -= 1
    return allocated


def _reachable(quotes, tiers, row_limit):
    # An integer encodes tier indices without copying all earlier request rows on every DP edge.
    # For fixed actual Q and phase, a smaller nominal sum dominates under the existing capacity gate.
    tier_indices = {q: i for i, q in enumerate(tiers)}
    radix = len(tiers)
    points = {(0, 0): (0, 0, 0)}
    for options in quotes:
        following = {}
        for (actual, flags), (offered, squares, vector) in points.items():
            for quote in options:
                total = offered+quote.offer
                if total > row_limit:
                    continue
                key = actual+quote.rows, flags | quote.flags
                candidate = (total, squares+quote.rows**2, vector*radix+tier_indices[quote.offer])
                previous = following.get(key)
                if previous is None or candidate < previous:
                    following[key] = candidate
        points = following
    return {key: value[2] for key, value in points.items() if PHASES[key[1]] != "special"}


def _anchors(quotes, tiers, row_limit):
    # Retain uniform offers as landmarks if they produce eligible physical work.
    by_offer = [{quote.offer: quote for quote in choices} for choices in quotes]
    anchors = []
    for index, tier in enumerate(tiers):
        if tier*len(quotes) > row_limit or any(tier not in available for available in by_offer):
            continue
        total, flags, encoded = 0, 0, 0
        for available in by_offer:
            quote = available[tier]
            total += quote.rows
            flags |= quote.flags
            encoded = len(tiers)*encoded+index
        anchors.append(((total, flags), encoded))
    return dict(anchors)


def _priority(points, anchors, limit, prior=()):
    groups = {phase: sorted(q for q, flags in points if flags == phase)
              for phase in (0, TAIL, TAIL | DRAIN)}
    distances = {phase: dict.fromkeys(qs, float("inf")) for phase, qs in groups.items()}
    logs = {q: log2(q) for qs in groups.values() for q in qs}
    count = Counter()
    chosen = []

    def seed(q, phase):
        count[phase] += 1
        distance = distances[phase]
        distance.pop(q, None)
        x = log2(q)
        for total in distance:
            distance[total] = min(distance[total], abs(logs[total]-x))

    for q, phase in prior:
        seed(q, phase)
    for phase, qs in groups.items():
        if qs:
            for q in dict.fromkeys((qs[0], qs[-1])):
                chosen.append((q, phase))
    for key in anchors:
        if key in points and key not in chosen:
            chosen.append(key)
    chosen = chosen[:limit]
    for q, phase in chosen:
        seed(q, phase)
    dual_weight = 1/(3*max(1, sum(bool(groups[phase]) for phase in (TAIL, TAIL | DRAIN))))
    weights = {0: 2/3, TAIL: dual_weight, TAIL | DRAIN: dual_weight}
    while len(chosen) < min(limit, len(points)):
        useful = [phase for phase in groups if distances[phase]]
        phase = min(useful, key=lambda flags: (count[flags] / weights[flags], flags))
        q = max(distances[phase], key=lambda total: (distances[phase][total], -total))
        chosen.append((q, phase))
        seed(q, phase)
    return sorted(chosen, key=lambda item: (item[1], item[0]))


def select_cases(quotes, tiers, row_limit, limit, *, previous=(), blocked=None, joint_only=False):
    """Return distinct actual-Q and phase cases, plus counts of the attainable coordinates."""
    if not quotes or not 0 < limit <= 200 or len(previous) > limit or any(
            q.offer not in tiers or not 0 < q.rows <= q.offer or q.flags not in PHASES
            for options in quotes for q in options):
        raise ValueError("invalid fixed-batch coverage request")
    points = _reachable(quotes, tiers, row_limit)
    if joint_only:
        points = {key: value for key, value in points.items() if key[1] & TAIL}
    reachable = dict(Counter(PHASES[flags] for _, flags in points))
    blocked = blocked or {}
    by_offer = [{quote.offer: quote for quote in options} for options in quotes]
    seen = set()
    for case in previous:
        if len(case["q_offers"]) != len(quotes):
            raise ValueError("previous case has a different batch size")
        selected = [options[q] for options, q in zip(by_offer, case["q_offers"])]
        rows = [q.rows for q in selected]
        flags = 0
        for quote in selected:
            flags |= quote.flags
        if (rows != case["quoted_q"] or sum(rows) != case["quoted_S"]
                or PHASES[flags] != case["target_phase"] or bool(flags & TAIL) != case["quoted_tail"]):
            raise ValueError("previous case does not reproduce the same decoder plan")
        key = sum(rows), flags
        if key in seen:
            raise ValueError("repeated coordinate in the previous batch")
        seen.add(key)
    points = {key: value for key, value in points.items()
              if key not in seen and key[0] < blocked.get(PHASES[key[1]], row_limit+1)}
    anchors = _anchors(quotes, tiers, row_limit)
    cases = []
    for actual, flags in _priority(points, anchors, limit-len(previous), sorted(seen)):
        encoded = anchors.get((actual, flags), points[actual, flags])
        offers = []
        for _ in quotes:
            encoded, index = divmod(encoded, len(tiers))
            offers.append(tiers[index])
        offers.reverse()
        selected = [next(q for q in options if q.offer == offer) for options, offer in zip(quotes, offers)]
        rows = [q.rows for q in selected]
        cases.append(dict(stage="spread", split="train", target_n=len(quotes),
                          target_S=sum(offers), target_phase=PHASES[flags], q_offers=offers,
                          quoted_S=actual, quoted_q=rows, quoted_tail=bool(flags & TAIL)))
    return cases, reachable
