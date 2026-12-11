"""A single, deterministic query-row policy. No tensors, logits, or future offers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Law:
    num: int = 1
    den: int = 8

    def __post_init__(self):
        if type(self.num) is not int or type(self.den) is not int or not 0 <= self.num < self.den:
            raise ValueError("Expected a prefix share in [0,1)")


@dataclass(frozen=True)
class Plan:
    rows: tuple
    dirty: tuple
    cold: tuple
    mask: tuple
    prefix: tuple
    drain_only: bool


def ranked_prefix_count(room, b, mask_count, prefix_count, law):
    cap = min(room, b)*law.num//law.den
    # Leave at least one clean unresolved row whenever there is one.
    return min(prefix_count, cap, room-bool(mask_count))


def ranked_mask_and_prefix(room, b, candidates, prefix, has_mask, law):
    """Split free rows between an ordered MASK list and a ranked clean prefix."""
    n = ranked_prefix_count(room, b, len(candidates), len(prefix), law)
    picked_prefix = tuple(sorted(prefix[:n])) if has_mask else ()
    return candidates[:room-len(picked_prefix)], picked_prefix


def first_right_refresh(anchor, stop, clean, masks):
    """Nearest already-decoded row with usable KV after the first MASK."""
    for p in range(anchor + 1, stop):
        if p in clean and p not in masks:
            return p
    return None


def choose(q, b, mandatory, unresolved, prefix, *, law=Law(), cold=()):
    """Plan one call on the adapter's eligible physical blocks, using absolute IDs.

    Adapters supply eligible unresolved/cold rows and rank clean prefix rows best
    first. Dirty debt is not required to fit after an external downshift. Pure
    drains never advance sampling. A prefix never creates a sample by itself.
    """
    if type(q) is not int or type(b) is not int or not 0 < q <= 2*b or not isinstance(law, Law):
        raise ValueError("Invalid budget, block width or allocation law")
    dirty, mask, cold, prefix = set(mandatory), set(unresolved), set(cold), tuple(prefix)
    pool = set(prefix)
    if (any(type(i) is not int or i < 0 for i in dirty | mask | cold | pool)
            or len(pool) != len(prefix) or pool & (dirty | mask | cold) or cold & dirty):
        raise ValueError("Invalid row identity or overlapping prefix/cold debt")
    ordered = lambda x: tuple(sorted(x))
    d = ordered(dirty)[:q]
    room = q-len(d)
    c, m, p = (), (), ()
    if room and cold:
        c = ordered(cold)[:room]
    elif room and (mask or dirty) and not cold:
        m, p = ranked_mask_and_prefix(room, b, ordered(mask-dirty), prefix, bool(mask), law)
    return Plan(ordered((*d, *c, *m, *p)), d, c, m, p, bool(d) and not (c or m or p)
                and (not room or not mask))
