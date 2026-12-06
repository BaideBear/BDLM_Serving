from functools import lru_cache
from itertools import combinations
from statistics import median

from experiments.fixed_batch_interp import curve


@lru_cache(None)
def boundary(db, n, low):
    keys, vals, _, _ = curve.slice_for(db, n)
    window = list(zip(keys, vals))
    window = window[:8] if low else window[-8:]
    slope = max(0., median((y2-y1)/(x2-x1) for (x1,y1),(x2,y2) in combinations(window, 2)))
    x, y = window[0 if low else -1]
    # Preserve a nonnegative fixed cost, including at hypothetical Q=0.
    return x, y, min(slope, .9*y/x)


def lookup(db, n, q):
    r = curve.lookup(db, n, q)
    keys, _, _, blocked = curve.slice_for(db, n)
    if not n <= q <= db.config["runtime_row_limit"] or q in blocked:
        return dict(r, status="unsupported", time_ms=None, anchors=[], reason="invalid_or_blocked")
    if r["status"] != "unsupported" or len(keys)<2 or keys[0] <= q <= keys[-1]:
        return r
    low = q < keys[0]
    x, y, s = boundary(db, n, low)
    if any(min(q,x)<=v<=max(q,x) for v in blocked):
        return r
    return dict(r, status="edge_low" if low else "edge_high", time_ms=y+(q-x)*s,
                reason=None, anchors=[(n,x)])


def no_clock(menus, cap):
    """Same-batch curve absent: use gain per added row, without quoting latency."""
    chosen = [min(m,key=lambda a:(a.rows,-a.gain,a.offer)) for m in menus]
    used = sum(a.rows for a in chosen)
    assert used <= cap
    offers = []
    for i,(a,m) in enumerate(zip(chosen,menus)):
        for b in m:
            if b.rows>a.rows and b.gain>a.gain:
                offers.append((-(b.gain-a.gain)/(b.rows-a.rows),i,b.offer,b))
    for _,i,_,b in sorted(offers,key=lambda x:x[:3]):
        a=chosen[i]
        if b.gain>a.gain and b.rows>a.rows and used+b.rows-a.rows<=cap:
            used+=b.rows-a.rows
            chosen[i]=b
    return chosen
