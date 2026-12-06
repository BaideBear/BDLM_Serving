"""A single historical decoder-time slice per exact active batch."""
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from math import ceil, inf
from statistics import median


@lru_cache(None)
def slice_for(db, n):
    samples = defaultdict(list)
    for (ctx, phase), rows in db._cells.items():
        if ctx == "prompt32" and phase in ("head", "joint"):
            for q, cell in rows.get(n, {}).items():
                samples[q].append(cell["iter"]["p50_ms"])
    keys = sorted(samples)
    vals = [median(samples[k]) for k in keys]
    residuals = []
    for i in range(1, len(keys)-1):
        w = (keys[i]-keys[i-1])/(keys[i+1]-keys[i-1])
        residuals.append(vals[i]-((1-w)*vals[i-1]+w*vals[i+1]))
    diffs = sorted(abs(x-y) for i, x in enumerate(residuals) for y in residuals[i+1:i+9])
    err = diffs[ceil(.95*len(diffs))-1] if len(diffs) >= 10 else inf
    blocked = {q for entries in db._blocked.values() for b, q in entries if b == n}
    return keys, vals, err, blocked


def lookup(db, n, q):
    keys, vals, _, blocked = slice_for(db, n)
    i = bisect_left(keys, q)
    value = None
    status, anchors = "unsupported", []
    if i < len(keys) and keys[i] == q and q not in blocked:
        value, status, anchors = vals[i], "exact", [(n, q)]
    elif 0 < i < len(keys) and not any(keys[i-1] <= v <= keys[i] for v in blocked):
        l, r = keys[i-1:i+1]
        value, status = vals[i-1]+(q-l)/(r-l)*(vals[i]-vals[i-1]), "interp_S"
        anchors = [(n, l), (n, r)]
    return dict(time_ms=value, status=status, anchors=anchors, context="prompt32",
                phase="budget_slice", reason=None if value is not None else "no_fixed_batch_bracket")
