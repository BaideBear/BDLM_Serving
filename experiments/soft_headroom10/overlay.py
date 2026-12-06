"""Post-process a successful soft-budget decision; never replace a fallback."""
from collections import Counter
from functools import lru_cache
from math import ceil, inf, isfinite
from pathlib import Path
from statistics import median
import json
import os

CFG = json.loads(Path(__file__).with_name("settings.json").read_text())
MODE = os.environ.get("MIXEDQ_HEADROOM_ARM", "control")
assert MODE in CFG["arms"]
REUSE_FRONTIER = os.environ.get("MIXEDQ_REUSE_FRONTIER") == "1"


@lru_cache(None)
def error(db, ctx, phase, n):
    # Pair leave-one-Q-out residuals inside the same measured concurrency/phase.
    cells = db._cells.get((ctx, phase), {}).get(n, {})
    pts = sorted((s, c["iter"]["p50_ms"]) for s, c in cells.items())
    residual = []
    for (l, x), (s, y), (r, z) in zip(pts, pts[1:], pts[2:]):
        residual.append(y - (x + (z-x)*(s-l)/(r-l)))
    diffs = sorted(abs(a-b) for k, a in enumerate(residual) for b in residual[k+1:k+9])
    if len(diffs) < 10:
        return inf
    return diffs[ceil(.95*len(diffs))-1]


def apply(policy, traces, receipt, menus):
    receipt["hr"] = hr = dict(arm=MODE, margin=CFG["decoder_latency_margin"],
                               base_q=sum(x["quoted_rows"] for x in traces), changed=0)
    hr["lookup"] = (receipt.get("predicted_iter") or {}).get("status", "unsupported")
    if MODE == "control" or receipt["fallback_reason"] or menus is None:
        return
    t0 = receipt["predicted_iter"]
    row_lookup = getattr(policy, "edge_runtime_lookup", None) if REUSE_FRONTIER else None
    counts = Counter()
    base = []
    for m, tr in zip(menus, traces, strict=True):
        a, = [x for x in m if x.offer == tr["offer"]]
        base.append(a)
        if row_lookup is None:
            counts[a.flags] += 1
    rows0 = hr["base_q"]
    margin = CFG["decoder_latency_margin"] * t0["time_ms"]
    phys = policy.db.config["runtime_row_limit"]
    band0 = t0["phase"]
    db = policy.closing_db if t0["context"] == "live_fifo" else policy.db
    from experiments.fixed_batch_interp.curve import slice_for
    e = slice_for(db, policy.n)[2]
    if not isfinite(e) or e > margin:
        hr["reason"] = "uncalibrated_or_no_slack"
        return
    last = getattr(policy, "_hr_last", {})
    tick = getattr(policy, "_hr_tick", 0) + 1
    policy._hr_tick = tick
    # Multiple frontiers: adjacent actions, two-tier jumps and highest legal
    # actions. Scan every prefix on each frontier, even beyond rejected points.
    best = None
    seen = 0
    ordered = ([sorted((b for b in menu if b.offer > a.offer and b.rows > a.rows),
                       key=lambda b: b.offer) for menu, a in zip(menus, base, strict=True)]
               if row_lookup is not None else None)
    for depth in (1, 2, 4):
        candidates = []
        for i, (menu, a, tr) in enumerate(zip(menus, base, traces, strict=True)):
            ups = (ordered[i] if ordered is not None else
                   sorted((b for b in menu if b.offer > a.offer and b.rows > a.rows),
                          key=lambda b: b.offer))
            if not ups:
                continue
            b = ups[min(depth, len(ups))-1]
            g = b.gain-a.gain
            if g < 0 or (g == 0 and MODE != "include_zero"):
                continue
            candidates.append((-g, last.get(tr["rid"], -1), i, b))
        candidates.sort()
        counts1 = counts.copy()
        rows = rows0
        gain = 0.
        for j, (ng, _, i, b) in enumerate(candidates):
            a = base[i]
            rows += b.rows-a.rows
            if rows > phys:
                break
            gain -= ng
            if row_lookup is not None:
                t = row_lookup(rows)
            else:
                counts1[a.flags] -= 1
                counts1[b.flags] += 1
                flags = 0
                for f, k in counts1.items():
                    if k: flags |= f
                t = policy.lookup(rows, flags)
            if t["status"] == "unsupported" or t["phase"] != band0:
                continue  # no cross-phase difference-error calibration
            seen += 1
            d = t["time_ms"] - t0["time_ms"] + e
            rank = d, gain, rows
            if d <= margin and (best is None or rank > best[0]):
                best = rank, candidates, j+1, t
    hr.update(checked=seen, error_ms=e, base_ms=t0["time_ms"])
    if best is None:
        return
    (d, gain, rows), options, k, t = best
    for ng, _, i, a in options[:k]:
        tr = traces[i]
        last[tr["rid"]] = tick
        tr.update(offer=a.offer, quoted_rows=a.rows, predicted_m2t=a.gain)
    policy._hr_last = {tr["rid"]: last[tr["rid"]] for tr in traces if tr["rid"] in last}
    hr.update(changed=k, zero=sum(ng == 0 for ng, *_ in options[:k]),
              upper_fraction=d/t0["time_ms"], picked_ms=t["time_ms"], gain=gain, actual_q=rows)
    receipt.update(predicted_iter=t, soft_row_overrun=max(0, rows-policy.row_target))
