"""Question-held-out evaluation of frozen single-decision rate curves."""
import argparse
from collections import Counter, defaultdict
import csv
from math import fsum, sqrt
from pathlib import Path
import sys

from tools.response90_empirical import SEALED, decisions


METHODS = ("zero", "budget", "mode", "phase", "mode_phase")


def labels(bills):
    prev = None
    for q, b in sorted(bills.items()):
        n, f = b["dN"], b["decoder_f"] + (b["encoder_f"] or 0)
        if type(n) is not int or n < 0 or type(f) is not int or f <= 0:
            raise ValueError("invalid first-step bill")
        r = n/f
        yield (0, q), r
        if prev is not None:
            lo, val = prev
            yield (lo, q), r-val
        prev = (q, r)


def views(mode, phase):
    return (("budget",), ("mode", mode), ("phase", phase), ("mode_phase", mode, phase))


def build_hist(observations):
    # Discard row identity and tokens, retaining the exact distribution needed for MAE.
    hist = defaultdict(Counter)
    for i, mode, phase, bills in observations:
        for target, y in labels(bills):
            hist[i, mode, phase, target][y] += 1
    return hist


def evaluate(hist, original):
    sums = defaultdict(lambda: defaultdict(lambda: [0., 0]))
    for (i, m, p, t), h in hist.items():
        n = sum(h.values())
        total = fsum(v*k for v, k in h.items())
        for view in views(m, p):
            x = sums[t, view][i]
            x[0] += total
            x[1] += n

    scores = defaultdict(lambda: defaultdict(Counter))
    total = defaultdict(int)
    train_min = {}
    predictions = {}
    for (i, m, p, t), h in hist.items():
        n = sum(h.values())
        total[i, t] += n
        preds = {"zero": 0.}
        supports = {}
        for view in views(m, p):
            k = (i, t, view)
            if k not in predictions:
                # Exclude the held question *before* any averaging, across all mother paths.
                means = [v/nv for j, (v, nv) in sums[t, view].items() if j != i]
                predictions[k] = (fsum(means)/len(means) if means else None, len(means))
            preds[view[0]], supports[view[0]] = predictions[k]
        if preds["mode_phase"] is None:
            continue  # Identical test support for every comparator; no backfill.
        for name, pred in preds.items():
            a = scores[t, name][i]
            a.update(dict(n=n, nonzero=n-h[0], ae=fsum(k*abs(pred-y) for y, k in h.items()),
                          se=fsum(k*(pred-y)**2 for y, k in h.items())))
            if name != "zero":
                j = (t, name, i)
                train_min[j] = min(train_min.get(j, supports[name]), supports[name])

    for t in sorted({t for i, t in total}):
        for cohort in ("full90", "original30"):
            eligible = {i for i, u in total if u == t and (cohort == "full90" or i in original)}
            matched = sorted(eligible & scores[t, "budget"].keys())
            for name in METHODS:
                a = scores[t, name]
                wins = ties = losses = 0
                for i in matched:
                    diff = (a[i]["ae"]-scores[t, "budget"][i]["ae"])/a[i]["n"]
                    if abs(diff) < 1e-10:
                        ties += 1
                    elif diff < 0:
                        wins += 1
                    else:
                        losses += 1
                yield dict(cohort=cohort, low_q=t[0], q=t[1], method=name,
                           eligible_questions=len(eligible), questions=len(matched),
                           eligible_states=sum(total[i,t] for i in eligible),
                           states=sum(a[i]["n"] for i in matched),
                           nonzero_states=sum(a[i]["nonzero"] for i in matched),
                           min_train_questions=(min(train_min[t,name,i] for i in matched)
                                                if matched and name != "zero" else None),
                           mae=fsum(a[i]["ae"]/a[i]["n"] for i in matched)/len(matched) if matched else None,
                           rmse=sqrt(fsum(a[i]["se"]/a[i]["n"] for i in matched)/len(matched)) if matched else None,
                           better_vs_budget=wins, tied_vs_budget=ties, worse_vs_budget=losses)


def run(model, root, manifest):
    orig = set()

    def obs():
        for i, old, _, m, p, _, _, _, v in decisions(model, root, manifest):
            if old:
                orig.add(i)
            yield i, m, p, v

    h = build_hist(obs())  # Exhaust all verified receipts before emitting any row.
    if len({i for i, _, _, _ in h}) != 90 or len(orig) != 30:
        raise ValueError("missing frozen questions")
    return [dict(model=model, **r) for r in evaluate(h, orig)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEALED)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    rows = run(a.model, a.root, a.manifest)
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
