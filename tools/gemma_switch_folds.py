"""Fit per-question held-out lookup tables using only archived one-decision probes."""
import argparse
from collections import defaultdict
import json
from math import fsum
from pathlib import Path

from experiments.t2t.serving_slots.response90.gemma_switch_policy import TARGETS, cell_key
from tools.response90_closing_curve import audit
from tools.response90_empirical import SEALED


def build(obs):
    totals = defaultdict(lambda: defaultdict(lambda: [0., 0]))
    for i, _, (lo, hi, mode, phase), band, action, _, y, _ in obs:
        if (lo, hi) not in TARGETS:
            continue
        for n, g in (("parent", ""), ("band", band), ("action", action)):
            if g is not None:
                x = totals[cell_key(lo, hi, mode, phase, n, g)][i]
                x[0] += y
                x[1] += 1
    panel = set().union(*(set(xs) for xs in totals.values()))
    if panel != set(range(90)):
        raise ValueError("incomplete training panel")
    folds = {str(i): {} for i in sorted(panel)}
    for key, qs in totals.items():
        for i in panel:
            means = [s/n for j, (s, n) in qs.items() if j != i]
            if means:
                folds[str(i)][key] = [fsum(means)/len(means), len(means)]
    return dict(schema="gemma-close-loqo-v1", training_index=SEALED["gemma"], folds=folds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "index", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    x, _ = audit("gemma", a.root, a.index, None, None)
    with a.out.open("x") as f:
        json.dump(build(x), f, separators=(",", ":"), sort_keys=True, allow_nan=False)
