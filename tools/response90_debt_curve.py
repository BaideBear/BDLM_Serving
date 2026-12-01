"""Test one extra pre-decision feature against the frozen first-step rate curve."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from math import fsum, isclose, sqrt
from pathlib import Path

from bdlm_serving.methods.t2t.first_step_curve import DEBT_MIN_QUESTIONS, debt_band
from tools.response90_empirical import SEALED, decisions
from tools.response90_question_holdout import labels
from tools.response90_summary import BASE


def collect(model, root, index):
    hist, orig = defaultdict(Counter), set()
    for i, old, path, mode, phase, _, row, _, bills in decisions(model, root, index):
        if old:
            orig.add(i)
        st = row["state"]
        head = st["head"] if isinstance(st["head"], dict) else st
        for target, y in labels(bills):
            group = debt_band(head["D"], BASE[model][-1], target)
            hist[(target, mode, phase), group, i, path][y] += 1
    if len({i for _, _, i, _ in hist}) != 90 or len(orig) != 30:
        raise ValueError("missing frozen questions")
    return hist, orig


def summarize(hist, orig):
    totals = defaultdict(lambda: defaultdict(Counter))
    for (cell, band_name, i, _), h in hist.items():
        sufficient = dict(n=sum(h.values()), y=fsum(v*n for v, n in h.items()))
        for group in ("all", band_name):
            totals[cell, group][i].update(sufficient)

    @lru_cache(None)
    def mean(cell, group, exclude):
        values = [s["y"]/s["n"] for i, s in totals[cell, group].items() if i != exclude]
        return (fsum(values)/len(values) if values else None), len(values)

    losses = defaultdict(lambda: defaultdict(Counter))
    for (cell, band_name, held, path), h in hist.items():
        target, _, _ = cell
        parent, p_count = mean(cell, "all", held)
        split, s_count = mean(cell, band_name, held)
        if not p_count:
            raise ValueError("unseen parent in the sealed holdout")
        fallback = s_count < DEBT_MIN_QUESTIONS
        if fallback:
            split = parent
        n = sum(h.values())
        l = Counter(n=n, fallback=n*int(fallback), nonzero=n-h[0])
        for name, pred in (("parent", parent), ("debt", split)):
            l[name+"_ae"] = fsum(count*abs(y-pred) for y, count in h.items())
            l[name+"_se"] = fsum(count*(y-pred)**2 for y, count in h.items())
        for test_path in ("all", path):
            losses[target, test_path][held].update(l)

    scores = []
    for (target, path), questions in sorted(losses.items()):
        for cohort in ("full90", "original30", "new60"):
            cases = [v for i, v in questions.items()
                     if cohort == "full90" or (i in orig) == (cohort == "original30")]
            if not cases:
                continue
            def metric(key):
                return fsum(v[key]/v["n"] for v in cases)/len(cases)
            def sign(v):
                delta = (v["debt_se"]-v["parent_se"])/v["n"]
                return 0 if abs(delta) < 1e-10 else (1 if delta > 0 else -1)
            direction = Counter(map(sign, cases))
            scores.append(dict(cohort=cohort, path=path, low_q=target[0], q=target[1], questions=len(cases),
                               states=sum(v["n"] for v in cases), nonzero=sum(v["nonzero"] for v in cases),
                               fallback=sum(v["fallback"] for v in cases),
                               parent_rmse=sqrt(metric("parent_se")), debt_rmse=sqrt(metric("debt_se")),
                               parent_mae=metric("parent_ae"), debt_mae=metric("debt_ae"),
                               better_mse=direction[-1], tied_mse=direction[0], worse_mse=direction[1]))
    estimates = []
    for (cell, group), qs in sorted(totals.items()):
        target, mode, phase = cell
        avg, support = mean(cell, group, None)
        estimates.append(dict(low_q=target[0], q=target[1], mode=mode, phase=phase, band=group,
                              questions=support, states=sum(v["n"] for v in qs.values()),
                              question_mean=avg))
    return scores, estimates


def reconcile(scores, reference):
    key = lambda x: (x["cohort"], int(x["low_q"]), int(x["q"]))
    baseline = {key(r): r for r in reference if r["method"] == "mode_phase"}
    check = [r for r in scores if r["cohort"] != "new60" and r["path"] == "all"]
    if set(baseline) != {key(r) for r in check}:
        raise ValueError("target mismatch with frozen holdout")
    for r in check:
        ref = baseline[key(r)]
        if (any(int(ref[k]) != r[k] for k in ("questions", "states"))
                or int(ref["nonzero_states"]) != r["nonzero"]
                or not all(isclose(float(ref[k]), r["parent_"+k], abs_tol=1e-10, rel_tol=1e-10)
                           for k in ("mae", "rmse"))):
            raise ValueError(f"parent does not reproduce frozen holdout: {key(r)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEALED)
    for k in ("root", "index", "reference", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    scores, cells = summarize(*collect(a.model, a.root, a.index))
    with a.reference.open() as f:
        reconcile(scores, csv.DictReader(f))
    a.output.mkdir(exist_ok=False)
    for name, rows in (("scores", scores), ("cells", cells)):
        with (a.output/(name+".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", *rows[0]], lineterminator="\n")
            w.writeheader()
            w.writerows(dict(model=a.model, **r) for r in rows)


if __name__ == "__main__":
    main()
