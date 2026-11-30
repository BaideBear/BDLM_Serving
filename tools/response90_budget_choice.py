"""Held-question decision audit: select among measured siblings without advancing the mother."""
import argparse
from collections import Counter, defaultdict, namedtuple
from functools import lru_cache
from math import fsum
from pathlib import Path
import csv
import sys

from tools.response90_block_curve import arm_counts
from tools.response90_empirical import SEALED, decisions


Arm = namedtuple("Arm", "n f q head tail t2t encq tail_q tail_sample status", defaults=(0,0,None))
State = namedtuple("State", "i orig mode phase arms")
CELL_FIELDS = ("cohort cap mode phase selected questions states cap_q selected_q cap_tail_q "
               "selected_tail_q cap_tail_sample selected_tail_sample same_rate fewer_q violations "
               "same_dN same_f same_encoder_q known_status both_done both_ready status_differs").split()


def cmp_rate(a, b):
    return a.n*b.f - b.n*a.f


def violation(a, b):
    return (cmp_rate(a, b) < 0 or a.q > b.q or a.f > b.f or a.head < b.head or a.tail < b.tail)


def load(model, root, manifest):
    states = []
    for i, orig, _, mode, phase, header, row, arms, bills in decisions(model, root, manifest):
        menu = {}
        for q, v in bills.items():
            work = arm_counts(model, header, row, q, arms[q], v)
            menu[q] = Arm(v["dN"], v["decoder_f"]+(v["encoder_f"] or 0), v["decoder_q"],
                          work["head_net"], work["tail_net"], v["t2t"], v["encoder_q"],
                          work["tail_q"], work["tail_sample"], arms[q].get("final_status"))
        states.append(State(i, orig, mode, phase, menu))
    return states


def choose(means):
    """Maximize the measured/predicted rate; resolve numerical ties by decoder Q then nominal Q."""
    best = max(x[0] for x in means.values())
    tied = [q for q, x in means.items() if best-x[0] <= 1e-12]
    low = min(means[q][1] for q in tied)
    return min(q for q in tied if means[q][1]-low <= 1e-12)


def train(states):
    # A cap is trained on exactly its own eligible states, also for the menu-only control.
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for s in states:
        for cell in ((), (s.mode, s.phase)):
            for cap, top in s.arms.items():
                a = cells[cell, cap][s.i]
                for q, v in s.arms.items():
                    if q <= cap:
                        a[q].update(dict(n=1, rate=v.n/v.f, rows=v.q, bad=violation(v, top)))

    @lru_cache(None)
    def select(held, cell, cap):
        other = [r for j, r in cells[cell, cap].items() if j != held]
        if not other:
            return None
        menu = sorted(other[0])
        means, allowed = {}, {}
        for q in menu:
            vals = [r[q] for r in other]
            means[q] = tuple(fsum(a[k]/a["n"] for a in vals)/len(vals) for k in ("rate","rows"))
            if not any(v["bad"] for v in vals):
                allowed[q] = means[q]
        return choose(means), choose(allowed), len(other)
    return select


def guard_cells(states):
    select = train(states)
    tally, support = defaultdict(Counter), defaultdict(set)
    for s in states:
        for cap, top in s.arms.items():
            pick = select(s.i, (s.mode,s.phase), cap)
            if pick is None or pick[1] == cap:
                continue
            q = pick[1]
            a = s.arms[q]
            for c in (("full90","original30") if s.orig else ("full90",)):
                k = c, cap, s.mode, s.phase, q
                out = tally[k]
                support[k].add(s.i)
                out.update(dict(states=1, cap_q=top.q, selected_q=a.q,
                                cap_tail_q=top.tail_q, selected_tail_q=a.tail_q,
                                cap_tail_sample=top.tail_sample, selected_tail_sample=a.tail_sample,
                                same_rate=int(cmp_rate(a,top) == 0), fewer_q=int(a.q < top.q),
                                violations=int(violation(a,top)), same_dN=int(a.n == top.n),
                                same_f=int(a.f == top.f)))
                if a.encq is not None and top.encq is not None:
                    out["same_encoder_q"] += a.encq == top.encq
                if a.status is not None and top.status is not None:
                    out.update(dict(known_status=1, both_done=int(a.status == top.status == "done"),
                                    both_ready=int(a.status == top.status == "ready"),
                                    status_differs=int(a.status != top.status)))
    for (c,cap,mode,phase,q), v in sorted(tally.items()):
        yield dict(cohort=c, cap=cap, mode=mode, phase=phase, selected=q,
                   questions=len(support[c,cap,mode,phase,q]), **v)


def evaluate(states):
    select = train(states)
    groups = defaultdict(lambda: defaultdict(Counter))
    eligible = Counter()
    for s in states:
        cohorts = ("full90","original30") if s.orig else ("full90",)
        for cap, top in s.arms.items():
            for c in cohorts:
                eligible[c, cap] += 1
            local = select(s.i, (s.mode,s.phase), cap)
            if local is None:
                continue  # Identical evaluation support for all methods, no invented observations.
            menu = {q: a for q, a in s.arms.items() if q <= cap}
            static = select(s.i, (), cap)
            oracle = choose({q: (a.n/a.f, a.q) for q, a in menu.items()})
            for name, choice in (("cap",cap), ("budget_only",static[0]), ("state",local[0]),
                                 ("guard",local[1]), ("oracle",oracle)):
                v = menu[choice]
                diff = cmp_rate(v, top)
                vals = dict(n=1, rate=v.n/v.f, decoder_q=v.q, generation_f=v.f,
                            head_net=v.head, tail_net=v.tail, t2t=v.t2t,
                            downshift=int(choice < cap), lower_rate=int(diff < 0),
                            higher_rate=int(diff > 0), same_rate_less_q=int(diff == 0 and v.q < top.q),
                            lower_head=int(v.head < top.head), lower_tail=int(v.tail < top.tail),
                            more_f=int(v.f > top.f), more_q=int(v.q > top.q),
                            same_rate_lost_net=int(diff == 0 and (v.head < top.head or v.tail < top.tail)),
                            any_violation=int(violation(v, top)), different_t2t_count=int(v.t2t != top.t2t),
                            at_best_rate=int(cmp_rate(v, menu[oracle]) == 0),
                            at_best_rate_and_cost=int(cmp_rate(v, menu[oracle]) == 0 and v.q == menu[oracle].q))
                if v.encq is not None:
                    vals["encoder_q"] = v.encq
                for c in cohorts:
                    groups[c, cap, name][s.i].update(vals)
    for (c, cap, method), cases in sorted(groups.items()):
        n = sum(v["n"] for v in cases.values())
        row = dict(cohort=c, cap=cap, method=method, questions=len(cases),
                   eligible_states=eligible[c,cap], states=n)
        for key in ("rate","decoder_q","generation_f","head_net","tail_net","t2t","encoder_q"):
            present = [key in v for v in cases.values()]
            if any(present) != all(present):
                raise ValueError("mixed visibility of "+key)
            row["mean_"+key] = fsum(v[key]/v["n"] for v in cases.values())/len(cases) if all(present) else None
        for key in ("downshift","same_rate_less_q","lower_rate","higher_rate","lower_head","lower_tail",
                    "more_f","more_q","same_rate_lost_net","any_violation","different_t2t_count",
                    "at_best_rate","at_best_rate_and_cost"):
            row[key] = sum(v[key] for v in cases.values())
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEALED)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--guard-cells", action="store_true", help="audit actual guarded downshifts by state")
    args = p.parse_args()
    reducer = guard_cells if args.guard_cells else evaluate
    rows = [dict(model=args.model, **r) for r in reducer(load(args.model, args.root, args.manifest))]
    fields = ["model", *CELL_FIELDS] if args.guard_cells else list(rows[0])
    w = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
