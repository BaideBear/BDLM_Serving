"""Condition block-local progress and paid row counts on the existing response state."""
import argparse
from collections import Counter, defaultdict
import csv
from math import fsum
from pathlib import Path

from tools.response90_empirical import SEALED, decisions, summary
from tools.response90_joint_work import block_arm, require
from tools.response90_question_holdout import evaluate


FIELDS = ("q", "sample", "m2t", "revoked", "t2t", "net")
ROLES = ("head", "tail")
METRICS = tuple(role+"_"+k for role in ROLES for k in FIELDS)


def arm_counts(model, header, row, q, arm, bill):
    b = summary.BASE[model][-1]
    head = row["state"]["head"]
    h = head["start"] if isinstance(head, dict) else head
    result = Counter()
    if model == "gemma":
        events, details = arm["events"], arm["details"]
        require(len(events) == len(details) == bill["decoder_f"], "unmatched decoder calls")
        work = ((dict(events=[e], details=[d]), summary.gemma_audit.event_bill([e]))
                for e, d in zip(events, details))
    else:
        work = ((arm, bill),)
    for event, cost in work:
        blocks = block_arm(model, b, h, row, event, cost, header["mask_id"])
        for role, part in zip(ROLES, blocks):
            for k in FIELDS[:-1]:
                result[role+"_"+k] += len(part[k])
            result[role+"_net"] += len(part["m2t"])-len(part["revoked"])
    require(sum(result[r+"_q"] for r in ROLES) == bill["decoder_q"], "lost physical Q across calls")
    require(q > b or not result["tail_q"], "head-only arm paid for successor")
    return result


def delta(values, b):
    lo, hi = values[b], values[2*b]
    return {k: hi[k]-lo[k] for k in ("head_net", "tail_net", "head_q", "tail_q")}


def reduce_groups(groups):
    for (cohort, mode, phase, q), cases in sorted(groups.items()):
        n = sum(x["states"] for x in cases.values())
        a = dict(cohort=cohort, mode=mode, phase=phase, q=q, questions=len(cases), states=n)
        for k in METRICS:
            a[k+"_total"] = sum(x[k] for x in cases.values())
            a[k+"_qmean"] = fsum(x[k]/x["states"] for x in cases.values())/len(cases)
        yield a


def collect(model, root, manifest):
    groups = defaultdict(lambda: defaultdict(Counter))
    hist, orig = defaultdict(Counter), set()
    for i, old, _, mode, phase, header, row, arms, bills in decisions(model, root, manifest):
        if old:
            orig.add(i)
        values = {q: arm_counts(model, header, row, q, arm, bills[q]) for q, arm in arms.items()}
        for cohort in (("full90", "original30") if old else ("full90",)):
            for q, v in values.items():
                acc = groups[cohort, mode, phase, q][i]
                acc.update(v)
                acc["states"] += 1
        b = summary.BASE[model][-1]
        if 2*b in values:
            for k, d in delta(values, b).items():
                hist[i, mode, phase, (k, 2*b)][d] += 1
    scores = []
    for r in evaluate(hist, orig):
        r["target"] = r.pop("low_q")
        scores.append(r)
    return list(reduce_groups(groups)), scores


def save(path, model, rows):
    with path.open("x") as f:
        writer = csv.DictWriter(f, ["model", *rows[0]], lineterminator="\n")
        writer.writeheader()
        writer.writerows(dict(model=model, **r) for r in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEALED)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path, help="existing fresh directory; never overwrite")
    a = p.parse_args()
    table, scores = collect(a.model, a.root, a.manifest)
    save(a.output/"block-curve.csv", a.model, table)
    save(a.output/"block-gain-holdout.csv", a.model, scores)
