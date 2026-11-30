#!/usr/bin/env python3
"""Qualification check for native receipts: shared joint audit + Q64 coverage.

Rules come from llada_joint_audit (issues/head_mark). On top of zero problems,
task 0 must contain at least one AFFECTED scan: previous decision had M>0, this
decision has M==0, and a real Q64 double-block arm (phase refresh_joint/
dense_joint, rows == expected head+tail set, Q == that size). Zero such scans
is a failure, never a silent pass.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llada_joint_audit import head_mark, issues


def expected_rows(head, origin, cap, B=32):
    return set(range(max(origin, head), min(origin + cap, head + 2 * B)))


def ledger_issues(a, head, origin, B=32):
    """Retirement must promote the admitted successor, and edits block retirement."""
    errors, ret = [], set(a.get("retired") or [])
    if head in ret:
        if not a.get("done") and (head + B) not in set(a.get("promoted") or []):
            errors.append("llada_head_retired_without_promotion")
        if [r for r, _o, _n in (a.get("updates") or []) if max(origin, head) <= r < head + B]:
            errors.append("llada_retired_with_head_edit")
    return errors


def check(path):
    rows = [json.loads(l) for l in open(path)]
    head0 = rows[0]
    origin, cap = head0.get("prompt_rows"), head0.get("cap")
    prev, problems, q64, decisions, affected = None, [], 0, 0, 0
    for r in rows:
        if r.get("kind") != "decision" or r.get("terminal") or r.get("skip"):
            continue
        decisions += 1
        problems += [f"d{r['decision']}: {e}" for e in issues(r, origin, cap, prev)]
        start, m = head_mark(r)
        exp = expected_rows(start, origin, cap)
        arms = [a for a in r.get("scan") or [] if a.get("offer") == 64]
        q64 += len(arms)
        if prev is not None and prev[1] > 0 and m == 0:
            good = [a for a in arms
                    if a.get("phase") in ("dense_joint", "refresh_joint")
                    and a.get("Q") == len(exp)
                    and isinstance(a.get("selected_rows"), list)
                    and set(a["selected_rows"]) == exp]
            if good:
                affected += 1
                problems += [f"d{r['decision']}: {e}" for a in good
                             for e in ledger_issues(a, start, origin)]
        prev = (start, m)
    if affected == 0:
        problems.append("llada_no_affected_q64_refresh_scan")
    return dict(file=str(path), mask_id=head0.get("mask_id"),
                tape_source=head0.get("tape_source"), decisions=decisions,
                q64_arms=q64, affected_q64_refresh=affected, problems=problems)


def self_test():
    B, origin, cap = 32, 58, 512
    exp = expected_rows(32, origin, cap)
    arm = dict(offer=64, phase="refresh_joint", Q=len(exp), selected_rows=sorted(exp))
    good = [dict(kind="decision", path="native", decision=0, menu=[4, 8, 16, 32, 64],
                 state=dict(head=32, M=6), gate={}, mother=dict(F=1, Q=32), scan=[arm]),
            dict(kind="decision", path="native", decision=1, menu=[4, 8, 16, 32, 64],
                 state=dict(head=32, M=0), gate={}, mother=dict(F=1, Q=32), scan=[arm])]
    assert head_mark(good[0]) == (32, 6) and head_mark(good[1]) == (32, 0)
    assert len(exp) == 38, exp
    ok = dict(offer=64, phase="dense_joint", Q=38, selected_rows=sorted(exp),
              retired=[32], promoted=[64], updates=[], done=False)
    no_prom = dict(ok, promoted=[])
    edited = dict(ok, updates=[[58, 156895, 1]])
    assert not ledger_issues(ok, 32, origin)
    assert "llada_head_retired_without_promotion" in ledger_issues(no_prom, 32, origin)
    assert "llada_retired_with_head_edit" in ledger_issues(edited, 32, origin)
    print("self-test ok: expected rows 38 for prompt residue, head_mark (32,6)->(32,0)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        self_test()
        sys.exit(0)
    rc = 0
    for f in sys.argv[1:]:
        d = check(f)
        print(json.dumps(d))
        rc |= 1 if d["problems"] else 0
    sys.exit(rc)
