from dataclasses import replace
from types import SimpleNamespace

from bdlm_serving.methods.t2t.budget_family import Plan
from experiments.t2t.serving_slots.llada_staged_first_block import staged_first_block


class Bank:
    def __init__(self, last_end, initialized):
        self.last_end = last_end
        self.initialized = set(initialized)


def req(*, last_end, initialized, head=0, masks=(0,1,2,3), q=8, mask=-1):
    x = {p: (mask if p in masks or p >= last_end else 100+p)
         for p in range(128)}
    return SimpleNamespace(head=head, origin=0, end=128, q_budget=32, mask_id=mask,
                           x={0: x}, bank=Bank(last_end, initialized),
                           engine=SimpleNamespace(q_budget=32),
                           _staged_coverage_q=q)


def test_replaces_optional_warm_seats_with_earliest_cold_rows():
    r = req(last_end=34, initialized=set(range(34)), masks={0,1,2,3})
    plan = Plan((0,1,2,3,4,5,6,7), (), (), (0,1,2,3), (4,5,6,7), False)
    sampled = (0,1,2,3,4,5,6,7)
    new_plan, new_sampled, evidence = staged_first_block(r, plan, sampled, q=8)
    assert new_plan.rows == (0,4,5,6,7,34,35,36)
    assert new_plan.prefix == () and new_plan.cold == (34,35,36)
    assert set(new_plan.mask) == {0}
    assert set(new_sampled) == set(new_plan.rows)
    assert evidence["continuity_seat"] == 0
    assert evidence["removed_optional_warm"] == (1,2,3)
    assert evidence["added_cold"] == (34,35,36)


def test_no_optional_warm_or_cold_rows_is_noop():
    r = req(last_end=36, initialized=set(range(36)), masks={0})
    plan = Plan((0,), (), (), (0,), (), False)
    assert staged_first_block(r, plan, plan.rows, q=8)[2] is None
    r = req(last_end=64, initialized=set(range(64)), masks={0,1,2,3})
    plan = Plan((0,1,2,3,4,5), (), (), (0,1,2,3), (4,5), False)
    assert staged_first_block(r, plan, plan.rows, q=8)[2] is None


def test_missing_debt_or_insufficient_cold_rows_is_noop():
    r = req(last_end=34, initialized=set(range(34)))
    plan = Plan((0,1,2,3,4,5,6,7), (8,9), (), (0,1), (4,5,6,7), False)
    assert staged_first_block(r, plan, plan.rows, q=8)[2] is None
    r = req(last_end=63, initialized=set(range(63)))
    plan = Plan((0,1,2,3,4,5,6,7), (), (), (0,1,2,3), (4,5,6,7), False)
    assert staged_first_block(r, plan, plan.rows, q=8)[2] is None
