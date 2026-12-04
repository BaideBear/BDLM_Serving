from dataclasses import replace
from os import environ
from types import SimpleNamespace

import pytest

from bdlm_serving.runtime.mixedq_budget_input import (
    BudgetGrant, BudgetTrace, BudgetVector, InvalidBudgetVector, OrderedBudgetVector, ReadyBudget, align_vector,
    validate_ordered_vector,
)


TIERS = (4, 8, 16, 32, 64)
READY = (ReadyBudget("a", 1, 8, True), ReadyBudget("b", 0, 16, False))
GRANTS = (BudgetGrant("b", 0, 16), BudgetGrant("a", 1, 64))


def test_wave_binds_rid_and_state_revision_in_active_order():
    assert align_vector(5, READY, BudgetVector(5, GRANTS), TIERS) == GRANTS[::-1]
    for invalid in (BudgetVector(4, GRANTS), BudgetVector(5, GRANTS[:1]),
                    BudgetVector(5, (GRANTS[0], GRANTS[0])),
                    BudgetVector(5, (GRANTS[0], replace(GRANTS[1], revision=0))),
                    BudgetVector(5, (replace(GRANTS[0], q=64), GRANTS[1]))):
        with pytest.raises(InvalidBudgetVector):
            align_vector(5, READY, invalid, TIERS)


def test_replay_indexes_each_request_revision_and_requires_explicit_2b_head_only_permission():
    source = BudgetTrace({"a": dict(prefix=[32, 4], after=16),
                          "b": dict(prefix=[], after=64, permit_head_only_2b=True)}, TIERS)
    grants = align_vector(9, READY, source(9, READY), TIERS)
    assert [g.q for g in grants] == [4, 64]
    assert grants[1].permit_head_only_2b
    ready = tuple(replace(r, revision=r.revision+1) for r in READY)
    assert [g.q for g in align_vector(10, ready, source(10, ready), TIERS)] == [16, 64]
    assert source.max_offer("a") == 32
    assert source.max_offer("b") == 64
    with pytest.raises(InvalidBudgetVector, match="no external budget trace"):
        source(10, (replace(READY[0], rid="missing"),))
    with pytest.raises(InvalidBudgetVector, match="no external budget trace"):
        source.max_offer("missing")


@pytest.mark.parametrize("native", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not environ.get("MIXEDQ_NATIVE_QUOTE_TEST"),
                                               reason="native quote library was not built")),
])
def test_ordered_budget_checks_generation_roster_revisions_and_live_2b(native):
    from bdlm_serving.runtime.mixedq_native_planner import load_native_budget_validator

    validator = (load_native_budget_validator(environ["MIXEDQ_NATIVE_QUOTE_TEST"]) if native else None)
    def request(rid, revision, can_use_2b):
        return SimpleNamespace(state=SimpleNamespace(
            spec=SimpleNamespace(request_id=rid), ctrl=SimpleNamespace(version=revision), may_execute_2b=can_use_2b))

    def unexpected_2b():
        pytest.fail("a small offer checked the 2B gate")

    ready = (request("a", 1, lambda: True), request("b", 0, unexpected_2b))
    a, b = ("a", 1, 64), ("b", 0, 16)
    vector = OrderedBudgetVector(5, (a, b))
    for roster in (ready, list(ready)):
        assert validate_ordered_vector(5, roster, vector, TIERS, native_validator=validator) == [64, 16]
    for invalid in (OrderedBudgetVector(4, (a, b)), OrderedBudgetVector(5, (b, a)),
                    OrderedBudgetVector(5, (a,)), OrderedBudgetVector(5, (a, a)),
                    OrderedBudgetVector(5, (("a", True, 64), b)),
                    OrderedBudgetVector(5, (a, ("b", 0, 2))),
                    OrderedBudgetVector(5, (a, ["b", 0, 16]))):
        with pytest.raises(InvalidBudgetVector):
            validate_ordered_vector(5, ready, invalid, TIERS, native_validator=validator)
    ready[0].state.may_execute_2b = lambda: False
    with pytest.raises(InvalidBudgetVector, match="2B cannot execute"):
        validate_ordered_vector(5, ready, vector, TIERS, native_validator=validator)
