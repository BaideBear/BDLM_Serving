from itertools import product
from math import isclose
from random import Random

from bdlm_serving.runtime.mixedq_budget_solver import Action, solve, solve_priced
from bdlm_serving.methods.t2t.mud_response import MUDResponse


def test_dp_matches_exhaustive_search_with_phase_cost_and_holes():
    menus = (
        (Action(4, 3, 2.), Action(8, 8, 5.), Action(64, 8, 8., 1)),
        (Action(4, 4, 1.), Action(8, 8, 4.), Action(32, 12, 7.)),
        (Action(64, 5, 0., 2),),
    )
    queried = set()

    def lookup(rows, flags):
        assert (rows, flags) not in queried
        queried.add((rows, flags))
        if rows in (15, 17):
            return dict(status="unsupported")
        return dict(status="exact", time_ms=rows/10 + (2 if flags & 1 else 0))

    decision, coverage = solve(menus, row_limit=22, lookup=lookup)
    reach = set()
    expected = []
    for candidate in product(*menus):
        rows = sum(a.rows for a in candidate)
        flags = candidate[0].flags | candidate[2].flags
        if rows <= 22:
            reach.add((rows, flags))
            if rows not in (15, 17):
                expected.append(sum(a.gain for a in candidate)/(rows/10+(2 if flags & 1 else 0)))
    assert queried == reach
    assert isclose(decision.gain/decision.time_ms, max(expected))
    assert sum(a.rows for a in decision.actions) == decision.rows
    assert coverage["unsupported"] == 2


def test_outside_time_support_has_no_optimal_offer():
    menus = ((Action(32, 5, 2.),),)
    assert solve(menus, row_limit=4, lookup=None) == (None, {"over_capacity": 1})
    assert solve(menus, row_limit=5, lookup=lambda *_: {"status": "unsupported"}) == (
        None, {"unsupported": 1})


def test_bounded_solver_preserves_tied_parent_after_pruning_a_phase():
    menus = (
        (Action(4, 3, 0., 2), Action(8, 1, 0., 1)),
        (Action(4, 1, 0., 1), Action(8, 1, 0., 2)),
        (Action(4, 1, 0., 2),),
    )
    decision, _ = solve(menus, row_limit=4, lookup=lambda *_: {"status": "exact", "time_ms": 1.})
    assert tuple(a.offer for a in decision.actions) == (8, 8, 4)


def test_bounded_solver_matches_full_row_scan_with_ties_and_holes():
    rng = Random(12)
    for _ in range(75):
        menus = tuple(tuple(Action(2**i, rng.randint(1, 12), float(rng.randrange(4)), rng.randrange(4))
                            for i in range(rng.randint(1, 5))) for _ in range(rng.randint(1, 7)))
        limit = rng.randint(1, 60)

        def execute(bound_rows):
            queries = []

            def lookup(rows, flags):
                queries.append((rows, flags))
                return {"status": "unsupported"} if rows % 4 == 0 else {
                    "status": "exact", "time_ms": rows / 7 + (flags & 1),
                }

            result = solve(menus, row_limit=limit, lookup=lookup, bound_rows=bound_rows)
            return result, queries

        assert execute(True) == execute(False)


def test_price_boundary_repair_selects_some_of_a_tied_group():
    menus = ((Action(4, 2, 1.), Action(8, 5, 3.)),) * 4
    charged = []

    def lookup(rows, flags):
        assert rows <= 14
        charged.append((rows, flags))
        return {"status": "exact", "time_ms": 2.} if rows == 14 else {"status": "unsupported"}

    decision, coverage = solve_priced(menus, row_limit=14, lookup=lookup)
    assert decision.rows == 14 and decision.gain == 8.
    assert tuple(a.offer for a in decision.actions) == (8, 8, 4, 4)
    assert len(charged) == len(set(charged))
    assert coverage["exact"] == 1


def test_price_compares_time_support_for_two_phases_at_the_same_cost():
    menus = ((Action(4, 4, 3.), Action(8, 4, 4., 1)), (Action(4, 2, 0., 2),))

    def lookup(rows, flags):
        assert rows == 6
        return {"status": "exact", "time_ms": 1.} if flags == 2 else {"status": "unsupported"}

    decision, coverage = solve_priced(menus, row_limit=6, lookup=lookup)
    assert solve_priced(menus, row_limit=6, lookup=lookup, pack_records=True) == (decision, coverage)
    assert decision.actions == (menus[0][0], menus[1][0])
    assert decision.flags == 2 and coverage == {"exact": 1, "unsupported": 1}


def test_price_can_consider_more_rows_when_a_faster_cell_has_lower_gain():
    menus = ((Action(4, 4, 4.), Action(8, 8, 3.)),)
    decision, _ = solve_priced(
        menus, row_limit=8, lookup=lambda rows, _: {"status": "exact", "time_ms": 2. if rows == 4 else 1.})
    assert decision.actions == (menus[0][1],)
    assert solve_priced(menus, row_limit=3, lookup=None) == (None, {"over_capacity": 1})
    assert solve_priced(menus, row_limit=4, lookup=lambda *_: {"status": "unsupported"}) == (
        None, {"unsupported": 1})


def test_tpf_2b_uses_only_paired_states_with_no_nearby_witness():
    def row(n, observed):
        return [0, 0, [32, 0, 0, n], None, "", "", None,
                [[m, 1, 0] for m in observed]]

    data = dict(model="llada21", B=32, index_sha256="example", paths=[
        [0, "native", "a", "frozen90", "eos", [row(0, [1, 2, 3, 4]), row(0, [1, 2, 3, 6, 12])]],
        [1, "flow_w2", "a", "frozen90", "eos", [row(0, [2, 3, 4, 20])]],
        [90, "native", "a", "extension90", "eos", [row(1, [1, 2, 3, 50, 60])]],
    ])
    model = MUDResponse(data, model="llada21", index_sha256="example")
    result = model.estimate(32, 32, 0, 64)
    assert result["m2t"] == 12
    assert result["near"] == 0
    assert result["pool_questions"] == 1
    assert model.estimate(0, 0, 0, 32)["pool_questions"] == 2
