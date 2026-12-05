from itertools import product
from math import isclose
from os import environ
from random import Random

import pytest

from bdlm_serving.runtime.mixedq_budget_solver import Action, profile_row_coordinate, solve, solve_greedy, solve_priced
from bdlm_serving.runtime.mixedq_native_planner import NativePricePlanner, NumericPriceMenus
from bdlm_serving.runtime.mixedq_stage_bias import advance_block_rounds, decoder_row_limit, stage_offer
from bdlm_serving.methods.t2t.mud_response import MUDResponse


@pytest.mark.parametrize("flag", (0, 1, 2))
def test_profile_coordinates_match_brute_force_without_a_timing_table(flag):
    generator = Random(20261206)
    for _ in range(50):
        menus = tuple(tuple(Action(q, generator.randrange(1, 10), generator.randrange(4),
                                   generator.randrange(4)) for q in (4, 8, 16, 32))
                      for _ in range(3))
        floor = sum(min(a.rows for a in menu) for menu in menus)
        cap = floor + generator.randrange(20)
        feasible = [v for v in product(*menus) if sum(a.rows for a in v) <= cap]
        objective = lambda v: (any(a.flags & flag for a in v), sum(a.rows for a in v))
        offers = profile_row_coordinate(menus, row_limit=cap, prefer_flag=flag)
        assert offers in feasible
        assert objective(offers) == max(map(objective, feasible))
        assert offers == profile_row_coordinate(menus, row_limit=cap, prefer_flag=flag)
        with pytest.raises(ValueError, match="exceeds"):
            profile_row_coordinate(menus, row_limit=floor-1, prefer_flag=flag)


def test_greedy_keeps_mandatory_rows_and_can_leave_slack_for_timedb():
    menus = ((Action(32, 5, 0., 2),),
             (Action(4, 4, 3.), Action(8, 8, 5.), Action(16, 16, 7., 1)))

    def timing(rows, flags):
        assert flags & 2
        return {"status": "exact", "time_ms": 1. if rows <= 13 else 10.}

    assert solve_greedy(menus, row_limit=8, lookup=timing) == (None, {"over_capacity": 1})
    for cap, rows in ((9, 9), (13, 13), (21, 13)):
        best, _ = solve_greedy(menus, row_limit=cap, lookup=timing)
        assert best.rows == rows and best.actions[0] == menus[0][0]
        exact, _ = solve(menus, row_limit=cap, lookup=timing)
        assert exact.gain/exact.time_ms >= best.gain/best.time_ms


def test_numeric_menus_restore_order_and_exclude_padding():
    batch = NumericPriceMenus(2)
    from struct import pack

    menu = (Action(4, 3, 2., 1), Action(8, 8, 4.))
    batch.set_menu(0, menu, b"".join(pack("=dii", a.gain, a.rows, a.flags) for a in menu).ljust(80, b"\0"))
    batch.set_menu(1, menu[:1], pack("=dii", 2., 3, 1).ljust(80, b"\0"))
    assert batch.legal_menus() == (menu, menu[:1])


def test_stage_protection_counts_paid_tail_and_preserves_2b_gate():
    assert advance_block_rounds(3, 1, head_paid=True, tail_paid=False, promotion=0) == (4, 1)
    assert advance_block_rounds(3, 1, head_paid=True, tail_paid=True, promotion=1) == (2, 0)
    assert advance_block_rounds(3, 0, head_paid=True, tail_paid=False, promotion=1) == (0, 0)
    assert advance_block_rounds(3, 1, head_paid=True, tail_paid=True, promotion=2) == (0, 0)
    assert stage_offer("off", 32, 0, 32, None, 4) == ("opening", 0)
    assert stage_offer("open1", 32, 1, 32, None, 4) == ("middle", 0)
    assert stage_offer("open2", 32, 1, 32, None, 4) == ("opening", 32)
    assert stage_offer("open1-close", 32, 4, 8, "resident", 5) == ("closing", 64)
    assert stage_offer("open1-close", 32, 4, 9, "resident", 5) == ("middle", 0)
    assert stage_offer("open1-close", 32, 4, 1, None, 4) == ("middle", 0)
    assert stage_offer("open1-close", 32, 4, 0, "eos_debt", 1) == ("mandatory", 0)
    assert stage_offer("close-only", 32, 0, 32, None, 4) == ("opening", 0)
    assert stage_offer("close-only", 32, 4, 8, "spawn", 5) == ("closing", 64)
    assert stage_offer("close-only", 32, 4, 1, None, 4) == ("middle", 0)
    assert stage_offer("close-only", 256, 3, 64, "resident", 5) == ("closing", 512)


def test_strict_stage_cap_cannot_expand_to_meet_legal_row_floor():
    assert decoder_row_limit(4096, None, None) == 4096
    assert decoder_row_limit(4096, 3072, 3072, strict=True) == 3072
    assert decoder_row_limit(4096, 3072, 3073) == 3073
    with pytest.raises(RuntimeError, match="minimum legal decoder rows 3073 exceed strict Q cap 3072"):
        decoder_row_limit(4096, 3072, 3073, strict=True)


@pytest.mark.skipif(not environ.get("MIXEDQ_NATIVE_PRICE_TEST"), reason="native price library was not built")
def test_stage_bonus_changes_only_choice_inside_cap_and_never_changes_base_gain():
    planner = NativePricePlanner(environ["MIXEDQ_NATIVE_PRICE_TEST"], bracket_only=True)
    batch = NumericPriceMenus(2, column_state=True, reuse_workspace=True)
    menu = (Action(4, 4, 2.), Action(32, 32, 1.5))
    for index in range(2):
        batch.set_menu(index, *planner._pack_menu(menu))
    original = bytes(batch.rows)

    def timing(rows, flags):
        return {"status": "exact", "time_ms": 1.}

    baseline, _ = planner.solve_numeric(batch, row_limit=36, lookup=timing)
    capped, _ = planner.solve_numeric(batch, row_limit=8, lookup=timing, preferred=[32, 0])
    biased, _ = planner.solve_numeric(batch, row_limit=36, lookup=timing, preferred=[32, 0], audit=True)
    assert baseline.offers == capped.offers == [4, 4]
    assert biased.offers == [32, 4] and biased.rows == 36 and biased.gains == [1.5, 2.]
    assert bytes(batch.rows) == original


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


@pytest.mark.skipif(not environ.get("MIXEDQ_NATIVE_PRICE_TEST"), reason="native price library was not built")
def test_native_price_preserves_ordered_candidates_and_time_support():
    planner = NativePricePlanner(environ["MIXEDQ_NATIVE_PRICE_TEST"])
    grouped = NativePricePlanner(environ["MIXEDQ_NATIVE_PRICE_TEST"], group_equivalent=True)
    unique = NativePricePlanner(environ["MIXEDQ_NATIVE_PRICE_TEST"], unique_candidates=True, profile=True)
    bracket = NativePricePlanner(environ["MIXEDQ_NATIVE_PRICE_TEST"], bracket_only=True)
    rng = Random(20261205)

    def timing(rows, flags):
        if (rows+flags) % 7 < 2:
            return {"status": "unsupported"}
        return {"status": "exact", "time_ms": 1 + rows/73 + flags/7}

    # Exhaustive auditing also compares ties and duplicate vectors before they are reduced.
    tied = ((Action(4, 1, 0.), Action(8, 4, 0.1), Action(16, 4, 0.1, 1)),)
    for f in range(4):
        for n in (1, 2, 7, 33, 256, 512):
            random_menus = tuple(tuple(Action(j, rng.choice((1, 4, 8, 16, 32, 64)),
                                              rng.choice((0., 0.1, 0.1, 1., 4., rng.random())),
                                              rng.choice((f, 0, 3)))
                                       for j in range(rng.randint(1, 5))) for _ in range(n))
            for menus in (tied*n, random_menus):
                floor = sum(min(a.rows for a in menu) for menu in menus)
                cap = sum(max(a.rows for a in menu) for menu in menus)
                for limit in (max(1, floor-1), floor, (floor+cap)//2, cap):
                    expected = solve_priced(menus, row_limit=limit, lookup=timing, pack_records=True)
                    assert planner.solve(menus, row_limit=limit, lookup=timing, audit=True) == expected
                    assert grouped.solve(menus, row_limit=limit, lookup=timing, audit=True) == expected
                    assert unique.solve(menus, row_limit=limit, lookup=timing, audit=True) == expected
                    assert bracket.solve(menus, row_limit=limit, lookup=timing, audit=True) == solve_priced(
                        menus, row_limit=limit, lookup=timing, pack_records=True, probes_per_mask=3)
    # The same numeric menu may carry different offers. Selected lane indices have to
    # map back to the original requests, including per-request capacity repair.
    alias = tuple(Action(a.offer+32, a.rows, a.gain, a.flags) for a in tied[0])
    interleaved = (tied[0], (Action(4, 1, 0., 2),), alias, tied[0], alias)*33
    for limit in (165, 260, 460, 560):
        expected = solve_priced(interleaved, row_limit=limit, lookup=timing, pack_records=True)
        assert grouped.solve(interleaved, row_limit=limit, lookup=timing, audit=True) == expected
        assert unique.solve(interleaved, row_limit=limit, lookup=timing, audit=True) == expected
        assert unique.profile_receipt["candidates"] >= unique.profile_receipt["scored_cells"]
    bigger = ((Action(128, 128, 1.0),),)
    assert planner.solve(bigger, row_limit=128, lookup=timing) == solve_priced(
        bigger, row_limit=128, lookup=timing)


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
