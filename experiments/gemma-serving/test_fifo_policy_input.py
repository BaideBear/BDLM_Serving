"""Exercise the production quote-to-planner boundary without a decoder forward."""
from importlib import import_module

fifo = import_module("experiments.gemma-serving.mixedq_fifo")
policy = import_module("experiments.gemma-serving.mixedq_policy")
quotes = import_module("experiments.gemma-serving.mixedq_quotes")


class Atlas:
    def estimate(self, m, u, d, q):
        return None if q == 256 else {"m2t": 1.}


def test_missing_gain_preserves_real_default_when_falling_back():
    projected = [quotes.Projection(32, (7,), True, 0),
                 quotes.Projection(256, tuple(range(7)), True, 2)]
    menu, default = fifo.planner_input(projected, (1, 0, 0), Atlas())
    db = policy.StaticTimeDB([policy.TimeSample(2, 64, 10.)],
                             runtime_row_limit=512, blocked=[(4, 500)])
    sel = policy.EdgeR2Policy(db, 2).plan_menus([menu], quoted_defaults=[default])
    row, = sel["actions"]
    assert (row["offer"], row["quoted_rows"], row["flags"]) == (256, 7, 2)
    assert sel["fallback_final"] == "safe_default" and "headroom" not in sel


def test_mandatory_two_block_quote_without_one_block():
    projected = [quotes.Projection(512, (530, 531), False, 3)]
    menu, default = fifo.planner_input(projected, (0, 0, 2), Atlas())
    assert menu == [default] == [policy.Action(512, 2, 0., 3)]


def test_headroom_uses_only_measured_gains_even_with_separate_default():
    projected = [quotes.Projection(q, tuple(range(q)), True, flag)
                 for q, flag in [(32, 0), (64, 1), (256, 0)]]
    menu, default = fifo.planner_input(projected, (200, 0, 1), Atlas())
    db = policy.StaticTimeDB([policy.TimeSample(1, 32, 10.), policy.TimeSample(1, 64, 10.9)],
                             calibration_errors={1: 0.}, runtime_row_limit=512)
    sel = policy.EdgeR2Policy(db, 1, row_target=32).plan_menus([menu], quoted_defaults=[default])
    row, = sel["actions"]
    assert (row["offer"], row["flags"], sel["headroom"]["zero"]) == (64, 1, 1)


def test_margin_arms_land_at_distinct_budget_levels():
    from pytest import raises
    factory = import_module("experiments.gemma-serving.mixedq_cli").margin_policy
    points = ((32, 10.), (64, 10.9), (128, 11.9), (256, 12.9))
    db = policy.StaticTimeDB([policy.TimeSample(1, q, ms) for q, ms in points],
                             calibration_errors={1: 0.}, runtime_row_limit=256)
    for pct, expected in [(0, 32), (10, 64), (20, 128), (30, 256)]:
        config = factory(db, 1, pct)
        config.row_target = 32
        menu = [policy.Action(q, q, 1.) for q, _ in points]
        sel = config.plan_menus([menu])
        assert sel["actual_q"] == expected
        assert sel["arm"] == ("control" if pct == 0 else "include_zero")
    with raises(ValueError):
        factory(db, 1, 5)
