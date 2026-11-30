from collections import Counter
from pathlib import Path

import pytest

from bdlm_serving.methods.t2t.first_step_curve import FirstStepCurve, debt_band
from tools.response90_debt_curve import summarize


DATA = Path(__file__).resolve().parents[1]/"docs/ablations/first-step-response"


def test_debt_range_and_lower_arm_definition():
    assert debt_band(0, 32, (0, 4)) == "zero"
    assert debt_band(4, 32, (0, 8)) == "below"
    assert debt_band(4, 32, (4, 8)) == "at_or_above"
    assert debt_band(32, 32, (0, 64)) == "at_or_above"
    with pytest.raises(ValueError):
        debt_band(33, 32, (16, 32))


@pytest.mark.parametrize("n,fallback,expected", [(8,101,8), (9,0,0)])
def test_holdout_support_counts_distinct_other_questions_not_paths(n, fallback, expected):
    cell = ((4, 8), "head_only", "tail")
    hist = {(cell, "zero", i, "uniform"): Counter({0: 1}) for i in range(n)}
    hist[cell, "zero", 0, "native"] = Counter({0: 100})
    hist[cell, "below", n, "uniform"] = Counter({8*n: 1})
    scores, _ = summarize(hist, {0})
    r = next(s for s in scores if s["path"] == "all" and s["cohort"] == "original30")
    assert r["questions"] == 1 and r["states"] == 101 and r["fallback"] == fallback
    assert r["debt_mae"] == expected
    assert r["parent_mae"] == 8


def query(d, model="llada21", **flags):
    b = 32 if model == "llada21" else 256
    curve = FirstStepCurve(model, DATA/(model+".csv"), debt_csv=DATA/(model+"-debt-cells.csv"))
    state = dict(head=dict(valid=b, M=0, U=0, D=d), tail=None, open_legal=False,
                 tail_usable=False, terminal=False, settled=True)
    return curve.query(**dict(state, **flags))


def test_sealed_lookup_uses_paired_support_and_keeps_legal_menu():
    a = query(16)["debt_conditioned"]
    assert [r["q"] for r in a["rate"]] == [4, 8, 16, 32]
    x = a["paired_delta"][-1]
    assert (x["low_q"], x["q"], x["questions"], x["states"], x["fallback"]) == (16, 32, 49, 107, False)
    assert x["question_mean"] == pytest.approx(20.406462585034014)
    assert query(15)["debt_conditioned"]["paired_delta"][-1]["question_mean"] < 0
    r = query(2, "gemma", open_legal=True)["debt_conditioned"]["paired_delta"][-1]
    assert r["q"] == 512 and r["question_mean"] == 0


def test_unseen_debt_band_and_unseen_parent_are_different():
    r = query(0, "gemma", head=dict(valid=256, M=1, U=0, D=0))["debt_conditioned"]["rate"][0]
    assert r["q"] == 32 and r["band_questions"] == 4 and r["fallback"] and r["questions"] > 4
    assert query(3, tail=dict(valid=32, M=4, U=0, D=0))["debt_conditioned"]["rate"] == [None]*4
    with pytest.raises(ValueError):
        FirstStepCurve("llada21", DATA/"llada21.csv", "original30", debt_csv=DATA/"llada21-debt-cells.csv")
