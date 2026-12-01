import pytest

from tools.response90_question_holdout import build_hist, evaluate, labels


def bill(n, enc=None):
    return dict(dN=n, decoder_f=1, encoder_f=enc)


def score(obs, orig=(0,)):
    h = build_hist(obs)
    return {(r["cohort"], r["method"], r["low_q"], r["q"]): r for r in evaluate(h, set(orig))}


def test_rate_and_sibling_differences_use_all_forwards():
    assert dict(labels({8: bill(4), 16: bill(6, 1)})) == {(0, 8): 4, (0, 16): 3, (8, 16): -1}


def test_multiple_paths_same_question_excluded_from_all_training_and_equal_weight():
    # Question 0 has two observations; training question 1 contributes one mean
    # (10) despite having more observations than question 2 (0).
    row = lambda i, n: (i, "head_only", "rolling", {8: bill(n)})
    out = score([row(0, 6), row(0, 8), *[row(1, 10)]*5, row(2, 0)])
    a = out["original30", "mode_phase", 0, 8]
    assert a["questions"] == 1 and a["min_train_questions"] == 2 and a["states"] == 2
    assert a["mae"] == 2 and a["rmse"] == pytest.approx(5**.5)
    assert out["full90", "budget", 0, 8]["mae"] == pytest.approx((2+6.5+8.5)/3)


def test_unsupported_cell_not_scored_as_zero_and_pairs_only_when_legal():
    obs = [(0, "head_only", "rolling", {8: bill(50)}),
           (0, "can_open", "tail", {8: bill(0), 16: bill(0)}),
           (1, "can_open", "tail", {8: bill(0), 16: bill(0)}),
           (2, "head_only", "unbuilt", {8: bill(0)})]
    out = score(obs)
    a = out["full90", "zero", 0, 8]
    assert (a["eligible_states"], a["states"], a["questions"]) == (4, 2, 2)
    d = out["full90", "budget", 8, 16]
    assert (d["eligible_states"], d["states"], d["mae"], d["nonzero_states"]) == (2, 2, 0, 0)
    out = score(obs[-1:])
    a = out["full90", "mode_phase", 0, 8]
    assert a["mae"] is None and a["rmse"] is None and a["states"] == 0
