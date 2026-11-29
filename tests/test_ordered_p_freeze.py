import pytest

from experiments.t2t.serving_slots.ordered_p.freeze_s import (
    P, Pending, Q, profiles, require_complete, stats,
)


def test_metrics_use_different_aggregation_and_keep_failed_requests():
    values = [dict(correct=True, N=18, F=2, decoder_Q=24),
              dict(correct=False, N=0, F=8, decoder_Q=56)]
    assert stats(values) == dict(cases=2, correct=1, N=18, F=10, decoder_Q=80,
                                 macro_TPF=4.5, pooled_TE=.225)


def test_freeze_waits_for_completion_not_just_90_outputs(tmp_path):
    for lane in ("A1", "A3"):
        (tmp_path/"gemma-r2"/lane).mkdir(parents=True)
    with pytest.raises(Pending):
        require_complete(tmp_path, "gemma")
    (tmp_path/"gemma-r2"/"A1"/"exit").write_text("143 0")
    with pytest.raises(ValueError):
        require_complete(tmp_path, "gemma")


def test_one_fixed_share_for_all_budgets_quality_before_speed():
    # Best mean-only share would be 1/8, best single-tier share 1/8 or 3/8,
    # fastest share 0. None protects the worst budget as well as 1/4.
    objectives = {"0":[83,83,83], "1/8":[89,89,82], "1/4":[84,84,84],
                  "3/8":[90,84,81]}
    tasks = [dict(dataset=["gsm8k","math500","humaneval"][i%3]) for i in range(90)]
    table = {(i,q,p):dict(N=120 if p=="0" else 100, F=10, decoder_Q=200,
                          correct=i<objectives[p][j])
             for p in P for j,q in enumerate(Q["gemma"]) for i in range(90)}
    grid, ranking = profiles(table, "gemma", tasks)
    assert ranking[0]["p"] == "1/4"
    assert grid["1/4"][32]["original30"]["cases"] == 30
    assert grid["1/4"][32]["new60"]["cases"] == 60
    assert sum(grid["1/4"][32][d]["correct"] for d in ("gsm8k","math500","humaneval")) == 84
