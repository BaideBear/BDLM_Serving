import pytest

from tools.response90_head_control import episodes, successor_stats


def step(**updates):
    return dict(dict(ordinal=0, M=5, mode="can_open", q=512, opened=True,
                     tail_q=256, tail_sample=12, tail_m2t=2, promoted=None, discarded=[]), **updates)


def test_non_sampling_retirement_can_follow_advancing_tail():
    es = episodes([step(), step(opened=False, mode="parked", q=256, M=0, tail_q=0,
                                tail_sample=0, tail_m2t=0, promoted=1)])
    assert successor_stats(es)["promoted"] == dict(blocks=1, projected_Q=256, sampled_rows=12,
                                                  m2t=2, never_sampled=0)


def test_discarded_same_tick_has_its_own_cost():
    es = episodes([step(tail_sample=0, tail_m2t=0, discarded=[1])])
    assert successor_stats(es)["discarded"]["never_sampled"] == 1
    assert successor_stats(es)["discarded"]["projected_Q"] == 256


def test_no_ambiguous_retirement_or_unterminated_admission():
    for steps in ([step()], [step(discarded=[1], promoted=1)], [step(q=256, discarded=[1])]):
        with pytest.raises(ValueError):
            episodes(steps)
