import pytest

from bdlm_serving.methods.t2t.close_overlap import prefix_open_allowed


def decide(rows, **kw):
    args = dict(threshold=(1, 2), native_open=True, compulsory=False, resident=False, ended=False)
    return prefix_open_allowed(accepted=rows, **(args | kw))


def test_equal_mass_different_prefix_and_partial_head_rounding():
    assert decide([True, True, True, False, False])
    assert not decide([True, False, True, True, False])
    assert not decide([True, True, False, True, True])
    assert not decide([True]*4, native_open=False)


def test_not_a_retirement_or_eos_override():
    assert decide([], compulsory=True, native_open=False)
    assert not decide([], compulsory=True, ended=True)
    assert not decide([], compulsory=True, resident=True)
    assert decide([False], threshold=(0,1))


def test_does_not_accept_scores_or_a_nonphysical_threshold():
    with pytest.raises(ValueError):
        decide([0.95, 0.95])
    with pytest.raises(ValueError):
        decide([True], threshold=(3,2))
