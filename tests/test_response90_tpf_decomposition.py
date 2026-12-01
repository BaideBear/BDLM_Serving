from math import fsum

import pytest

from tools.response90_tpf_decomposition import decompose


def _terminal(n, decoder, encoder):
    return {
        "terminal": True,
        "final_non_special": n,
        "mother_bill": {
            "decoder_f": decoder,
            "encoder_f": encoder,
            "decoder_q": 256,
            "encoder_q": 1024,
        },
    }


def test_three_factor_shapley_values_and_arm_reversal():
    a = _terminal(12, 2, 1)
    b = _terminal(24, 5, 3)
    terms = decompose(a, b)
    assert terms == pytest.approx(
        {"n_term": 77 / 30, "decoder_term": -25 / 12, "encoder_term": -89 / 60}
    )
    assert fsum(terms.values()) == pytest.approx(24 / (5 + 3) - 12 / (2 + 1))
    assert decompose(b, a) == pytest.approx({key: -value for key, value in terms.items()})


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ((20, 3, 2), (2.0, 0.0, 0.0)),
        ((10, 8, 2), (0.0, -1.0, 0.0)),
        ((10, 3, 7), (0.0, 0.0, -1.0)),
        ((10, 3, 2), (0.0, 0.0, 0.0)),
    ],
)
def test_unchanged_factors_have_zero_contribution(target, expected):
    assert decompose(_terminal(10, 3, 2), _terminal(*target)) == dict(
        zip(("n_term", "decoder_term", "encoder_term"), expected)
    )


def test_equal_endpoint_tpf_can_have_nonzero_contributions():
    terms = decompose(_terminal(12, 2, 1), _terminal(32, 5, 3))
    assert terms["n_term"] > 0
    assert terms["decoder_term"] < 0
    assert terms["encoder_term"] < 0
    assert fsum(terms.values()) == pytest.approx(0.0, abs=1e-14)


def test_zero_n_and_one_zero_forward_count_are_valid():
    assert decompose(_terminal(0, 2, 0), _terminal(6, 2, 0)) == {
        "n_term": 3.0,
        "decoder_term": 0.0,
        "encoder_term": 0.0,
    }


@pytest.mark.parametrize(
    ("a", "b", "decoder_arm", "encoder_arm"),
    [
        ((3, 0, 1), (6, 1, 0), "a", "b"),
        ((6, 1, 0), (3, 0, 1), "b", "a"),
        ((0, 0, 0), (3, 1, 1), "a", "a"),
        ((3, 1, 1), (0, 0, 0), "b", "b"),
    ],
)
def test_zero_denominator_identifies_the_arms(a, b, decoder_arm, encoder_arm):
    with pytest.raises(
        ValueError, match=rf"Zero TPF denominator: {decoder_arm}\.decoder_f.*{encoder_arm}\.encoder_f"
    ):
        decompose(_terminal(*a), _terminal(*b))
