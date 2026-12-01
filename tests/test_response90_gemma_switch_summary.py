import pytest

from tools.response90_gemma_switch import first_close, matched_cost


def test_matching_requires_both_cost_measures_and_includes_boundary():
    x = {"decoder_q": 100, "N": 10}
    assert matched_cost(x, {"decoder_q": 103, "N": 10})
    assert not matched_cost(x, {"decoder_q": 104, "N": 10})
    assert not matched_cost(x, {"decoder_q": 100, "N": 11})


def test_first_intervention_or_no_exposure():
    x = dict(M=0, ordinal=0, cursor=0, dirty_hex="0", quotes=[], q=128, route="verify",
             decoder_q=128, decoder_f=1, encoder_f=0, dN=0)
    a = {"steps": [x, dict(x, dN=4)], "output_ids": [6, 9, 8, 7]}
    b = {"steps": [dict(x, q=256, decoder_q=256, dN=4)], "output_ids": a["output_ids"]}
    shared = {"arms": {"fixed128": a, "curve_close": b}, "common_steps": {"curve_close": 0}}
    noop = {"arms": {"fixed128": a, "curve_close": a}, "common_steps": {"curve_close": 2}}
    s = first_close([shared, noop])
    assert s["questions"] == s["no_intervention"] == s["same_block_ids"] == 1
    assert (s["fixed_decoder_f"], s["curve_decoder_f"]) == (2, 1)
    b["steps"].append(x)
    with pytest.raises(ValueError, match="did not finish"):
        first_close([shared])
