import pytest

from tools.llada_frontier_threshold import SIX, f32, panel, votes


def test_confirm84_no_overlap():
    rest = sorted(set(range(90))-set(SIX))
    shards = [panel(dict(board=f"A800:{i}", wave="confirm84", offer=4, indices=rest[j::2]))
              for j,i in enumerate((1,3))]
    assert sorted([*SIX,*shards[0],*shards[1]]) == list(range(90))
    with pytest.raises(ValueError, match="panel"):
        panel(dict(board="A800:1", wave="confirm84", offer=4, indices=rest[1::2]))


def test_strict_fp32_cutoff_and_fallback_order():
    # One row rounds exactly to .8f and must not gain a direct admission.
    xs = [0.81, 0.85, f32(.8)]
    e = dict(sampled=[6,2,3], proposals=[[9,11,x,True,False] for x in xs],
             admitted=[6,2], edited=[], revoked=[], written_absolute=[2,6])
    assert set(votes(e,"treatment",9)["admitted"]) == {2,6}
    stock = dict(e, admitted=[2], written_absolute=[2])
    assert votes(stock,"control",9)["fallback"] == [2]
    tie = dict(stock, proposals=[[9,11,.7,True,False] for _ in xs], admitted=[6], written_absolute=[6])
    assert votes(tie,"treatment",9)["fallback"] == [6]
