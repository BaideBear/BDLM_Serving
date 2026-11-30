from copy import deepcopy

import pytest

from tools.fixed_gap_components import ceilings, groups, indexed, parts, pointwise_row_floor, run


def arm(n, f, correct=True):
    return dict(N=n,F=f,correct=correct)


def test_split_is_symmetric_and_not_a_pooled_ratio():
    x, y = arm(4,2), arm(3,1,False)
    assert parts(x,y) == (.75,-1.75)
    assert parts(y,x) == (-.75,1.75)
    assert parts(x,x) == (0,0)
    assert parts(arm(0,4), arm(0,1)) == (0,0)
    with pytest.raises(ValueError):
        parts(arm(3,0),y)
    by = groups([(x,y)]*30+[(arm(8,2),arm(2,2))]*60)
    assert by["both_correct"]["count"] == 60 and by["new60"]["tpf_gap"] == 3
    assert by["all90"]["tpf_gap"] == pytest.approx(5/3)
    with pytest.raises(ValueError):
        indexed([dict(index=0)]*90)


def test_equal_work_bound_preserves_encoder_and_rounds_per_request():
    obs={0:{"on":dict(N=12,F=5,Q=17)}}
    refs={0:{"IBS":arm(10,2)}}
    roles={0:{"roles":dict(encoder=1,sparse=1,verify=1,drain=1,verify_paid_prefix=1)}}
    out=ceilings(obs,refs,roles,8)
    assert out["residual_tpf_gap_perfect_pack"] == -2  # 3 decoder + 1 encoder
    assert out["residual_tpf_gap_if_free"]["verify_only"] == -2
    assert out["residual_tpf_gap_if_free"]["drain_and_verify"] == -1
    bad=deepcopy(roles)
    bad[0]["roles"]["verify"]=2
    with pytest.raises(ValueError):
        ceilings(obs,refs,bad,8)


def test_against_archived_frozen_totals():
    report = run()
    for q, f, e in [(32,6876,84),(64,4252,91),(128,2350,74)]:
        roles=report["gemma_accounting_only"][str(q)]["total_calls"]
        assert sum(roles.values()) == f and roles["encoder"] == e
        assert report["gemma_accounting_only"][str(q)]["residual_tpf_gap_perfect_pack"] < -1
        pair = report["cohorts"][f"gemma{q}_vs_IBS"]
        for k in ("original30","new60","all90","both_correct"):
            assert pair[k]["tpf_gap"] == pytest.approx(pair[k]["length_component"]+pair[k]["forward_component"])
        assert pair["both_correct"]["tpf_gap"] < 0
    assert report["cohorts"]["llada64_vs_FlowW2"]["all90"]["correct"] == [71,74]


def test_per_request_break_even_includes_encoder_and_handles_zero_delivery():
    a = dict(arm(12,5), Q=17)
    # Allowed total forwards floor(12*2/10)=2; one is an encode.
    r = pointwise_row_floor([(a,arm(10,2),1), (a,arm(0,2),1),
                             (dict(a,N=0),arm(10,2),1), (dict(a,Q=8),arm(12,2),1)], 8)
    assert r == dict(cases=4, decoder_Q=59, cases_needing_cuts=1, cuts=9,
                     jointly_correct_needing_cuts=1, impossible_at_fixed_N_E=1)
