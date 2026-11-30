import pytest
from experiments.t2t.serving_slots.ordered_p.gemma_q128_phase_replay import (
    add, candidate_work, empty, ibs_work,
)
from tools.gemma_q128_tpf_gap import phase_totals, short_prefix_tail


def frame(rows, sampled=(), debt=(), verify=None, encoded=None):
    return dict(rows=list(rows), sampled=sampled, debt_before=debt, verify=verify, encoded=encoded)


def test_fusion_not_charged_twice_and_promotion_changes_coordinates():
    frames = [frame([20,21], [0,1]), frame([20,21], debt=[1],verify=[0,2], encoded=True),
              frame([276,277], verify=[0,2])]
    result = candidate_work(frames,20,dict(decoder_F=3,decoder_Q=6,encoder_F=1))
    assert result["verify_with_payment"] == dict(F=1,Q=2,sampled=0,paid=1,verified=2)
    assert result["verify_no_payment"]["F"] == result["sample"]["F"] == 1
    frames[1]["debt_before"] = [3]
    with pytest.raises(ValueError, match="unpaid"):
        candidate_work(frames,20,dict(decoder_F=3,decoder_Q=6,encoder_F=1))


def test_no_sample_implies_payment_only_only_if_all_q_pay():
    bins = empty()
    add(bins,4,0,3,0)
    add(bins,4,0,4,0)
    add(bins,4,3,1,0)
    assert bins["other_no_sample"]["F"] == bins["payment_only"]["F"] == bins["sample"]["F"] == 1
    with pytest.raises(ValueError):
        add(bins,4,3,1,1)


def test_stock_can_mix_old_and_new_rows_without_verification():
    def step(picks, admits):
        return dict(block=0,positions=list(picks),admitted=list(admits),q=len(picks),cross=False)
    # In this synthetic single-block trace accepted halves pay on the next call.
    lo, hi = range(128),range(128,256)
    raw = dict(trace=[step(lo,lo), step(lo,[]), step(hi,hi), step(hi,[])])
    result = ibs_work(raw,dict(decoder_F=4,decoder_Q=512,encoder_F=0))
    assert result["sample"]["F"] == result["payment_only"]["F"] == 2
    assert result["verify_no_payment"]["F"] == 0


def test_phase_delta_reconciles_with_total_when_lengths_differ():
    bins = [empty(),empty()]
    add(bins[0],4,3,0,0)
    add(bins[0],2,0,1,2)
    add(bins[1],4,4,0,0)
    p = dict(candidate=dict(N=6,F=2,decoder_F=2,encoder_F=0,decoder_Q=6),
             ibs=dict(N=4,F=1,decoder_F=1,encoder_F=0,decoder_Q=4))
    d = phase_totals([(p,dict(fixed=bins[0],ibs=bins[1]))])["macro_TPF_terms"]
    assert d["total"] == -1 and d["length"] == 1.5 and d["verify_with_payment"] == -2.5
    bins[0]["sample"]["F"] = 0
    with pytest.raises(ValueError, match="phase bill"):
        phase_totals([(p,dict(fixed=bins[0],ibs=bins[1]))])


def test_short_prefix_bound_only_when_eos_was_in_previous_slice():
    e = dict(sealed_prefix=[124,252], eos_local_end=49, tick=10, head=2, physical_decoder_width=128)
    c = dict(eos=e,F=13,decoder_F=11,encoder_F=2)
    assert short_prefix_tail(c) == 128
    assert short_prefix_tail(dict(c,eos=dict(e,eos_local_end=125))) == 0
    with pytest.raises(ValueError, match="not a trailing confirmation"):
        short_prefix_tail(dict(c,eos=dict(e,sealed_prefix=[128,256])))
