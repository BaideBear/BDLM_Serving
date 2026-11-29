import pytest
from experiments.t2t.serving_slots.ordered_p.paired_s import baseline_row, same_stats, summarize


def test_paired_counts_do_not_confuse_gross_wins_with_net_wins():
    a = dict(N=0,F=5,decoder_Q=50,correct=False)
    b = dict(N=8,F=1,decoder_Q=10,correct=True)
    r = summarize([(a,b),(b,a),(b,b)])
    assert (r["correct_wins"],r["correct_losses"],r["correct_both"])==(1,1,1)
    assert (r["TPF_wins"],r["TPF_losses"],r["TPF_ties"])==(1,1,1)
    assert r["more_F_no_more_N"]==1


def test_ibs_encoder_billed_in_F_not_decoder_TE():
    t = dict(index=0,dataset="test",task_id="1",seed=5)
    item = dict(t, N=12,F=3,Q=281,correct=True)
    raw = dict(t, policy="ibs_cap_32",events=[["encoder",9],["decoder",20],["encoder",256],["decoder",5]],
               trace=[{"q":20},{"q":5}],generation_forwards=3,generation_physical_padded_rows=281,
               output_tokens=12)
    assert baseline_row("gemma",32,t,item,raw,"ibs_cap_32")["decoder_Q"]==25
    with pytest.raises(ValueError):
        baseline_row("gemma",32,t,dict(item,F=2),raw,"ibs_cap_32")
    with pytest.raises(ValueError):
        baseline_row("gemma",32,dict(t,index=1),item,raw,"ibs_cap_32")


def test_only_floating_summaries_allow_roundoff():
    a = dict(macro_TPF=4.8459057337058775, F=100)
    assert same_stats(a, dict(a,macro_TPF=4.845905733705877))
    assert not same_stats(a, dict(a,F=101))
    assert not same_stats(a, dict(a,macro_TPF=4.846))
