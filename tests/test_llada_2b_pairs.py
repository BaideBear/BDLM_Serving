import pytest
from experiments.t2t.serving_slots.ordered_p.llada_2b_pairs import contrast, direct, ids_hash, split_totals


def test_group_by_physical_block_not_width():
    assert split_totals([{"rows":[31,32]}, {"rows":list(range(32))}]) == 1


def test_output_length_changes_are_not_equal_streams():
    a = dict(N=2, F=3, decoder_Q=64, correct=True, ids=[4,5])
    b = dict(N=3, F=2, decoder_Q=64, correct=False, ids=[4,5,6])
    r = contrast([a,b],[b,b],range(2))
    assert (r["correct_wins"],r["TPF_losses"],r["identical_outputs"],r["changed_outputs"]) == (1,1,1,1)
    assert r["median_equal_prefix_before_difference"] == 2


def test_direct_counts_actual_measured_rows_and_detects_stale_isolation():
    t = dict(dataset="toy",task_id="i",seed=1,index=0)
    e = dict(rows=[31,32],absolute_positions=[31,32],full2b=dict(expected_rows=[31,32]),
             q=2,physical_q=2,layer_physical_q=[2]*20,F=1,phase="dense_joint")
    row = dict(t,model="llada21",offer=64,correct=True,attention_mask_verified=True,
               probe=dict(ok=True),output_ids=[4],output_ids_sha256=ids_hash([4]),
               N=1,trace=[e],F=1,decoder_F=1,encoder_F=0,encoder_Q=0,decoder_Q=2,Q=2)
    assert direct(row,t,False)["mixed"] == 1
    with pytest.raises(ValueError): direct(row,t,True)
    with pytest.raises(ValueError): direct(dict(row,decoder_Q=64),t,False)
