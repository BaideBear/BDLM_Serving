import pytest
import json

from tools.gemma_dense_fixed_pairs import characterize, check_pair, digest, group
from tools import fixed_request_v1_table as table


def case(i, n, df, ef=0, correct=True):
    return dict(index=i, task_id=str(i), dataset="toy", seed=100+i, output_ids=[7],
                input_sha256="inputs", prompt_ids_sha256="prompt", prefill_rows=7, output_ids_sha256=digest([7]),
                N=n, F=df+ef, decoder_F=df, encoder_F=ef, encoder_Q=ef*256,
                decoder_Q=df*128, correct=correct)


def test_pair_requires_both_input_anchors_and_counts_encoder_once():
    a, b = case(1,3,1,1), case(1,3,2)
    check_pair(a,b,a)
    for bad, key in ((dict(b, F=3), "accounting"), (dict(b, task_id="other"), "task_id"),
                     (dict(b, prompt_ids_sha256="x"), "token IDs")):
        with pytest.raises(ValueError, match=key):
            check_pair(a,bad,a)
    with pytest.raises(ValueError, match="processor input"):
        check_pair(dict(a,input_sha256="wrong"),b,a)
    with pytest.raises(ValueError, match="not retained"):
        check_pair(a,dict(b,prompt_ids_sha256=None),a)
    check_pair(a,dict(b,prompt_ids_sha256=None),a,allow_length_only=True)
    with pytest.raises(ValueError, match="length differs"):
        check_pair(a,dict(b,prompt_ids_sha256=None,prefill_rows=8),a,allow_length_only=True)
    result = group([(a,b)])
    assert (result["TPF_tied"],result["TPF_up"],result["TPF_down"]) == (1,0,0)
    assert result["macro_delta"]["encoder"] == -result["macro_delta"]["decoder"]
    assert result["fixed"]["pooled_TE"] == pytest.approx(3/128)


def test_reference_length_split_includes_ties_and_keeps_all_90():
    pairs = []
    for i in range(90):
        n = 90 if i<24 else 3
        a, b = case(i,n,2 if i == 23 else 1), case(i,n,1)
        pairs.append((a,b))
    result = characterize(pairs)
    assert result["cohorts"]["all90"]["TPF_down"] == 1
    assert result["cohorts"]["longest_reference_23"]["TPF_down"] == 0
    assert result["cohorts"]["remaining_67"]["TPF_down"] == 1
    assert result["cohorts"]["identical_output_ids"]["n"] == 90
    assert result["longest_23_share_of_negative_delta"] == 0
    with pytest.raises(ValueError, match="not frozen90"):
        characterize(list(reversed(pairs)))


def test_dense_report_rejects_stale_evidence_and_subgroup_grades(tmp_path):
    name = "gemma-dense-paired-baselines.json"
    data = json.loads((table.RESULTS / name).read_bytes())
    pts = table.release_rows(table.RESULTS)
    refs = table.baseline_rows(table.BASE / "paired_results/matrix.csv")
    path = tmp_path / name
    path.write_text(json.dumps(data))
    assert "identical output token IDs on 38 requests" in "\n".join(
        table.gemma_dense_contrasts(tmp_path, pts, refs))
    ibs = data["comparisons"]["Q512_vs_ibs_C512"]
    ibs["reference_prompt_ids_verified"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="input evidence"):
        table.gemma_dense_contrasts(tmp_path, pts, refs)
    ibs["reference_prompt_ids_verified"] = 0
    ibs["cohorts"]["new60"]["reference"]["correct"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="reference drift"):
        table.gemma_dense_contrasts(tmp_path, pts, refs)
