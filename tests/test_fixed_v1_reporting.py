import json

import pytest

from tools.fixed_request_v1_table import GROUPS, LLADA, PANEL, RESULTS, release_rows, render
from tools.paired_fixed_endpoints import compare


def test_paired_macro_uses_request_ratios_and_keeps_quality_flips():
    def case(i, n, f, correct):
        return dict(index=i, task_id=str(i), seed=3+i, input_sha256=str(i), dataset="unit",
                    F=f, N=n, correct=correct, decoder_Q=2*f, encoder_F=0,
                    output_ids_sha256=str(n))
    lower = [case(0, 2, 1, True), case(1, 2, 4, False)]
    higher = [case(0, 3, 1, False), case(1, 1, 4, True)]
    result = compare(list(zip(lower, higher)))
    assert result["macro_TPF_change"] == pytest.approx((1-.25)/2)
    assert result["gained"] == [1] and result["lost"] == [0]
    assert (result["TPF_up"], result["TPF_down"], result["TPF_equal"]) == (1,1,0)
    higher[0]["seed"] += 1
    with pytest.raises(ValueError, match="same request"):
        compare(list(zip(lower, higher)))


def test_all90_is_not_a_subgroup_or_a_partial_receipt(tmp_path):
    path = RESULTS/"gemma-q32-complete.json"
    blob = json.loads(path.read_bytes())
    (tmp_path/path.name).write_text(json.dumps(blob))
    row = release_rows(tmp_path)["gemma",32,"all90"]
    assert (row["correct"], row["n"]) == (82,90)
    assert "| LLaDA 2.1 | 4 | Pending |" in render(tmp_path)
    blob["cohorts"]["all90"]["cases"] = 89
    (tmp_path/path.name).write_text(json.dumps(blob))
    with pytest.raises(ValueError):
        release_rows(tmp_path)


def test_large_mixed_panel_requires_card_counts_and_excludes_small_probes(tmp_path):
    counts = {f"{lane}/Q{q}": n for q in (32,64)
              for lane,n in zip(("A0","A1","A2","A3","H4"), (17,23,22,22,6))}
    counts.update(dict.fromkeys(("A0/Q4","A0/Q8","A1/Q4","A1/Q8","A2/Q16","A3/Q16"), 1))
    def group(n):
        ledger = dict(N=n,F=n,Q=2*n,correct=n,decoder_TE=.5,macro_TPF=1)
        pair = dict(cases=n, candidate=ledger, control=ledger, rescued=[], lost=[],
                    TPF_up=0, TPF_down=0, TPF_equal=n, mean_delta_TPF=0)
        return {"pairs": dict.fromkeys(("fixed:combined","fixed:paid","wb:combined",
                                        "fixed:wb","paid:combined"), pair)}
    scores = {g:group(n) for g,n in GROUPS.items()}
    data = dict(protocol="llada-combined-mixed-device-v1", scope="all", candidate=LLADA,
                samples_sha256=PANEL, by_device_offer=counts, case_count=186, large_case_count=180,
                small_probe_count=6, audit_sha256="a"*64,
                tiers={"4":{}, "8":{}, "16":{}, "32":scores, "64":scores})
    path = tmp_path/"llada-large-complete.json"
    path.write_text(json.dumps(data))
    assert set(release_rows(tmp_path)) == {("llada21",q,g) for q in (32,64) for g in GROUPS}
    assert "84 A800 and 6 H800" in render(tmp_path)
    assert "First writeback T2T, paid EOS on | 0/0" in render(tmp_path)
    counts["H4/Q64"] -= 1
    counts["A0/Q64"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        release_rows(tmp_path)
