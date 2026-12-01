import json

import pytest

from bdlm_serving.runtime.mixedq_gemma import known_config
from bdlm_serving.runtime.mixedq_gemma_reference import (
    DEFAULT_PROMPT,
    NOT_CLAIMED,
    GemmaReferenceError,
    build_reference_plan,
    compact_receipt,
    preflight,
    resolve_device,
    spread_rows,
    threshold_gate,
)


def test_spread_rows_are_sorted_unique_and_noncontiguous():
    for q in (128, 64, 32):
        rows = spread_rows(q)
        assert len(rows) == q
        assert list(rows) == sorted(set(rows))
        assert all(0 <= row < 256 for row in rows)
        assert rows != tuple(range(q))
    assert spread_rows(256) == tuple(range(256))


def test_spread_rows_rejects_bad_domain():
    with pytest.raises(GemmaReferenceError):
        spread_rows(0)
    with pytest.raises(GemmaReferenceError):
        spread_rows(257)
    with pytest.raises(GemmaReferenceError):
        spread_rows(True)


def test_reference_plan_keeps_cold_and_resident_states_separate():
    plan = build_reference_plan()
    assert plan.canvas == 256
    assert plan.q_tiers == (128, 64, 32)
    assert plan.full_rows == tuple(range(256))
    assert plan.bootstrap_rows == tuple(range(256))
    assert plan.cold_rows == plan.rows_for(128)
    assert plan.dense_mask_mode == "explicit_all_true_4d_for_sparse_parity"
    assert plan.sparse_state == "all_256_resident_then_selected_rewrite"
    assert len(set(plan.mixed_rows)) == len(plan.mixed_rows)


def test_reference_plan_rejects_full_tier_and_duplicates():
    with pytest.raises(GemmaReferenceError):
        build_reference_plan(q_tiers=(256, 128))
    with pytest.raises(GemmaReferenceError):
        build_reference_plan(q_tiers=(128, 128))
    with pytest.raises(GemmaReferenceError):
        build_reference_plan(q_tiers=(96,))
    with pytest.raises(GemmaReferenceError):
        build_reference_plan(canvas=128)


def test_device_resolution_refuses_gpu4_and_multigpu():
    assert resolve_device("0") == "cuda:0"
    assert resolve_device("cuda:0") == "cuda:0"
    for value in ("4", "cuda:4", "all", "cuda:1"):
        with pytest.raises(GemmaReferenceError):
            resolve_device(value)


def test_threshold_gate_is_explicit():
    passed = threshold_gate(
        {"finite": True, "max_abs": 0.01, "mean_abs": 0.001, "cosine": 0.99999},
        max_abs=0.05,
        max_mean_abs=0.002,
        min_cosine=0.9999,
    )
    assert passed["passed"] is True
    failed = threshold_gate(
        {"finite": False, "max_abs": 0.0, "mean_abs": 0.0, "cosine": 1.0},
        max_abs=0.05,
        max_mean_abs=0.002,
        min_cosine=0.9999,
    )
    assert failed["passed"] is False
    failed = threshold_gate(
        {"finite": True, "max_abs": 0.1, "mean_abs": 0.001, "cosine": 1.0},
        max_abs=0.05,
        max_mean_abs=0.002,
        min_cosine=0.9999,
    )
    assert failed["passed"] is False


def test_preflight_reads_verified_host_contract(tmp_path):
    config = known_config()
    (tmp_path / "config.json").write_text(json.dumps(config))
    result = preflight(tmp_path)
    assert result["schema"] == "mixedq-gemma-b256-reference-v1"
    assert result["canvas"] == 256
    assert result["issues"]["host_contract_ok"] is True
    assert result["issues"]["execution_ok"] is False
    assert result["config_sha256"]
    assert "not an SGLang ModelRunner/ForwardBatch forward" in result["not_claimed"]


def test_preflight_rejects_wrong_canvas(tmp_path):
    config = known_config()
    config["canvas_length"] = 128
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(Exception):
        preflight(tmp_path)


def test_default_claims_do_not_impersonate_sglang():
    assert "not an SGLang ModelRunner/ForwardBatch forward" in NOT_CLAIMED
    assert DEFAULT_PROMPT


def test_compact_receipt_marks_cold_boundary_without_parity_gate():
    result = {
        "schema": "mixedq-gemma-b256-reference-v1",
        "receipt_sha256": "abc",
        "config_sha256": "def",
        "prompt": {"sha256": "p", "length": 3},
        "state": {"seed": 1, "canvas": 256},
        "plan": {"canvas": 256},
        "meta": {"gpu_name": "H800"},
        "comparisons": {
            "cold_subset_vs_dense_masked": {
                "q": 128,
                "rows": [0, 2, 4],
                "top1_match_fraction": 0.1,
                "logits": {"max_abs": 5.0},
                "hidden": {"max_abs": 1.0},
                "gate": {"passed": None, "not_a_parity_gate": True},
                "semantic_boundary": "U holes are absent",
            }
        },
        "timing": None,
        "sglang_probe": None,
        "claims": ["real frozen forward"],
        "not_claimed": list(NOT_CLAIMED),
    }
    compact = compact_receipt(result)
    cold = compact["comparisons"]["cold_subset_vs_dense_masked"]
    assert cold["semantic_boundary"] == "U holes are absent"
    assert cold["gate"]["not_a_parity_gate"] is True
    assert compact["not_claimed"] == list(NOT_CLAIMED)


def test_compact_receipt_hashes_rows_without_dumping_them():
    result = {
        "schema": "x",
        "receipt_sha256": "abc",
        "config_sha256": "def",
        "prompt": {"sha256": "p", "length": 1},
        "state": {},
        "plan": {},
        "meta": {},
        "comparisons": {
            "q": {
                "q": 32,
                "rows": list(range(32)),
                "top1_match_fraction": 1.0,
                "logits": {"max_abs": 0.0},
                "hidden": {"max_abs": 0.0},
                "gate": {"passed": True},
            }
        },
        "timing": None,
        "sglang_probe": None,
        "claims": [],
        "not_claimed": [],
    }
    compact = compact_receipt(result)
    entry = compact["comparisons"]["q"]
    assert "rows" not in entry
    assert len(entry["rows_sha256"]) == 64


def test_compact_receipt_keeps_precision_section():
    result = {
        "schema": "x",
        "receipt_sha256": "abc",
        "config_sha256": "def",
        "prompt": {"sha256": "p", "length": 1},
        "state": {},
        "plan": {},
        "meta": {},
        "comparisons": {},
        "precision": {
            "full_256": {"top1_match_fraction": 1.0, "top5_overlap_fraction": 5.0},
            "selected_q": {"64": {"top1_match_fraction": 1.0}},
        },
        "timing": None,
        "sglang_probe": None,
        "claims": [],
        "not_claimed": [],
    }
    compact = compact_receipt(result)
    assert compact["precision"]["full_256"]["top5_overlap_fraction"] == 5.0
    assert compact["precision"]["selected_q"]["64"]["top1_match_fraction"] == 1.0
