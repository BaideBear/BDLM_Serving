import json
import re
import hashlib
from pathlib import Path

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_ibs_gap_audit import (
    EXPECTED_S,
    audit_bundle,
)


ZERO = "0" * 64
QS = (32, 64, 128)
ROOT = Path(__file__).parents[1]
INPUT_PATH = ROOT / "experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap_squarter_input.json"
RESULT_PATH = ROOT / "experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap_squarter90.json"
DOC_PATH = ROOT / "experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap.md"


def case(i, q, s_n=100, ibs_n=105):
    return {
        "index": i, "q": q,
        "identity": {"dataset": "fixture", "task_id": str(i), "seed": i},
        "S": {"N": s_n, "F": 4, "decoder_Q": q * 3, "correct": True},
        "S_record_sha256": ZERO,
        "IBS": {"N": ibs_n, "F": 3, "decoder_Q": q * 3, "Q": q * 3 + 256, "correct": False},
        "ibs_receipt_sha256": ZERO,
    }


def route(q):
    return {
        "available": True,
        "strict_replay": "gemma-S-headroom-v1; raw trajectory/output/bill matching",
        "forward_counts": {"ordinary_sparse": 2, "mandatory_drain": 1, "verify_only": 0,
                           "joint_verify_writeback": 0, "generation_encoder_inferred": 1, "total_F": 4},
        "decoder_Q": {"ordinary_sparse": q * 2, "mandatory_drain": q, "verify_only": 0,
                      "joint_verify_writeback": 0, "total_decoder_Q": q * 3},
    }


def bundle(p="1/4", q64_route="unavailable", matrix=True):
    data = {
        "schema": "gemma-ibs-gap-squarter-input-v2",
        "panel": {"samples_sha256": ZERO, "cases_per_q": 90, "q": list(QS),
                  "p": p, "selection_arms": ["S"]},
        "source": {"host": "fixture", "ordered_root": "/fixture",
                   "frozen_p_sha256": ZERO, "S_evidence_sha256": ZERO,
                   "q32_reuse_sha256": ZERO, "route_replay_sha256": ZERO,
                   "ibs_ledger_sha256": ZERO},
        "matrix_binding": EXPECTED_S if matrix else {},
        "routes": {"32": route(32),
                   "64": {"available": False, "reason": "fixture unavailable"} if q64_route == "unavailable"
                         else route(64),
                   "128": route(128)},
        "cases": [case(0, q, 100 + 10 * j, 105 + 5 * j) for j, q in enumerate(QS)],
    }
    return data


def test_official_p14_metrics_routes_and_paired_final_n():
    got = audit_bundle(bundle(), strict=False)
    tier = got["tiers"]["32"]
    assert got["score_field"] == "correct"
    assert tier["S"]["macro_TPF"] == 25.0 and tier["IBS"]["macro_TPF"] == 35.0
    assert tier["paired"]["final_N"]["delta_N"] == -5
    assert tier["paired"]["final_N"]["S_shorter"] == 1
    assert tier["routes"]["forward_counts"]["generation_encoder_inferred"] == 1
    assert got["route_attribution"]["available_tiers"] == ["32", "128"]
    assert got["route_attribution"]["unavailable_tiers"] == ["64"]
    assert got["acceptance_evidence"]["tpf_higher_any_tier"] is False
    assert got["excluded_sources"][0]["status"] == "historical shared-ordinary stack; not incorporated"


def test_q64_route_may_be_unavailable_but_cannot_fake_fields():
    got = audit_bundle(bundle(), strict=False)
    assert got["tiers"]["64"]["routes"] == {"available": False, "reason": "fixture unavailable"}
    data = bundle(q64_route="available")
    del data["routes"]["64"]["forward_counts"]["mandatory_drain"]
    with pytest.raises(ValueError, match="bad route fields"):
        audit_bundle(data, strict=False)


def test_rejects_non_p14_or_wrong_matrix_binding():
    with pytest.raises(ValueError, match="not S p=1/4"):
        audit_bundle(bundle(p="1/8"), strict=False)
    with pytest.raises(ValueError, match="matrix binding"):
        audit_bundle(bundle(matrix=False), strict=False)


def test_sealed_local_result_is_official_three_tier_s():
    if not RESULT_PATH.exists():
        pytest.skip("compact result is generated separately from n164")
    got = json.loads(RESULT_PATH.read_text())
    assert got["schema"] == "gemma-ibs-gap-squarter-audit-v2"
    assert got["panel"]["p"] == "1/4" and got["score_field"] == "correct"
    assert [got["tiers"][str(q)]["S"]["correct"] for q in QS] == [83, 85, 88]
    assert [got["tiers"][str(q)]["S"]["macro_TPF"] for q in QS] == pytest.approx(
        [4.8459057337058775, 8.068424571627737, 13.047157730912744]
    )
    assert got["route_attribution"]["available_tiers"] == ["32", "128"]
    assert got["route_attribution"]["unavailable_tiers"] == ["64"]


def test_archived_compact_input_pins_read_only_sources_and_hashes():
    raw = INPUT_PATH.read_bytes()
    data = json.loads(raw)
    repro = data["reproducibility"]
    assert hashlib.sha256(raw).hexdigest() == (
        "6e28dcc61c4c5456ec99f77e866f79a83ec34c6e73801aea3a28617e96d6a999"
    )
    assert data["schema"] == "gemma-ibs-gap-squarter-input-v2"
    assert repro["read_only"] is True and repro["gpu_or_generation_used"] is False
    assert repro["source_archive_host"] == "n164"
    assert len(data["cases"]) == 270
    assert {item["role"] for item in repro["inputs"]} >= {
        "frozen_policy", "S_evidence", "q32_S_reuse", "q64_q128_progress",
        "IBS_case_ledger", "route_replay_code",
    }
    assert all(len(item["path"]) > 1 and len(item["sha256"]) == 64 for item in repro["inputs"])
    assert repro["route_intermediate"]["sha256"] == (
        "591a516d0c6eaaf0caac0383be434678634f0b3d6c950fd14e88ac88b93585e7"
    )
    assert repro["attribution"]["fixed_p"]["available_tiers"] == ["32", "64", "128"]
    assert repro["attribution"]["fixed_p"]["route_dependent"] is False
    assert repro["attribution"]["matched_route"]["available_tiers"] == ["32", "128"]
    assert repro["attribution"]["matched_route"]["route_dependent"] is True


def test_archived_result_reproduces_from_hashed_compact_input():
    if not RESULT_PATH.exists():
        pytest.skip("compact result is generated separately from n164")
    result_raw = RESULT_PATH.read_bytes()
    got = json.loads(result_raw)
    input_digest = hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()
    assert got["source"]["compact_input_path"].endswith(str(INPUT_PATH.name))
    assert got["source"]["compact_input_sha256"] == input_digest
    assert got["reproducibility"]["read_only"] is True
    assert got["attribution_scope"] == {
        "fixed_p_tpf_gap": ["32", "64", "128"],
        "matched_route_description": ["32", "128"],
        "matched_route_unavailable": ["64"],
    }
    assert got["tiers"]["64"]["routes"]["available"] is False


def test_report_document_separates_fixed_p_and_matched_route():
    if not DOC_PATH.exists() or not RESULT_PATH.exists():
        pytest.skip("report document is generated separately")
    text = DOC_PATH.read_text()
    assert "Fixed `p=1/4`" in text and "matched route" in text.lower()
    assert "Q64" in text and "unavailable" in text.lower()
    assert "no arithmetic de-expensing" in text.lower()
    output_hash = hashlib.sha256(RESULT_PATH.read_bytes()).hexdigest()
    assert output_hash in text
    input_hash = hashlib.sha256(INPUT_PATH.read_bytes()).hexdigest()
    assert input_hash in text
