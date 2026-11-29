import hashlib
import json
from pathlib import Path

import pytest

from experiments.t2t.serving_slots.ordered_p.llada_promotion_opportunity import (
    exposure_class,
    exposure_summary,
    final_writer,
    promotion_after,
)


MASK = 156895
ROOT = Path(__file__).parents[1]
RESULT_PATH = ROOT / (
    "experiments/t2t/serving_slots/ordered_p/llada_promotion_opportunity_q8.json"
)
PAIRS_PATH = ROOT / (
    "experiments/t2t/serving_slots/ordered_p/paired_results/llada-clean-q8-pairs.json"
)


def event(F_index, rows=(), sampled=(), updates=(), phase="ordinary", promoted=()):
    return {"F_index": F_index, "phase": phase, "rows": list(rows),
            "sampled": list(sampled), "updates": [list(u) for u in updates],
            "head_rows": [], "tail_rows": list(rows), "promoted": list(promoted),
            "dirty_paid": list(rows), "lm_head_q": len(rows)}


def test_final_writer_promotion_and_exposure_classes():
    trace = [
        event(1, range(32), range(32), [[0, MASK, 11]], phase="open32"),
        event(2, promoted=[0]),
        event(3, [0, 1], [1], [[1, MASK, 22]]),
        event(4, [2], [], []),
    ]
    assert final_writer(trace, 0)["token"] == 11
    assert promotion_after(trace, 0, 1)["F_index"] == 2
    assert exposure_class(trace[2], 0) == "ordinary_other_sampling_projection"
    assert exposure_class(trace[3], 2) == "ordinary_pure_dirty_writeback"
    summary = exposure_summary(trace, 0, 2)
    assert summary["classification"] == "ordinary_other_sampling_projection_only"
    assert summary["unsampled_paid_lm_head_events"] == 1
    assert summary["recorded_top_token_logits"] is False


def test_pure_prepay_is_not_treated_as_sampling_exposure():
    trace = [
        event(1, [32], [32], [[32, MASK, 7]], phase="open32"),
        event(2, promoted=[0]),
        event(3, [32], [], [], phase="prepay"),
    ]
    assert exposure_class(trace[2], 32) == "prepay_pure_dirty_writeback"
    summary = exposure_summary(trace, 32, 2)
    assert summary["classification"] == "pure_dirty_writeback_only"
    assert summary["sampled_after_promotion"] is False


def test_sealed_q8_result_reproduces_requested_witness_counts():
    if not RESULT_PATH.exists():
        pytest.skip("sealed receipt accounting is generated from n164 separately")
    got = json.loads(RESULT_PATH.read_text())
    assert got["schema"] == "llada-promotion-opportunity-q8-v1"
    assert got["counts"]["C_vs_S_S_only"] == 26
    assert got["counts"]["C_vs_S_S_only_successor_writer_unsampled_after_promotion"] == 19
    assert got["counts"]["all90_first_diff_successor_writer_unsampled_after_promotion"] == 53
    assert got["counts"]["all90_early_written_delivered_successor_tokens"] == 3626
    assert got["first_difference_stats"]["C_vs_S_S_only_26"][
        "structural_same_round_projection_unsampled"] == 1
    assert got["first_difference_stats"]["first_diff_successor_unsampled"][
        "structural_same_round_projection_unsampled"] == 4
    assert got["all_early_written_delivered_successor_stats"][
        "structural_same_round_projection_unsampled"] == 948
    assert got["verification"]["delivered_ids_checked"] == {
        "C": 53979, "S": 48580, "D": 43770,
    }
    assert len(got["inputs"]["receipt_manifest"]) == 270
    assert got["verification"]["recorded_top_token_logits"] is False
    pairs_hash = hashlib.sha256(PAIRS_PATH.read_bytes()).hexdigest()
    assert got["inputs"]["pairs_sha256"] == pairs_hash
