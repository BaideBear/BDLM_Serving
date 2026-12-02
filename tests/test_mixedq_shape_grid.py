from collections import Counter
from itertools import combinations_with_replacement
import json

import pytest

from bdlm_serving.runtime.mixedq_capacity import A1_N
from tools import mixedq_shape_grid as grid


def test_archive_uses_separate_forward_runs_without_claiming_saturation():
    anchors = grid.archive_anchors()
    assert {p: a["ref_s"] for p, a in anchors.items()} == {512: 6144, 2048: 3072, 8192: 1024}
    assert anchors[512]["observed_high_efficiency_s"] == [4096, 5120, 6144, 7168, 8192]
    assert anchors[2048]["observed_peak_s"] == 4096
    assert anchors[8192]["max_observed_s"] == 1024
    assert all(a["source_scope"] == "T_fwd" and "not_attention_saturation" in a["anchor_kind"]
               for a in anchors.values())


@pytest.mark.parametrize("lane", grid.LANES)
def test_histogram_enumerator_agrees_with_small_brute_force(lane):
    for n in range(2, 9):
        tiers = grid.TIERS if lane == "real_2b_geometry" else grid.TIERS[:-1]
        for q in grid.TIERS:
            brute = {tuple(qs.count(t) for t in grid.TIERS)
                     for qs in combinations_with_replacement(tiers, n)
                     if sum(qs) == n * q and len(set(qs)) > 1 and
                     (lane == "head_only" or 64 in qs)}
            histograms = list(grid.histograms(n, q, lane))
            assert len(histograms) == len(set(histograms))
            assert set(histograms) == brute


def test_stratification_retains_extremes_and_all_feasible_categories():
    selected, coverage = grid.select_histograms(32, 16, "real_2b_geometry", 24, 117)
    assert len(selected) == 24
    assert len({h for h, _, _ in selected}) == 24
    assert any("max_cv" in why for _, why, _ in selected)
    assert any("max_top10_share" in why for _, why, _ in selected)
    assert coverage["category_selected"]["all_five"] > 0
    assert coverage["category_selected"]["extreme_16_to_1"] > 0
    assert all(coverage["category_selected"][key] > 0
               for key, feasible in coverage["category_feasible"].items() if feasible)
    assert selected == grid.select_histograms(32, 16, "real_2b_geometry", 24, 117)[0]


def test_permutations_are_distinct_and_preserve_histogram():
    counts = (8, 7, 6, 5, 3)
    orders = grid.permutations(counts, seed=13, interleave=True)
    assert {name for name, _ in orders} == {"ascending", "descending", "seeded", "interleaved"}
    assert len({tuple(qs) for _, qs in orders}) == len(orders)
    assert all(tuple(order.count(q) for q in grid.TIERS) == counts for _, order in orders)


@pytest.mark.parametrize("prefix", [512, 2048, 8192])
def test_tail_only_adds_real_visible_work(prefix):
    uniform, mixed = [32] * 4, [64, 32, 16, 16]
    u, m = grid.work(uniform, prefix), grid.work(mixed, prefix)
    assert u["s_phys"] == m["s_phys"] == 128
    assert m["visible_pairs"] - u["visible_pairs"] == 16 * 32 * 32
    assert m["unique_kv_bytes"] - u["unique_kv_bytes"] == 32 * 2048
    assert m["useful_flops"] - u["useful_flops"] == 512 * 16 * 32 * 32
    group_list = list(grid.groups(mixed, prefix))
    assert group_list[:2] == [(0, tuple(range(prefix, prefix + 32)), prefix + 32),
                              (0, tuple(range(prefix + 32, prefix + 64)), prefix + 64)]
    assert all(min(pos) >= prefix and max(pos) < end for _, pos, end in group_list)
    assert len(group_list[2][1]) == 32 and len(group_list[3][1]) == 16
    stride = prefix + 64
    reads = [range(i * stride + 1, i * stride + 1 + end) for i, _, end in group_list]
    assert grid.observed_work([len(pos) for _, pos, _ in group_list], reads) == {
        key: value for key, value in m.items() if key != "n"
    }


def point(case, label):
    qs = case[f"{label}_q"]
    return {
        **case[f"{label}_work"], "status": "ok", "pair_id": case["pair_id"],
        "actual_q": qs, "nominal_q": qs, "samples_ms": [1.0, 2.0, 3.0], "round_ids": [0, 1, 2],
        "legality_evidence": "reviewed-ranges", "correctness_evidence": "oracle",
        "dual_block_evidence": "open-block-witness", "timing_evidence": "events",
        "stratum": {
            "model": "llada21", "layer_type": "test", "kv_tier": str(case["prefix"]),
            "backend": "test", "device": "test", "precision": "bf16", "graph_mode": "off",
            "cache_regime": "warm", "workload_id": grid.SCHEMA,
            "timing_scope": "attn", "timing_source": "cuda_event",
        },
    }


def case_for(q, qs):
    histogram = [qs.count(t) for t in grid.TIERS]
    return grid.workload(512, q, qs, "ascending", histogram, {}, [])


def test_permutation_keeps_the_input_bank_seed():
    a = case_for(16, [8, 8, 16, 32])
    b = case_for(16, [32, 16, 8, 8])
    input_a, timing_a = grid.pair_seeds(a, 4179)
    input_b, timing_b = grid.pair_seeds(b, 4179)
    assert input_a == input_b
    assert timing_a != timing_b


def test_strict_receipt_needs_work_evidence_and_verified_geometry():
    case = case_for(16, [8, 8, 16, 32])
    u, m = point(case, "uniform"), point(case, "mixed")
    assert grid.adjudicate(case, u, m, work_evidence="identical-read-maps")["strict_ratio"] == 1
    with pytest.raises(ValueError, match="classification"):
        grid.adjudicate(case, u, m, work_evidence=None)
    m["rows_by_visible_k"] = [[543, 64]]
    with pytest.raises(ValueError, match="visibility"):
        grid.adjudicate(case, u, m, work_evidence="insufficient-witness")


def test_real_2b_cannot_be_promoted_by_evidence_label_or_forged_work():
    case = case_for(32, [16, 16, 32, 64])
    u, m = point(case, "uniform"), point(case, "mixed")
    result = grid.adjudicate(case, u, m, work_evidence="caller requested strict")
    assert result["match"] == "semantic_partial_match" and result["strict_ratio"] is None
    assert set(result["work_mismatches"]) == {"visible_pairs", "unique_kv_bytes"}
    m.update(visible_pairs=u["visible_pairs"], unique_kv_bytes=u["unique_kv_bytes"])
    with pytest.raises(ValueError, match="visibility"):
        grid.adjudicate(case, u, m, work_evidence="forged")
    case["expected_match"] = "strict_match"
    with pytest.raises(ValueError, match="changed manifest"):
        grid.validate_case(case)


def test_grid_audits_unreachable_targets_and_deduplicates_cells():
    anchors = {512: {"ref_s": 64}, 2048: {"ref_s": 128}}
    result = grid.make_grid(anchors, max_n=8)
    assert {c["prefix"] for c in result["pairs"]} == {512, 2048}
    assert len({c["pair_id"] for c in result["pairs"]}) == len(result["pairs"])
    assert any(c["status"] == "outside_design_n" for c in result["targets"])
    assert any(len(c["target_ratios"]) > 1 for c in result["coverage"])
    counted = Counter((c["prefix"], c["uniform_q"][0], c["n"], c["lane"])
                      for c in result["pairs"])
    for cell in result["coverage"]:
        key = (cell["prefix"], cell["uniform_tier"], cell["n"], cell["lane"])
        assert counted[key] == cell["emitted_pairs"]
        assert cell["selected_histograms"] <= cell["feasible_histograms"]
    for case in result["pairs"]:
        grid.validate_case(case)


def test_default_grid_reaches_short_prefix_anchor_with_strict_q16(monkeypatch):
    select = grid.select_histograms

    def sample_target_only(n, q, lane, quota, seed):
        if (n, q, lane) == (384, 16, "head_only"):
            return select(n, q, lane, quota, seed)
        return [], {}

    monkeypatch.setattr(grid, "select_histograms", sample_target_only)
    planned = grid.make_grid({512: grid.archive_anchors()[512]})
    pairs = planned["pairs"]
    assert pairs
    assert all(p["s"] == 6144 and p["region"] == "near" and
               p["expected_match"] == "strict_match" for p in pairs)


@pytest.mark.parametrize("model,q", [("llada21", 32), ("diffusiongemma26b", 256)])
def test_sweep_audit_never_promotes_a_truncated_grid(tmp_path, model, q):
    cfg, data, out = (tmp_path / n for n in ("manifest.json", "points.jsonl", "audit.json"))
    sample = point(case_for(16, [8, 8, 16, 32]), "uniform")["stratum"]
    manifest = {"run_id": "cpu-fixture", "stratum": {**sample, "model": model}, "work_metric": "rows"}
    rows = [{"run_id": "cpu-fixture", "n": n, "nominal_q": q, "actual_q": [q] * n,
             "status": "ok", "samples_ms": [n, n, n], "legality_evidence": "fixture",
             "correctness_evidence": "fixture"} for n in A1_N[:-1]]
    cfg.write_text(json.dumps(manifest))
    data.write_text("\n".join(json.dumps(row) for row in rows))
    grid.main(["audit-sweep", str(cfg), str(data), "--out", str(out)])
    curve = next(c for c in json.loads(out.read_text())["curves"] if c["nominal_q"] == q)
    assert curve["saturation"] == "not_reached" and curve["s_90"] is None
    assert curve["outstanding_n"] == [128]
    assert curve["s_max_feasible_observed"] == 96 * q
    assert curve["s_max_feasible_upper"] is None
