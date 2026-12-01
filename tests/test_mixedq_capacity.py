import json

import pytest

from bdlm_serving.runtime.mixedq_capacity import (
    A1_N,
    analyse_mixed_pair,
    analyse_sweep,
    audit_target_grid,
    main,
)


def manifest(*tiers, model="llada21", work_metric="rows"):
    return {
        "run_id": "test-run",
        "stratum": {
            "model": model, "layer_type": "decoder", "kv_tier": "actual-512",
            "backend": "packed-eager", "device": "H800:0", "precision": "bf16",
            "graph_mode": "off", "cache_regime": "resident-warm", "workload_id": "state-a",
            "timing_scope": "fwd", "timing_source": "cuda_event",
        },
        "work_metric": work_metric,
        "tiers": list(tiers),
    }


def timing(n, q, rate=100_000, **fields):
    s = n * q
    ms = 1000 * s / rate
    return {
        "run_id": "test-run", "n": n, "nominal_q": q, "status": "ok",
        "actual_q": [q] * n, "s_phys": s, "visible_pairs": s * 2048,
        "unique_kv_bytes": n * 4096, "legality_evidence": "receipt.json",
        "correctness_evidence": "oracle.json", "samples_ms": [0.98 * ms, ms, 1.02 * ms],
        **fields,
    }


def failed(n, q, status="oom"):
    return {"run_id": "test-run", "n": n, "nominal_q": q, "status": status, "reason": "trace"}


def uniform_curve(report, q=4):
    return next(c for c in report["curves"] if c["nominal_q"] == q)


def stable_points(q=4):
    return [timing(n, q, 40_000 if n < 32 else {
        32: 94_000, 48: 97_000, 64: 99_000, 96: 100_000, 128: 99_500
    }[n]) for n in A1_N]


def test_penultimate_peak_and_measured_plateau_are_not_a_proven_upper():
    report = analyse_sweep(manifest(), stable_points())
    curve = uniform_curve(report)
    assert curve["s_peak"] == 96 * 4
    assert curve["s_90"] == curve["s_sat_uniform"] == 32 * 4
    assert curve["plateau_support_n"] == [32, 48, 64, 96, 128]
    assert curve["plateau_rate_per_s"] == pytest.approx(99_500)
    assert curve["bottleneck"] == "unresolved"
    assert curve["s_max_feasible_observed"] == 128 * 4
    assert curve["s_max_feasible_upper"] is curve["s_max_feasible"] is None
    assert uniform_curve(report, 64)["coverage_counts"]["open"] == len(A1_N)


def test_truncation_preserves_peak_but_refuses_nearly_flat_last_points():
    curve = uniform_curve(analyse_sweep(manifest(), stable_points()[:-1]))
    assert curve["saturation"] == "not_reached"
    assert curve["s_peak"] == 96 * 4
    assert curve["s_90"] is None
    assert curve["outstanding_n"] == [128]


def test_complete_but_still_rising_or_late_grid_is_not_a_plateau():
    rising = uniform_curve(analyse_sweep(manifest(), [timing(n, 4, n * 10) for n in A1_N]))
    assert rising["s_peak"] == 128 * 4 and rising["s_90"] is None
    late = [timing(n, 4, 100_000 if n >= 96 else 50_000) for n in A1_N]
    assert uniform_curve(analyse_sweep(manifest(), late))["s_90"] is None
    extended = manifest({"nominal_q": 4, "extra_n": [192]})
    assert uniform_curve(analyse_sweep(extended, late + [timing(192, 4)]))["s_90"] == 96 * 4


def test_unregistered_tail_and_unsuccessful_higher_points_do_not_close_grid():
    data = stable_points() + [timing(192, 4)]
    curve = uniform_curve(analyse_sweep(manifest(), data))
    assert curve["unplanned_n"] == [192]
    assert curve["s_90"] is None
    cfg = manifest({"nominal_q": 4, "extra_n": [192]})
    curve = uniform_curve(analyse_sweep(cfg, stable_points() + [failed(192, 4)]))
    assert curve["grid"][-1]["coverage"] == "blocked_at_point"
    assert curve["s_90"] is curve["s_max_feasible_upper"] is None


@pytest.mark.parametrize("status", ["invalid", "backend_unsupported", "oom"])
def test_gap_in_tail_is_not_bridged(status):
    data = [p if p["n"] != 64 else failed(64, 4, status) for p in stable_points()]
    curve = uniform_curve(analyse_sweep(manifest(), data))
    assert not curve["outstanding_n"]
    assert curve["coverage_counts"]["blocked_at_point"] == 1
    assert curve["s_90"] is None


def test_independent_bound_is_distinct_from_observed_and_exact_limits():
    bound = {"first_excluded_n": 100, "status": "oom", "evidence": "limit-witness.json"}
    cfg = manifest({"nominal_q": 4, "bound": bound, "extra_n": [99]})
    data = stable_points()[:-1] + [failed(100, 4)]
    curve = uniform_curve(analyse_sweep(cfg, data))
    assert curve["outstanding_n"] == [99]
    assert curve["s_90"] is None
    assert curve["s_max_feasible_observed"] == 96 * 4
    assert curve["s_max_feasible_upper"] == 99 * 4
    assert curve["s_max_feasible"] is None
    assert curve["grid"][-1]["status"] == "missing"
    assert curve["grid"][-1]["coverage"] == "excluded_by_bound"
    curve = uniform_curve(analyse_sweep(cfg, data + [timing(99, 4, 99_000)]))
    assert curve["s_max_feasible"] == 99 * 4
    assert curve["s_90"] == 32 * 4
    with pytest.raises(ValueError, match="contradicts"):
        analyse_sweep(cfg, data + [timing(128, 4)])
    with pytest.raises(ValueError, match="excluded-point receipt"):
        analyse_sweep(cfg, data[:-1])


def test_compute_label_needs_reviewed_profiles_at_onset_and_next_point():
    p = {"n": 32, "classification": "compute_bound_confirmed", "evidence": "n32.ncu-rep"}
    cfg = manifest({"nominal_q": 4, "profiles": [p]})
    curve = uniform_curve(analyse_sweep(cfg, stable_points()))
    assert curve["s_90"] == 128 and curve["bottleneck"] == "unresolved"
    cfg["tiers"][0]["profiles"].append(dict(p, n=48, evidence="n48.ncu-rep"))
    curve = uniform_curve(analyse_sweep(cfg, stable_points()))
    assert curve["bottleneck"] == "compute_bound_confirmed"
    cfg["tiers"][0]["profiles"][1]["classification"] = "memory_bound"
    assert uniform_curve(analyse_sweep(cfg, stable_points()))["bottleneck"] == "unresolved"
    assert uniform_curve(analyse_sweep(cfg, stable_points()[:-1]))["bottleneck"] == "unresolved"


def test_separate_legal_gemma_tiers_and_no_clipped_or_unproven_2b():
    data = [
        timing(1, 512),
        timing(2, 512, dual_block_evidence="dual.json", actual_q=[512, 511]),
        timing(3, 512, dual_block_evidence="dual.json"),
        timing(1, 32),
    ]
    report = analyse_sweep(manifest(model="diffusiongemma26b", work_metric="visible_pairs"), data)
    gemma = uniform_curve(report, 512)
    assert [c["nominal_q"] for c in report["curves"]] == [32, 64, 128, 256, 512]
    assert [p["status"] for p in gemma["grid"][:3]] == [
        "missing_dual_block_evidence", "not_full_tier", "measured",
    ]
    assert gemma["s_peak"] == 1536
    assert gemma["peak_rate_per_s"] == pytest.approx(100_000 * 2048)
    assert uniform_curve(report, 32)["s_peak"] == 32


def test_peak_tie_uses_smallest_s_and_exposes_samples():
    report = analyse_sweep(manifest(), [
        timing(3, 4, samples_ms=[1, 3, 12]),
        timing(1, 4, samples_ms=[0.9, 1, 2]),
    ])
    curve = uniform_curve(report)
    assert curve["s_peak"] == 4
    point = curve["grid"][0]["measurement"]
    assert point == pytest.approx(
        dict(n=1, s=4, median_ms=1, p95_ms=2, sample_count=3, rate_per_s=4000,
             mean_ms=1.3, stdev_ms=0.608276253, cv=0.46790481)
    )


@pytest.mark.parametrize("patch, message", [
    ({"run_id": "different"}, "mismatched run_id"),
    ({"stratum": {"timing_scope": "attn"}}, "mismatched stratum"),
    ({"samples_ms": [0, 1, 1]}, "positive finite samples"),
    ({"samples_ms": [float("nan"), 1, 1]}, "positive finite samples"),
    ({"samples_ms": [1, 1]}, "at least 3"),
    ({"actual_q": [True]}, "invalid actual_q"),
    ({"s_phys": 1}, "s_phys"),
])
def test_bad_input_fails_closed(patch, message):
    with pytest.raises(ValueError, match=message):
        analyse_sweep(manifest(), [timing(1, 4, **patch)])


def test_rejects_duplicate_receipts_and_timing_scope_mixup():
    point = timing(1, 4)
    with pytest.raises(ValueError, match="duplicate"):
        analyse_sweep(manifest(), [point, point])
    cfg = manifest()
    cfg["stratum"]["timing_scope"] = "iter"
    with pytest.raises(ValueError, match="timing source"):
        analyse_sweep(cfg, [point])


def test_a3_uses_actual_q_and_does_not_clamp_targets_to_truncated_edge():
    report = analyse_sweep(manifest(), [
        timing(1, 4), timing(2, 4), timing(1, 8), timing(3, 4), timing(4, 4),
    ])
    audit = audit_target_grid(report, 16)
    targets = {t["target_ratio"]: t for t in audit["targets"]}
    assert targets["0.25"]["status"] == "exact"
    assert targets["0.85"]["rounding_gap_s"] == pytest.approx(-1.6)
    assert targets["0.90"]["anchor_s"] == targets["1.00"]["anchor_s"] == 16
    assert targets["1.05"]["status"] == "above_observed_range"
    assert targets["1.05"]["anchor_s"] is None
    assert [a["s"] for a in audit["anchors"]] == [4, 8, 12, 16]
    assert audit["anchors"][1]["shapes"] == [{"n": 1, "nominal_q": 8}, {"n": 2, "nominal_q": 4}]
    with pytest.raises(ValueError, match="eligible measured"):
        audit_target_grid(report, 32)


def test_a3_only_claims_a_proven_upper_if_every_tier_has_a_bound():
    limits = [{"nominal_q": q, "bound": {"first_excluded_n": 2 if q < 64 else 1,
               "status": "resource_limit", "evidence": "static-model-limit.json"}}
              for q in [4, 8, 16, 32, 64]]
    data = [timing(1, 32)]
    data += [failed(t["bound"]["first_excluded_n"], t["nominal_q"], "resource_limit")
             for t in limits]
    assert audit_target_grid(analyse_sweep(manifest(*limits[:-1]), data), 32)[
        "targets"][-1]["status"] == "above_observed_range"
    audit = audit_target_grid(analyse_sweep(manifest(*limits), data), 32)
    assert audit["proven_upper"] == 32
    assert audit["targets"][-1]["status"] == "beyond_proven_upper"


def pair_arms():
    arms = []
    for q in ([8] * 4, [16, 8, 4, 4]):
        point = timing(4, 8, actual_q=q, nominal_q=q, stratum=manifest()["stratum"],
                       pair_id="pair", round_ids=[1, 2, 3], timing_evidence="interleave.json")
        arms.append(point)
    return arms


def test_pair_joins_round_ids_not_array_positions_and_requires_match_evidence():
    uniform, mixed = pair_arms()
    uniform["samples_ms"] = [1, 3, 10]
    mixed.update(round_ids=[3, 1, 2], samples_ms=[60, 2, 12])
    result = analyse_mixed_pair(uniform, mixed, work_match_evidence="range-oracle.json")
    assert result["match"] == "strict_match" and result["strict_ratio"] == 4
    assert analyse_mixed_pair(uniform, mixed)["strict_ratio"] is None
    mixed["visible_pairs"] += 1
    result = analyse_mixed_pair(uniform, mixed, work_match_evidence="not-enough.json")
    assert result["match"] == "semantic_partial_match"
    assert result["work_mismatches"] == ["visible_pairs"]
    assert result["strict_ratio"] is None and result["median_paired_ratio"] == 4
    mixed["round_ids"] = [3, 1, 5]
    with pytest.raises(ValueError, match="rounds do not match"):
        analyse_mixed_pair(uniform, mixed)


def test_cross_n_or_different_total_work_cannot_be_strict():
    uniform, mixed = pair_arms()
    mixed.update(n=3, actual_q=[16, 8, 8], nominal_q=[16, 8, 8])
    assert analyse_mixed_pair(uniform, mixed)["match"] == "cross_n_match"
    mixed.update(actual_q=[16, 8, 4], nominal_q=[16, 8, 4])
    result = analyse_mixed_pair(uniform, mixed)
    assert result["match"] == "legal_unmatched" and result["median_paired_ratio"] is None


def test_cross_backend_override_does_not_waive_other_stratum_fields():
    uniform, mixed = pair_arms()
    mixed["stratum"]["backend"] = "different"
    with pytest.raises(ValueError, match="different pair strata"):
        analyse_mixed_pair(uniform, mixed, work_match_evidence="work.json")
    assert analyse_mixed_pair(uniform, mixed, work_match_evidence="work.json",
                              cross_backend=True)["match"] == "strict_match"
    mixed["stratum"]["timing_scope"] = "attn"
    with pytest.raises(ValueError, match="different pair strata"):
        analyse_mixed_pair(uniform, mixed, work_match_evidence="work.json", cross_backend=True)


def test_cli_reads_json_and_jsonl(tmp_path, capsys):
    cfg, data = tmp_path / "manifest.json", tmp_path / "sweep.jsonl"
    cfg.write_text(json.dumps(manifest()))
    data.write_text("\n".join(map(json.dumps, stable_points())))
    assert main([str(cfg), str(data), "--ref-s", "128"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert uniform_curve(report)["s_90"] == report["target_grid"]["ref_s"] == 128
