from dataclasses import dataclass
import json
from pathlib import Path

import pytest

from bdlm_serving.runtime.mixedq_budget_solver import Action
from bdlm_serving.runtime.mixedq_budget_solver import solve_priced

import mixedq_policy as policy


def linear_db(concurrency=1, *, error=0.2, row_limit=32):
    points = {4: 10.0, 8: 10.05, 16: 10.10, 32: 10.75}
    return policy.StaticTimeDB(
        [
            policy.TimeSample(concurrency, total_q, p50_ms)
            for total_q, p50_ms in points.items()
        ],
        runtime_row_limit=row_limit,
        calibration_errors={concurrency: error},
    )


def four_tier_menu(*gains):
    return tuple(
        Action(offer=q, rows=q, gain=gain)
        for q, gain in zip((4, 8, 16, 32), gains)
    )


def llada_block_policy(*args, **kwargs):
    kwargs.setdefault("model_block_rows", policy.LLADA_BLOCK_ROWS)
    return policy.EdgeR2Policy(*args, **kwargs)
    return tuple(
        Action(offer=q, rows=q, gain=gain)
        for q, gain in zip((4, 8, 16, 32), gains)
    )


@dataclass(frozen=True)
class EmptyTimeDB:
    runtime_row_limit: int = 32

    def slice_for(self, concurrency):
        return policy.TimeSlice(concurrency=concurrency, points=())

    def blocked_any(self):
        return False


def test_fixed_curve_exact_and_interpolation():
    db = policy.StaticTimeDB(
        [
            policy.TimeSample(16, 64, 15.2),
            policy.TimeSample(16, 80, 17.2),
        ],
        runtime_row_limit=256,
    )
    assert policy.fixed_concurrency_lookup(db, 16, 64)["status"] == "exact"
    interpolation = policy.fixed_concurrency_lookup(db, 16, 72)
    assert interpolation["status"] == "interp_S"
    assert interpolation["time_ms"] == pytest.approx(16.2)
    assert interpolation["anchors"] == [(16, 64), (16, 80)]
    assert policy.fixed_concurrency_lookup(db, 16, 96)["time_ms"] is None


def test_edge_lookup_interpolates_and_extrapolates_both_sides():
    db = policy.StaticTimeDB(
        [
            policy.TimeSample(16, total_q, 12 + 0.05 * total_q)
            for total_q in (64, 72, 80, 88)
        ],
        runtime_row_limit=256,
    )
    expected = {
        60: ("edge_low", 15.0),
        64: ("exact", 15.2),
        75: ("interp_S", 15.75),
        96: ("edge_high", 16.8),
    }
    for total_q, (status, time_ms) in expected.items():
        receipt = policy.edge_concurrency_lookup(db, 16, total_q)
        assert receipt["status"] == status
        assert receipt["time_ms"] == pytest.approx(time_ms)
        assert all(anchor[0] == 16 for anchor in receipt["anchors"])


def test_blocked_anchor_blocks_an_edge_extrapolation():
    db = policy.StaticTimeDB(
        [
            policy.TimeSample(16, total_q, 12 + 0.05 * total_q)
            for total_q in (64, 72, 80, 88)
        ],
        runtime_row_limit=256,
        blocked=[(16, 62)],
    )
    assert policy.edge_concurrency_lookup(db, 16, 60)["status"] == "unsupported"
    assert policy.edge_concurrency_lookup(db, 16, 62)["status"] == "unsupported"


def test_soft_target_uses_frozen_floor_formula():
    assert policy.soft_row_target(2) == 18
    assert policy.soft_row_target(4) == 36
    assert policy.soft_row_target(8) == 72
    assert policy.soft_row_target(16) == 145
    assert policy.soft_row_target(32) == 290
    assert policy.soft_row_target(64) == 580
    assert policy.soft_row_target(256) == 2320


def test_gemma_physical_rows_scale_llada_edge_r2_target():
    assert policy.LLADA_BLOCK_ROWS == 32
    assert policy.GEMMA_BLOCK_ROWS == 256
    assert policy.GEMMA_ROWS_PER_LLADA_ROW == 8
    assert policy.llada_edge_r2_soft_rows(16) == 145
    assert policy.llada_edge_r2_soft_rows(64) == 580
    assert policy.scale_llada_rows_to_gemma(580) == 4640
    assert policy.gemma_edge_r2_soft_rows(16) == 1160
    assert policy.gemma_edge_r2_soft_rows(64) == 4640
    policy_instance = llada_block_policy(linear_db(), configured_concurrency=64)
    assert policy_instance.row_target == 4640


def test_soft_target_is_not_a_hard_floor_for_supported_mandatory_actions():
    db = policy.StaticTimeDB(
        [policy.TimeSample(2, 16, 10.2), policy.TimeSample(2, 32, 10.3)],
        runtime_row_limit=32,
        calibration_errors={2: 0.0},
    )
    mandatory_menu = (Action(16, 16, 3), Action(32, 32, 3))
    receipt = llada_block_policy(
        db,
            configured_concurrency=2,
        arm="control",
        row_target=4,
    ).plan_menus([mandatory_menu, mandatory_menu])
    assert receipt["row_target"] == 4
    assert receipt["row_limit"] == 32
    assert receipt["actual_q"] == 32
    assert receipt["soft_row_overrun"] == 28
    assert all(action["offer"] == 16 for action in receipt["actions"])


def test_headroom_zero_gain_is_allowed_only_in_include_zero_arm():
    db = linear_db()
    menu = four_tier_menu(1, 1, 1, 1)
    positive = llada_block_policy(db, 1, arm="positive", row_target=4).plan_menus([menu])
    include_zero = llada_block_policy(db, 1, arm="include_zero", row_target=4).plan_menus([menu])

    assert positive["actions"][0]["offer"] == 4
    assert positive["headroom"]["changed"] == 0
    assert positive["headroom"].get("zero", 0) == 0
    assert include_zero["actions"][0]["offer"] == 32
    assert include_zero["headroom"]["changed"] == 1
    assert include_zero["headroom"]["zero"] == 1
    assert include_zero["headroom"]["upper_fraction"] == pytest.approx(0.095)
    assert include_zero["soft_row_overrun"] == 28
    assert include_zero["predicted_iter"]["time_ms"] == pytest.approx(10.75)


def test_headroom_searches_past_first_upgrade_and_physical_cap():
    db = linear_db()
    menu = four_tier_menu(1, 2, 3, 4)
    receipt = llada_block_policy(db, 1, arm="include_zero", row_target=4).plan_menus([menu])
    assert receipt["actions"][0]["offer"] == 32
    assert receipt["headroom"]["upper_fraction"] <= 0.10


def test_control_does_not_apply_soft_headroom():
    db = linear_db()
    receipt = llada_block_policy(
        db,
        1,
        arm="control",
        row_target=4,
    ).plan_menus([four_tier_menu(1, 2, 3, 4)])
    assert receipt["actions"][0]["offer"] == 4
    assert receipt["headroom"]["changed"] == 0
    assert receipt["fallback_reason"] is None


def test_uncalibrated_time_slice_disallows_headroom():
    db = policy.StaticTimeDB(
        [policy.TimeSample(1, 4, 10.0), policy.TimeSample(1, 8, 10.05)],
        runtime_row_limit=32,
    )
    receipt = llada_block_policy(
        db,
        1,
        arm="include_zero",
        row_target=4,
    ).plan_menus([four_tier_menu(1, 1, 1, 1)])
    assert receipt["actions"][0]["offer"] == 4
    assert receipt["headroom"]["reason"] == "uncalibrated_or_no_slack"


def test_static_tpf_surface_supplies_model_menus_without_model_executor():
    db = linear_db()
    surface = policy.StaticTPFSurface(
        [{"rid": "gemma-request-0", "actions": four_tier_menu(1, 1, 2, 4)}]
    )
    policy_instance = llada_block_policy(db, 1, arm="include_zero", row_target=4)
    receipt = policy_instance.plan(surface)
    assert isinstance(surface, policy.TPFSurface)
    assert receipt["frozen_base_allocator"] == policy.FROZEN_BASE_ALLOCATOR
    assert receipt["base_allocator_path"] == "native_numeric_then_solve_priced"
    assert receipt["native_allocator_compatible"] is True


def test_gemma_two_block_actions_take_the_archived_solve_priced_path():
    gemma_menu = tuple(
        Action(offer=offer, rows=rows, gain=1)
        for offer, rows in zip((32, 64, 128, 256, 512), (32, 64, 128, 256, 512))
    )
    llada_menu = tuple(
        Action(offer=offer, rows=rows, gain=1)
        for offer, rows in zip((4, 8, 16, 32, 64), (4, 8, 16, 32, 64))
    )
    assert policy.native_packed_menu_compatible([llada_menu]) is True
    assert policy.native_packed_menu_compatible([gemma_menu]) is False


def test_base_plan_has_solve_priced_parity_with_frozen_call():
    db = policy.StaticTimeDB(
        [
            policy.TimeSample(2, 8, 20.05),
            policy.TimeSample(2, 16, 20.10),
        ],
        runtime_row_limit=64,
        calibration_errors={2: 0.05},
    )
    menus = [four_tier_menu(1, 2, 3, 4), four_tier_menu(2, 3, 4, 5)]
    policy_instance = llada_block_policy(
        db,
        configured_concurrency=2,
        arm="include_zero",
        row_target=16,
    )
    receipt = policy_instance.plan_menus(menus)

    def frozen_lookup(rows, flags=0):
        return policy.edge_concurrency_lookup(db, 2, rows)

    reference, _ = solve_priced(menus, row_limit=16, lookup=frozen_lookup)
    assert reference is not None
    assert receipt["solver"] == "price"
    assert receipt["price_fallback"] is False
    assert receipt["configured_concurrency"] == 2
    assert receipt["active_concurrency"] == 2
    assert receipt["row_target"] == 16
    assert receipt["base_actual_q"] == reference.rows
    assert receipt["base_predicted_m2t"] == reference.gain
    assert [action["offer"] for action in receipt["base_actions"]] == [a.offer for a in reference.actions]
    assert [action["predicted_m2t"] for action in receipt["base_actions"]] == [a.gain for a in reference.actions]
    assert receipt["base_time_receipt"]["time_ms"] == pytest.approx(reference.time_ms)


def test_drain_active_n_without_time_slice_uses_no_clock_not_headroom():
    db = policy.StaticTimeDB(
        [policy.TimeSample(2, 8, 20.1), policy.TimeSample(2, 16, 20.2)],
        runtime_row_limit=64,
        calibration_errors={2: 0.0},
    )
    policy_instance = llada_block_policy(db, configured_concurrency=2, row_target=64)
    receipt = policy_instance.plan_menus([four_tier_menu(1, 2, 3, 4)])
    assert receipt["configured_concurrency"] == 2
    assert receipt["active_concurrency"] == 1
    assert receipt["row_target"] == 64
    assert receipt["row_limit"] == 64
    assert receipt["timing_context"] == "missing"
    assert receipt["fallback_reason"] == "missing_batch_gain_only"
    assert receipt["solver"] == "price"
    assert receipt["fallback_start"] == "cheapest_legal"
    assert receipt["fallback_final"] == "missing_batch_gain_only"
    assert receipt["predicted_iter"] is None
    assert receipt["actions"][0]["offer"] == 32
    assert "headroom" not in receipt


def test_real_archived_entry_and_parameters_are_pinned():
    assert policy.REAL_ENTRY == "tools/mixedq_scheduler32:main"
    assert policy.REAL_LAUNCH_ENTRY == "tools/mixedq_serving_speed_matrix.sh:main"
    assert policy.REAL_LAUNCH_COMMAND == (
        "bash tools/mixedq_serving_speed_matrix.sh RUN GPU 16 32 64 128 256"
    )
    params = policy.REAL_REFERENCE_PARAMETERS
    assert params["cohort"] == "extension90"
    assert params["seed"] == 20261206
    assert params["fixed_request_count"] == 2048
    assert params["generation_cap"] == 512
    assert params["decoder_moe_arm"] == "tuned_decoder_moe"
    assert params["use_price_solver"] is True
    assert params["native_numeric_menus"] is True
    assert params["timedb_context"] == "prompt32"
    assert params["timedb_phases"] == ("head", "joint")
    assert params["row_target_formula"] == "max_concurrency * 2320 // 256"
    assert policy.EDGE_R2_PROVENANCE == "archive/mixedq-llada-edge-r2-20261206@f632bff"


def test_no_clock_fallback_never_quotes_latency():
    policy_instance = llada_block_policy(
        EmptyTimeDB(),
        1,
        arm="control",
        row_target=32,
    )
    receipt = policy_instance.plan_menus([four_tier_menu(1, 2, 3, 4)])
    assert receipt["fallback_reason"] == "missing_batch_gain_only"
    assert receipt["actions"][0]["offer"] == 32
    assert receipt["fallback_final"] == "missing_batch_gain_only"
    assert receipt["predicted_iter"] is None


def test_missing_slice_with_global_blocked_keeps_safe_default_fallback():
    db = policy.StaticTimeDB(
        [policy.TimeSample(2, 256, 10.0)],
        runtime_row_limit=512,
        calibration_errors={2: 0.0},
        blocked=[(4, 32)],
    )
    receipt = policy.EdgeR2Policy(db, configured_concurrency=4, row_target=256).plan_menus(
        [
            [Action(8, 8, 9), Action(16, 16, 8), Action(256, 256, 0)],
        ]
    )
    assert db.blocked_any() is True
    assert receipt["active_concurrency"] == 1
    assert receipt["timing_context"] == "missing"
    assert receipt["fallback_reason"] == "no_supported_runtime"
    assert receipt["fallback_start"] == "safe_default"
    assert receipt["fallback_final"] == "safe_default"
    assert receipt["solver"] == "price"
    assert receipt["predicted_iter"] is None
    assert [(row["offer"], row["predicted_m2t"]) for row in receipt["actions"]] == [(256, 0)]


def test_unsupported_safe_wave_over_limit_uses_cheapest_legal_rows():
    db = policy.StaticTimeDB(
        [policy.TimeSample(2, 256, 10.0)],
        runtime_row_limit=512,
        calibration_errors={2: 0.0},
        blocked=[(4, 16)],
    )
    receipt = policy.EdgeR2Policy(db, configured_concurrency=4, row_target=128).plan_menus(
        [
            [Action(32, 32, 9), Action(128, 128, 8), Action(256, 256, 0), Action(512, 512, 1)],
        ]
    )
    assert receipt["fallback_reason"] == "no_supported_runtime_use_minimum_legal_rows"
    assert receipt["fallback_start"] == "safe_default"
    assert receipt["fallback_final"] == "cheapest_legal"
    assert [(row["offer"], row["quoted_rows"]) for row in receipt["actions"]] == [(32, 32)]


def test_native_pack_below_64_has_same_landed_decision_as_contract_oracle():
    db = policy.StaticTimeDB(
        [
            policy.TimeSample(2, total_q, p50_ms)
            for total_q, p50_ms in ((64, 20.0), (96, 20.2), (128, 20.5))
        ],
        runtime_row_limit=128,
        calibration_errors={2: 0.0},
    )
    menus = [
        [Action(32, 32, 2), Action(64, 64, 3)],
        [Action(64, 64, 4), Action(32, 32, 2)],
        [Action(32, 32, 1), Action(64, 64, 6)],
    ]
    lookup = policy.EdgeR2Policy(db, configured_concurrency=2).lookup

    def contract_lookup(rows, flags=0):
        return lookup(rows, flags, active_concurrency=2)

    reference = policy.native_pack_reference_decision(
        menus,
        row_limit=128,
        lookup=contract_lookup,
    )
    current, _ = solve_priced(menus, row_limit=128, lookup=contract_lookup)
    assert reference is not None and current is not None
    assert [action.offer for action in reference.actions] == [action.offer for action in current.actions]
    assert reference.rows == current.rows
    assert reference.gain == current.gain
    assert reference.time_receipt["status"] == current.time_receipt["status"]


def test_drain_prices_headroom_upgrade_on_same_active_slice_as_base():
    db = policy.StaticTimeDB(
        [policy.TimeSample(1, q, ms) for q, ms in ((256, 10.0), (512, 10.95))],
        runtime_row_limit=512, calibration_errors={1: 0.},
    )
    receipt = policy.EdgeR2Policy(db, configured_concurrency=2, row_target=512).plan_menus(
        [[Action(256, 256, 1), Action(512, 512, 1)]]
    )
    assert receipt["base_actual_q"] == 256
    assert receipt["actual_q"] == 512
    assert receipt["predicted_iter"]["anchors"] == [(1, 512)]


def test_pure_gemma_block_and_two_block_safe_menus():
    block_db = policy.StaticTimeDB(
        [policy.TimeSample(2, 256, 10.0)],
        runtime_row_limit=512,
        calibration_errors={2: 0.0},
        blocked=[(4, 256)],
    )
    block_receipt = policy.EdgeR2Policy(
        block_db,
        configured_concurrency=4,
        row_target=256,
    ).plan_menus([[Action(256, 256, 0)]])
    assert block_receipt["fallback_start"] == "safe_default"
    assert block_receipt["fallback_final"] == "safe_default"
    assert [(row["offer"], row["quoted_rows"], row["predicted_m2t"]) for row in block_receipt["actions"]] == [
        (256, 256, 0)
    ]

    two_block_db = policy.StaticTimeDB(
        [policy.TimeSample(2, 512, 10.0)],
        runtime_row_limit=512,
        calibration_errors={2: 0.0},
        blocked=[(4, 512)],
    )
    two_block_receipt = policy.EdgeR2Policy(
        two_block_db,
        configured_concurrency=4,
        row_target=512,
    ).plan_menus([[Action(512, 512, 0)]])
    assert two_block_receipt["fallback_start"] == "safe_default"
    assert two_block_receipt["fallback_final"] == "safe_default"
    assert [(row["offer"], row["quoted_rows"], row["predicted_m2t"]) for row in two_block_receipt["actions"]] == [
        (512, 512, 0)
    ]


def test_archived_default_not_in_predicted_menu_creates_zero_safe_action():
    menu = [Action(512, 512, 7)]
    safe = policy.frozen_safe_action(
        menu,
        block_rows=policy.GEMMA_BLOCK_ROWS,
        quoted_default=Action(256, 7, 0., 2),
    )
    assert safe == policy.Action(offer=256, rows=7, gain=0.0, flags=2)
    assert policy.archived_default_offer(policy.GEMMA_BLOCK_ROWS, (512,)) == 512
    with pytest.raises(policy.PolicyInputError, match="neither B=256 nor 2B=512"):
        policy.archived_default_offer(policy.GEMMA_BLOCK_ROWS, (32, 64))


def test_bs8_policy_change_sidecar_records_missing_old_receipt_gap():
    sidecar = json.loads(
        (Path(__file__).resolve().parents[2] / "archive/gemma-serving-fifo/policy-change-bs8-sidecar.json")
        .read_text()
    )
    assert sidecar["schema"] == "gemma-serving-policy-change-sidecar-v2"
    assert sidecar["batch_size"] == 8
    assert sidecar["change_sets"]["drainfix_3a878e2"]["commit"] == "3a878e2"
    assert sidecar["change_sets"]["drainfix_3a878e2"]["mixedq_bs8_formal_receipt"] is True
    assert sidecar["change_sets"]["current_uncommitted_policy_changes"]["included_in_3a878e2"] is False
    assert sidecar["change_sets"]["current_uncommitted_policy_changes"]["mixedq_bs8_formal_receipt"] is False
    assert sidecar["conclusion"]["commit_3a878e2_bs8_formal_available"] is True
    assert sidecar["conclusion"]["commit_3a878e2_receipt_valid_for_current_change_set"] is False
    assert sidecar["conclusion"]["current_change_set_vs_3a878e2_behavior"] == (
        "unknown_without_current_change_set_rerun_or_paired_replay"
    )
    assert sidecar["conclusion"]["current_change_set_bs8_formal_required"] is True
    assert sidecar["conclusion"]["old_policy_comparison_requires_run"] is True
    assert sidecar["conclusion"]["full_active_waves_affected_by_drainfix_3a878e2"] is False
    assert sidecar["conclusion"]["drain_partial_waves_affected_by_drainfix_3a878e2"] is True
    assert sidecar["conclusion"]["requires_paired_or_rerun"] is True
    assert sidecar["evidence"]["native_bs8"]["method"] == "native"
    assert sidecar["evidence"]["native_bs8"]["policy_affected"] is False
    assert sidecar["evidence"]["mixedq_pre_fix_bs8"] is None
    corrected = sidecar["evidence"]["mixedq_corrected_bs8"]
    assert corrected["change_set"] == "drainfix_3a878e2"
    assert corrected["valid_for_current_change_set"] is False
    assert corrected["scope"] == "measurement"
    assert corrected["formal_measurement_complete"] is True
    assert corrected["status"] == "complete"
    assert corrected["completed_requests"] == 2048
    assert corrected["measurement_input_sha256"] == (
        sidecar["evidence"]["native_bs8"]["measurement_input_sha256"]
    )
    assert sidecar["evidence"]["mixedq_current_change_set_bs8"] is None
    assert [row["batch_size"] for row in sidecar["required_mixedq_retests_after_policy_changes"]] == [
        2, 4, 8, 16, 32, 64
    ]


def test_rejects_mismatched_menu_count_and_bad_arm():
    db = linear_db()
    with pytest.raises(policy.PolicyInputError, match="expected 1"):
        policy.EdgeR2Policy(db, 1).plan_menus([])
    with pytest.raises(policy.PolicyInputError, match="arm"):
        policy.EdgeR2Policy(db, 1, arm="hard_target_10_percent")
