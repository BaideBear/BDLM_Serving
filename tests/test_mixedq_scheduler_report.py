from types import SimpleNamespace

import pytest

from tools import mixedq_llada_host_kv_report as host_kv_report, mixedq_scheduler_report as scheduler_report
from tools.mixedq_scheduler_report import (
    _summarize_near_host, _summarize_row_target_abba, equal_q_metrics, summarize_solver_replay, summarize_solver_shadow,
)


@pytest.mark.parametrize("concurrency", (8, 32, 128))
def test_quality_receipts_score_first_fifo_cycle_without_changing_timed_windows(concurrency):
    prompt_order = [(index, index+11) for index in reversed(range(90))]
    admissions = [(f"fifo-{offset:04d}-task-{index:03d}", length, 9*(offset//concurrency))
                  for offset, (index, length) in enumerate(prompt_order)]
    initial = [[rid, length] for rid, length, wave in admissions if wave == 0]
    tokenizer = SimpleNamespace(eos_token_id=999, decode=lambda ids, **kwargs: str(ids[0]))
    tasks = {index: index for index in range(90)}
    rows = [dict(rid=rid, index=index, decoder_F=2, decoder_Q=16,
                 after_round=wave+2-scheduler_report.WARMUP-1,
                 reason="eos", output_ids=[index, 999])
            for (index, _), (rid, _, wave) in zip(prompt_order, admissions, strict=True)]
    final_completion = admissions[-1][2]+2
    quality = dict(requests=rows, quality_completed_at_wave=final_completion,
                   followup={"decoder_F": max(32, final_completion-scheduler_report.WARMUP-32)})
    if concurrency < 90:
        quality["fifo_admissions"] = admissions

    def evaluate():
        return scheduler_report._score_registered_cases(
            quality, prompt_order, initial, tokenizer, tasks, {}, 2,
            lambda text, index: {"correct": text == str(index)})

    refs, scored, complete, final = evaluate()
    assert len(refs) == 90 and all(row["correct"] for row in scored.values())
    assert complete == final_completion and final == max(72, final_completion)
    if concurrency < 90:
        rid, length, wave = admissions[-1]
        admissions[-1] = (rid.replace("0089", "0179"), length, wave)
        with pytest.raises(ValueError, match="first cycle"):
            evaluate()
        admissions[-1] = (rid, length, wave)
        rows[-1]["decoder_F"] = 4
        with pytest.raises(ValueError, match="invalid prompt completion"):
            evaluate()


@pytest.mark.parametrize("change", ({}, {"ownership_compact_waves": 31},
                                    {"ownership_expanded_waves": 1}, {"slot_prefix_groups": 0}))
def test_combined_host_kv_requires_both_runtime_paths(monkeypatch, change):
    row = dict(ownership_compact_waves=32, ownership_checked_rows=4096, slot_prefix_waves=32,
               prefix_groups=256, slot_prefix_groups=256, wall_ms=2048, prefill_Q=1024, prefill_F=32,
               first_round=0, decoder_F=32)
    windows = [(0, row, row), (32, row | {"first_round": 32} | change, row)]
    monkeypatch.setattr(host_kv_report, "_matched_host_kv_windows",
                        lambda _: ({"matched_quality_receipts": 90}, (), windows))
    if change:
        with pytest.raises(ValueError, match="lacks proof"):
            host_kv_report._combined_coverage(None, object())
    else:
        result = host_kv_report._combined_coverage(None, object())
        assert result["matched_quality_receipts"] == 90
        assert [w["candidate_wall_ms"] for w in result["windows"]] == [64, 64]


def test_combined_host_kv_without_historical_control_does_not_claim_a_matched_trajectory(tmp_path, monkeypatch):
    row = dict(first_round=0, decoder_F=32, ownership_compact_waves=32, ownership_checked_rows=4096,
               slot_prefix_waves=32, prefix_groups=256, slot_prefix_groups=256,
               wall_ms=2048, prefill_Q=1024, prefill_F=32)
    windows = [row, dict(row, first_round=32)]
    monkeypatch.setattr(host_kv_report, "load_json", lambda path: dict(steady_windows=windows))
    result = host_kv_report._combined_coverage(tmp_path)
    assert "matched_quality_receipts" not in result
    assert all("same_trajectory_control_wall_ms" not in w for w in result["windows"])
    del windows[1]["first_round"]
    with pytest.raises(ValueError, match="lacks proof"):
        host_kv_report._combined_coverage(tmp_path)


@pytest.mark.parametrize("change", ({}, {"native_paid_span_snapshots": 0},
                                    {"native_paid_span_snapshots": 254}, {"native_paid_snapshot_waves": 31},
                                    {"first_round": 0}))
def test_native_paid_span_requires_runtime_coverage_in_both_windows(tmp_path, monkeypatch, change):
    first = dict(first_round=0, decoder_F=32, native_paid_snapshot_waves=32,
                 native_paid_snapshots=255, native_paid_span_snapshots=255)
    second = first | {"first_round": 32} | change
    monkeypatch.setattr(host_kv_report, "load_json", lambda _: dict(steady_windows=[first, second]))
    if change:
        with pytest.raises(ValueError, match="did not cover"):
            host_kv_report._native_paid_span_coverage(tmp_path)
    else:
        assert host_kv_report._native_paid_span_coverage(tmp_path) == [
            {"first_wave": 0, "native_snapshots": 255}, {"first_wave": 32, "native_snapshots": 255}]


@pytest.mark.parametrize("change", (
    {},
    {"prefix_alias_index_waves": 31},
    {"typed_prefix_rows": 4097},
    {"typed_prefix_waves": 0},
    {"layout_phase_waves": 32},
    {"split_prefix_groups": 255},
    {"ownership_checked_rows": 4095},
))
def test_layout_binding_coverage_requires_both_paths_without_weakening_kv_checks(monkeypatch, change):
    control = dict(
        first_round=0, decoder_F=32, ownership_compact_waves=32, ownership_checked_rows=4096,
        slot_prefix_waves=32, prefix_groups=256, slot_prefix_groups=256, split_prefix_groups=256,
        split_prefix_waves=32, wall_ms=2048, prefill_Q=1024, prefill_F=32, actual_Q=2048,
        compiled_layout_ms=320, decoder_bind_ms=256, standalone_prefill_wall_ms=640, forward_cuda_ms=960,
    )
    candidate = dict(
        control, prefix_alias_index_waves=32, prefix_alias_reused_slots=2400,
        typed_prefix_waves=32, typed_prefix_rows=3100,
    ) | change
    monkeypatch.setattr(host_kv_report, "_matched_host_kv_windows",
                        lambda _: ({"matched_quality_receipts": 90}, ("actual_Q",), [(0, candidate, control)]))
    if change:
        with pytest.raises(ValueError, match="lacks matched runtime coverage"):
            host_kv_report._layout_binding_coverage(None, None)
    else:
        result = host_kv_report._layout_binding_coverage(None, None)
        assert result["matched_quality_receipts"] == 90
        window, = result["windows"]
        assert window["layout_ms_per_wave"] == 10
        assert window["typed_prefix_rows"] == 3100
        assert window["ownership_checked_rows"] == 4096


def test_equal_q_independently_measures_wall_tpf_delivery_and_matching():
    opt = dict(decoder_F=64, actual_Q=100_000, M2T=200, committed=200, wall_ms=640)
    higher_tpf = dict(opt, actual_Q=100_500, M2T=400, committed=240, wall_ms=700)
    rows = equal_q_metrics(higher_tpf, opt)
    assert rows["q_matched"] and rows["beats_tpf"] and rows["beats_delivered_tps"]
    assert not rows["beats_wall"] and not rows["meets_latency_goal"]
    reduced_wall = dict(opt, wall_ms=512)
    assert equal_q_metrics(reduced_wall, opt)["meets_latency_goal"]
    different_q = dict(reduced_wall, actual_Q=100_501)
    assert not equal_q_metrics(different_q, opt)["beats_wall"]


@pytest.mark.parametrize("change", ("none", "first_omits", "twice", "traced", "uncharged"))
def test_charged_small_pool_prime_audits_first_window(monkeypatch, tmp_path, change):
    candidate, control = (tmp_path / k for k in ("candidate", "control"))
    base = dict(mib=0, setup_ms=.2, transient_active_bytes=0, charged_first_window=True,
                reserved_small_bytes_before=4 << 20, reserved_small_bytes_after=4 << 20, device_allocs=0)
    primed = dict(base, mib=4, setup_ms=100., transient_active_bytes=4 << 20,
                  reserved_small_bytes_after=6 << 20, device_allocs=1)
    summaries = {arm / "summary.json": dict(prompt_small_pool_prime=receipt)
                 for arm, receipt in ((candidate, primed), (control, base))}
    first = dict(wall_ms=3200., standalone_prefill_wall_ms=1400., prompt_small_pool_charged_ms=100.)
    second = dict(wall_ms=3000.)
    windows = [
        (0, first, dict(first, prompt_small_pool_charged_ms=.2)),
        (32, second, dict(second)),
    ]
    if change == "first_omits":
        first.pop("prompt_small_pool_charged_ms")
    elif change == "twice":
        second["prompt_small_pool_charged_ms"] = 100.
    elif change == "traced":
        summaries[candidate / "summary.json"]["prompt_trace"] = []
    elif change == "uncharged":
        primed["charged_first_window"] = False
    monkeypatch.setattr(host_kv_report, "load_json", summaries.__getitem__)
    monkeypatch.setattr(host_kv_report, "_matched_host_kv_windows",
                        lambda _: ({"matched_quality_receipts": 90}, (), windows))
    monkeypatch.setattr(host_kv_report, "first_window_prefill_tail", lambda *args: {"waves": 32})
    if change != "none":
        with pytest.raises(ValueError, match="charged to the first window"):
            host_kv_report.audit_charged_small_pool_prime(candidate, control)
    else:
        result = host_kv_report.audit_charged_small_pool_prime(candidate, control)
        assert result["matched_quality_receipts"] == 90
        assert result["candidate"]["wall_ms_per_wave"] == [100., 93.75]
        assert result["candidate"]["setup"]["setup_ms"] == 100.


def test_host_kv_pair_requires_split_read_audit_when_requested(tmp_path, monkeypatch):
    mixed, optimus, control = (tmp_path / k for k in ("mixed", "optimus", "control"))
    for lane in (mixed, optimus):
        lane.mkdir()
        (lane / "exit").write_text("0\n")
    win = dict(decoder_F=32, actual_Q=1000, M2T=250, committed=200, wall_ms=2000,
               numeric_fallback_rounds=0)
    arm = dict(win, decoder_F=64, target_Q=1150, underfilled=0, fallback_rounds=0,
               first_window={"row_target_overruns": 0}, blocks=[win, win])
    monkeypatch.setattr(host_kv_report, "read_steady_row_targets", lambda *args: {
        "n": 128, "seed": 20261204, "sglang": [arm], "optimus": arm,
    })
    monkeypatch.setattr(host_kv_report, "load_json", lambda _: {
        "host_kv_leases": True, "fifo_backlog": 128, "prefill_row_limit": 8192, "admission_trace": False,
    })
    called = []
    monkeypatch.setattr(host_kv_report, "audit_split_read_prefix",
                        lambda *args: called.append(args) or {"matched_quality_receipts": 90})
    args = (mixed, optimus, 128, 1150, None, None)
    assert "split_read_ab" not in host_kv_report.read_pair(*args)
    assert not called
    audit = host_kv_report.read_pair(*args, split_read_control=control)["split_read_ab"]
    assert audit["matched_quality_receipts"] == 90
    assert called == [(mixed / "1-q1150/n128/1-tuned_decoder_moe", control)]


@pytest.mark.parametrize("diagnostic", ("none", "historical", "coordinate"))
def test_closing_diagnostics_cannot_pass_the_online_gate(tmp_path, monkeypatch, diagnostic):
    mixed, optimus = (tmp_path / k for k in ("mixed", "optimus"))
    for lane in (mixed, optimus):
        lane.mkdir()
        (lane / "exit").write_text("0\n")
    window = dict(decoder_F=32, actual_Q=15000, M2T=2000, committed=1200, wall_ms=1600,
                  numeric_fallback_rounds=0)
    opt_window = window | {"wall_ms": 2400}
    arm = window | dict(decoder_F=64, target_Q=480, underfilled=0, fallback_rounds=0,
                        first_window={"row_target_overruns": 0}, blocks=[window, window])
    opt = arm | dict(wall_ms=2400, blocks=[opt_window, opt_window])
    monkeypatch.setattr(host_kv_report, "read_steady_row_targets", lambda *args: {
        "n": 32, "seed": 20261204, "sglang": [arm], "optimus": opt,
    })
    monkeypatch.setattr(host_kv_report, "load_json", lambda _: {
        "host_kv_leases": True, "fifo_backlog": 32, "prefill_row_limit": 8192, "admission_trace": False,
        "closing_timedb_sha256": (host_kv_report.HISTORICAL_CLOSING_DIAGNOSTIC_SHA
                                  if diagnostic == "historical" else "other"),
        "diagnostic": "closing_coordinate_profile" if diagnostic == "coordinate" else None,
    })
    result = host_kv_report.read_pair(mixed, optimus, 32, 480, None, None)
    assert all(w["meets_latency_goal"] for w in result["windows"])
    assert result["historical_closing_diagnostic"] is (diagnostic == "historical")
    assert result["closing_coordinate_profile"] is (diagnostic == "coordinate")
    assert result["meets_latency_goal"] is (diagnostic == "none")


def test_prefill_attention_labels_changed_work_and_rejects_missing_path(tmp_path, monkeypatch):
    roots = [tmp_path / name / "1-q1150/n128" for name in ("sglang_triton", "sgl_fa3", "flashinfer_fa2")]
    for root in roots:
        root.mkdir(parents=True)
        (root.parents[1] / "exit").write_text("0\n")
    monkeypatch.setattr(scheduler_report, "load_json", lambda p: {
        "prefill_attention": p.parents[3].name, "decoder_attention": "flashinfer_fa2",
        "prefill_width": 32, "prefill_kv_only": True,
    })
    w = dict.fromkeys(("actual_Q", "prefill_Q", "prefill_F", "M2T", "committed", "request_rounds", "completed"), 32)
    w.update(split_prefix_waves=32, ownership_checked_rows=4096, numeric_fallback_rounds=0)
    hashes = dict.fromkeys(("decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256"), "same")
    arms = [dict(decoder_F=64, underfilled=0, fallback_rounds=0, target_Q=1150, first_window=dict(hashes),
                 blocks=[dict(w), dict(w)]) for _ in roots]
    arms[1]["blocks"][1]["actual_Q"] += 1
    arms[1]["first_window"]["sample_steps_sha256"] = "different"
    monkeypatch.setattr(scheduler_report, "read_steady_row_targets",
                        lambda *args, **kwargs: dict(n=128, seed=20261204, sglang=arms))
    result = scheduler_report.read_prefill_attention_windows(roots, None, None)
    assert [a["same_work_vs_triton"] for a in result["sglang"]] == [True, False, True]
    assert [a["same_fingerprints_vs_triton"] for a in result["sglang"]] == [True, False, True]
    arms[2]["blocks"][0]["split_prefix_waves"] = 31
    with pytest.raises(ValueError, match="fast paths"):
        scheduler_report.read_prefill_attention_windows(roots, None, None)


@pytest.fixture
def arm():
    keys = ("actual_Q", "M2T", "committed", "completed", "prefill_Q", "prefill_F", "wall_ms",
            "forward_cuda_ms", "standalone_prefill_wall_ms", "prefill_forward_cuda_ms", "decoder_bind_ms",
            "decoder_layout_ms", "decoder_sample_commit_ms", "decoder_bookkeeping_ms",
            "decoder_ledger_audit_ms", "budget_total_ms")

    def build(target):
        return dict(
            target_Q=target, underfilled=0, fallback_rounds=0,
            first_window=dict.fromkeys(("transition_sha256", "decoder_metadata_sha256", "sample_steps_sha256",
                                        "warmup_sample_steps_sha256"), None),
            blocks=[dict.fromkeys(keys, 32), dict.fromkeys(keys, 64)], decoder_F=64,
            cases_sha256="same", committed_tps=200,
        )
    return build


def test_abba_distinguishes_timing_from_identical_physical_work(arm):
    runs = [arm(target) for target in (8, 16, 16, 8)]
    runs[3]["blocks"][1]["wall_ms"] = 96
    tasks = {1: {"dataset": "mbpp"}}
    a = {1: dict(output_sha256="a", correct=True, timeout=False)}
    b = {1: dict(output_sha256="b", correct=False, timeout=False)}
    result = _summarize_row_target_abba(runs, tasks, [a, b, b, a])
    repeat = result["repeats"][0]
    assert all(repeat["same_steady_block_counts"].values())
    assert not any(repeat["same_first_window_fingerprints"].values())
    assert repeat["timing_ms_per_wave"]["wall_ms"] == [1.5, 2.0]
    assert result["comparisons"][1]["quality"][-1]["losses_b"] == 1


def test_abba_rejects_wrong_order_and_fallback(arm):
    with pytest.raises(ValueError, match="ABBA order"):
        _summarize_row_target_abba([arm(x) for x in (8, 16, 8, 16)], {}, [])
    runs = [arm(x) for x in (8, 16, 16, 8)]
    runs[2]["fallback_rounds"] = 1
    with pytest.raises(ValueError, match="fell back"):
        _summarize_row_target_abba(runs, {}, [])


def test_near_host_keeps_disjoint_wall_and_nested_timers_separate():
    wave = dict(
        round=0, actual_Q=400, completed=10,
        wall_ms=120, prefill_ms=10, iteration_wall_ms=90, forward_cuda_ms=4,
        phase_wall_ms={"model_submit": 10, "sample_and_commit": 80},
        phase_thread_ms={"model_submit": 9, "sample_and_commit": 12},
        thread_wall_components={"wave_thread_ms": 29, "prefill_thread_ms": 5},
        settlement_profile=dict(scores_ms=1, controller_ms=2, ledger_audit_ms=1, bookkeeping_ms=70,
                                reclaim=dict(wall_ms=65, thread_ms=1, calls=10, kv_rows=320,
                                             other_bookkeeping_ms=5)),
        gc_events_ms=[[30, 0, 3]],
    )
    result = _summarize_near_host([wave, dict(wave, round=1)])
    ms = result["ms"]
    assert sum(ms[f"outer_{name}"]["mean"] for name in ("prefill", "decoder", "outside")) == 120
    assert ms["non_thread_sample_and_commit"]["mean"] == 68
    assert ms["inline_gc"]["mean"] == 3
    assert result["longest_bookkeeping"][0]["bookkeeping_ms"] == 70
    assert result["longest_bookkeeping"][0]["reclaim"]["wall_ms"] == 65
    assert ms["reclaim_other_bookkeeping_ms"]["mean"] == 5
    with pytest.raises(ValueError, match="wall ledger"):
        _summarize_near_host([dict(wave, wall_ms=95), wave])


def test_solver_shadow_separates_objective_gap_from_observed_m2t():
    waves = [
        dict(round=i, solver="price", numeric_wave_fallback=False, n_actual=256,
             actual_Q=3000, M2T=110, requests=[{"predicted_m2t": 90}], predicted_iter={"time_ms": 10},
             same_state=dict(row_limit=3072, price_score=9., dp_score=10., greedy_score=9.5,
                             dp_rows=3072, greedy_rows=3050))
        for i in range(32)
    ]
    summary = summarize_solver_shadow(waves)
    assert summary["dp_beats_price"] == 32
    assert summary["gain_gap_pct"]["price"]["p50"] == pytest.approx(10.)
    assert summary["gain_gap_pct"]["greedy"]["p95"] == pytest.approx(5.)
    assert summary["predicted_M2T"] == 2880 and summary["measured_M2T"] == 3520
    waves[0]["same_state"]["greedy_score"] = 10.1
    with pytest.raises(ValueError, match="exceeded exact objective"):
        summarize_solver_shadow(waves)


def test_solver_replay_requires_a_verified_price_transition_and_exact_dp_rows():
    price = dict(actual_Q=3000, M2T=110, committed=90, forward_cuda_ms=4., iteration_wall_ms=8.)
    dp = dict(price, actual_Q=3072, M2T=115)
    audit = dict(executed={"price": price, "dp": dp}, price_verified=True, dp_rows=3072,
                 dp_changed=5, dp_gain=100, dp_time_ms=10., price_score=9.5, dp_score=10.)
    wave = dict(round=1, actual_Q=3000, M2T=110, committed=90, requests=[{"predicted_m2t": 95}],
                predicted_iter={"time_ms": 10.}, same_state=audit)
    result, = summarize_solver_replay([wave], [1])
    assert result["price"]["M2T"] == 110 and result["dp"]["M2T"] == 115
    with pytest.raises(ValueError, match="coverage"):
        summarize_solver_replay([wave], [0, 1])
    dp["actual_Q"] += 1
    with pytest.raises(ValueError, match="physical receipts"):
        summarize_solver_replay([wave], [1])
    dp["actual_Q"] -= 1
    audit["price_verified"] = False
    with pytest.raises(ValueError, match="unverified"):
        summarize_solver_replay([wave], [1])
