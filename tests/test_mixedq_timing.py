import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from bdlm_serving.runtime import mixedq_timing as timing
from tools import mixedq_prompt_trace_report as trace_report
from tools.mixedq_prompt_trace_report import (
    allocator_arm, audit_allocator, audit_fa2_workspace, audit_intergroup_prompt_check,
    audit_joint_prelaunch, audit_prefill_linear, audit_prompt_metadata, audit_prompt_scratch,
    summarize_prompt_readiness,
)


def test_nvtx_scope_marks_only_inside_the_callers_capture(monkeypatch):
    marks = []

    def mark(label):
        marks.append(label)
        return nullcontext()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(nvtx=SimpleNamespace(range=mark))))
    with timing.host_nvtx("before"):
        pass
    with pytest.raises(ValueError), timing.capture_host_nvtx():
        with timing.host_nvtx("forward"):
            raise ValueError("test scope reset")
    with timing.host_nvtx("after"):
        pass
    assert marks == ["mixedq-host|forward"]


def test_decoder_cpu_probe_requires_complete_coverage():
    probe = timing.DecoderCpuProfile()

    def compile_layout(a, *, b):
        return a + b

    def finish(value):
        return value * 2

    assert probe.run("layout", compile_layout, 3, b=4) == 7
    assert probe.run("controller", finish, 7) == 14
    with pytest.raises(RuntimeError, match="missed a layout or controller call"):
        probe.collect(2)
    assert probe.run("controller", finish, 9) == 18
    report = probe.collect(2)
    assert report["layout"]["calls"] == 1
    assert report["controller"]["calls"] == 2
    assert any(row["call"].endswith(":compile_layout") for row in report["layout"]["self"])
    assert any(row["call"].endswith(":finish") and row["calls"] == 2 for row in report["controller"]["self"])


def test_prompt_readiness_observes_without_synchronizing():
    queries = iter((False, True, True))
    records = []
    event = SimpleNamespace(record=lambda: records.append(1), query=lambda: next(queries))
    probe = timing.PromptReadyProbe(event, [0, 1])
    probe.begin(0)
    probe.end()
    probe.begin(1)
    probe.record(23)
    probe.mark("after_prefill")
    probe.mark("after_layout")
    probe.mark("after_prelaunch_checks")
    probe.end()
    assert records == [1]
    assert probe.samples[0] == {"checkpoints": {}}
    assert probe.samples[1]["prompt_q"] == 23
    assert [v["ready"] for v in probe.samples[1]["checkpoints"].values()] == [False, True, True]


def test_prompt_readiness_summary_requires_all_stages():
    order = ("after_prefill", "before_layout", "after_layout", "forward_batch", "bind_host_checks",
             "ownership_operands", "ownership_check_and_sync", "fa2_plan", "validate_batch",
             "after_prelaunch_checks")
    samples = {str(i): dict(prompt_q=20, checkpoints={
        name: dict(ready=j >= 3, ms_since_submit=j) for j, name in enumerate(order)}) for i in range(64)}
    assert summarize_prompt_readiness(samples)[0]["first_ready"] == {"forward_batch": 32}
    del samples["8"]["checkpoints"]["ownership_operands"]
    with pytest.raises(ValueError, match="missing readiness checkpoint"):
        summarize_prompt_readiness(samples)


def test_pinned_decoder_audit_requires_actual_upload_hits(monkeypatch):
    order = ("after_prefill", "before_layout", "after_layout", "forward_batch", "bind_host_checks",
             "ownership_operands", "ownership_check_and_sync", "fa2_plan", "validate_batch",
             "after_prelaunch_checks")
    control = {str(i): dict(prompt_q=20, decoder_pinned_uploads=False, checkpoints={
        name: dict(ready=j >= 3, ms_since_submit=j) for j, name in enumerate(order)}) for i in range(64)}
    candidate = {i: {**sample, "decoder_pinned_uploads": True} for i, sample in control.items()}
    counters = dict(underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0, ownership_compact_waves=32,
                    slot_prefix_waves=32, ownership_checked_rows=64, wall_ms=128, decoder_bind_ms=64,
                    standalone_prefill_wall_ms=32, forward_cuda_ms=32)
    windows = [(i, counters, counters) for i in (0, 32)]
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows", lambda _: ({}, (), windows))
    monkeypatch.setattr(trace_report, "read_json", lambda arm, _: {
        "prompt_ready_probe": {"pinned": candidate, "blocking": control}[arm]})
    result = trace_report.audit_decoder_pinned_upload("pinned", "blocking")
    assert result["windows"][0]["verified_upload_waves"] == 32
    assert result["windows"][1]["candidate"]["stage_ms_p50"]["layout_to_verified"] == 7
    candidate["55"]["decoder_pinned_uploads"] = False
    with pytest.raises(ValueError, match="registered transport"):
        trace_report.audit_decoder_pinned_upload("pinned", "blocking")


def test_bounded_prefix_audit_requires_equal_split_coverage(monkeypatch):
    counts = dict(underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0, ownership_compact_waves=32,
                  slot_prefix_waves=32, split_prefix_waves=32, split_prefix_groups=128, slot_prefix_groups=128,
                  ownership_checked_rows=256, wall_ms=128, compiled_layout_ms=32, decoder_bind_ms=64,
                  standalone_prefill_wall_ms=32, forward_cuda_ms=32)
    control = dict(counts)
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows", lambda _: ({}, (), [(0, counts, control)]))
    assert trace_report.audit_split_read_prefix("bounded", "full", both_split=True)["windows"][0]["checked_rows"] == 256
    control["split_prefix_groups"] -= 1
    with pytest.raises(ValueError, match="ownership coverage"):
        trace_report.audit_split_read_prefix("bounded", "full", both_split=True)


def test_device_prefix_audit_requires_a_saved_upload_on_the_candidate_only(monkeypatch):
    control = dict(underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0, ownership_compact_waves=32,
                   slot_prefix_waves=32, split_prefix_waves=32, split_prefix_groups=128, slot_prefix_groups=128,
                   ownership_checked_rows=256, wall_ms=128, compiled_layout_ms=32, decoder_bind_ms=64,
                   standalone_prefill_wall_ms=32, forward_cuda_ms=32)
    candidate = dict(control, device_prefix_waves=32, device_prefix_saved_rows=224,
                     device_prefix_staged_rows=16, device_prefix_suffix_rows=16)
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows", lambda _: ({}, (), [(0, candidate, control)]))
    row, = trace_report.audit_split_read_prefix("cached", "original", both_split=True, device_cache=True)["windows"]
    assert row["saved_slot_fraction"] == 0.875
    control["device_prefix_waves"] = 32
    with pytest.raises(ValueError, match="upload counters"):
        trace_report.audit_split_read_prefix("cached", "original", both_split=True, device_cache=True)


def test_batched_clear_audit_rejects_incomplete_retirement(monkeypatch):
    control = dict(underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0, ownership_compact_waves=32,
                   ownership_checked_rows=256, wall_ms=128, decoder_sample_commit_ms=64,
                   standalone_prefill_wall_ms=32, forward_cuda_ms=32, completed=10,
                   reclaim_cleared_slots=512, reclaim_clear_launches=10)
    candidate = dict(control, batch_clear_waves=4, reclaim_clear_launches=4)
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows", lambda _: ({}, (), [(0, candidate, control)]))
    row, = trace_report.audit_batched_host_kv_clear("batch", "single")["windows"]
    assert (row["candidate_launches"], row["control_launches"], row["cleared_slots"]) == (4, 10, 512)
    candidate["reclaim_cleared_slots"] -= 1
    with pytest.raises(ValueError, match="lease and ownership"):
        trace_report.audit_batched_host_kv_clear("batch", "single")


def test_native_paid_span_audit_requires_counter_match(monkeypatch):
    control = dict(underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0, native_paid_snapshots=512,
                   native_paid_snapshot_waves=32, wall_ms=128, decoder_sample_commit_ms=64,
                   standalone_prefill_wall_ms=32)
    candidate = dict(control, native_paid_span_snapshots=512)
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows", lambda _: ({}, (), [(32, candidate, control)]))
    row, = trace_report.audit_native_paid_span("span", "strict")["windows"]
    assert row["native_snapshots"] == 512 and row["candidate"]["sample_commit_ms"] == 2.0
    candidate["native_paid_span_snapshots"] -= 1
    with pytest.raises(ValueError, match="both registered factories"):
        trace_report.audit_native_paid_span("span", "strict")


def test_first_window_bind_phases_checks_real_stage_coverage(tmp_path):
    phases = ("forward_batch", "bind_host_checks", "ownership_operands", "ownership_check_and_sync", "fa2_plan")
    rows = [dict(round=i, decoder_bind_split=dict(prompt_pending=i != 0, stages={
        name: dict(wall_ms=i, thread_ms=i/2) for name in phases
    })) for i in range(32)]
    path = tmp_path / "rounds.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    report = trace_report.first_window_bind_phases(tmp_path)
    assert report["prompt_pending"] == 31
    assert report["stages"]["ownership_operands"]["thread_ms"]["median"] == 7.75
    del rows[17]["decoder_bind_split"]["stages"]["fa2_plan"]
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="bind stages"):
        trace_report.first_window_bind_phases(tmp_path)


def test_typed_prefix_audit_requires_cached_rows_without_losing_live_checks(monkeypatch):
    control = dict(typed_prefix_waves=0, typed_prefix_rows=0, ownership_compact_waves=32,
                   slot_prefix_waves=32, split_prefix_waves=32, ownership_checked_rows=256,
                   slot_prefix_groups=64, underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0,
                   wall_ms=128, standalone_prefill_wall_ms=32, decoder_bind_ms=32, compiled_layout_ms=32,
                   forward_cuda_ms=32, M2T=64, committed=64)
    candidate = dict(control, typed_prefix_waves=32, typed_prefix_rows=200)
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows", lambda _: ({}, (), [(0, candidate, control)]))
    monkeypatch.setattr(trace_report, "first_window_bind_phases", lambda _: {})
    row, = trace_report.audit_packed_ownership_upload("typed", "original", typed_prefix=True)["windows"]
    assert row["typed_prefix_rows"] == 200 and row["checked_rows"] == 256
    candidate["typed_prefix_rows"] = 257
    with pytest.raises(ValueError, match="cached row coverage"):
        trace_report.audit_packed_ownership_upload("typed", "original", typed_prefix=True)


def test_layout_phase_audit_needs_both_work_and_clock_coverage(monkeypatch):
    base = dict(request_rounds=8192, compiled_layout_ms=512, split_prefix_waves=32,
                ownership_compact_waves=32)
    candidate = dict(base, layout_phase_waves=32, layout_phase_requests=8192)
    for phase in ("projection", "prefix", "slots_and_aliases", "visibility",
                  "read_groups", "request_output", "final_output"):
        candidate["layout_thread_ns_" + phase] = 32_000_000
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows",
                        lambda _: ({}, ("request_rounds",), [(0, candidate, base)]))
    report = trace_report.audit_layout_phases("profile", "control")
    assert report["diagnostic_only"]
    assert report["windows"][0]["measured_compiler_thread_ms"] == 7
    assert report["windows"][0]["control_layout_wall_ms"] == 16
    candidate["layout_phase_requests"] -= 1
    with pytest.raises(ValueError, match="phase probe"):
        trace_report.audit_layout_phases("profile", "control")

@pytest.mark.parametrize("candidate_delta, control_delta", [
    ({"prefix_alias_index_waves": 31}, {}),
    ({"prefix_alias_reused_slots": 0}, {}),
    ({"ownership_checked_rows": 199}, {}),
    ({}, {"layout_phase_waves": 1}),
])
def test_prefix_alias_index_audit_rejects_incomplete_isolation(
    monkeypatch, candidate_delta, control_delta
):
    base = dict(
        split_prefix_waves=32, ownership_compact_waves=32, split_prefix_groups=96,
        ownership_checked_rows=200, compiled_layout_ms=320, decoder_bind_ms=256,
        standalone_prefill_wall_ms=640, wall_ms=3200,
    )
    control = base.copy()
    candidate = dict(base, prefix_alias_index_waves=32, prefix_alias_reused_slots=100)
    monkeypatch.setattr(trace_report, "_matched_host_kv_windows",
                        lambda _: ({}, (), [(0, candidate, control)]))
    monkeypatch.setattr(trace_report, "first_window_prefill_tail", lambda *args: {})
    assert trace_report.audit_prefix_alias_index("indexed", "control")["windows"][0]["checked_slots"] == 200
    candidate.update(candidate_delta)
    control.update(control_delta)
    with pytest.raises(ValueError, match="prefix alias index"):
        trace_report.audit_prefix_alias_index("indexed", "control")


def test_first_window_prefill_tail_keeps_the_slow_wave_and_matches_prompt_groups(tmp_path):
    candidate, control = tmp_path / "candidate", tmp_path / "control"
    candidate.mkdir()
    control.mkdir()
    ref = [dict(round=i, actual_Q=100, prefill_Q=80, prefill_group_q=[50, 30],
                M2T=10, committed=5, prefill_ms=2., wall_ms=5.) for i in range(32)]
    trial = [dict(w, wall_ms=4.) for w in ref]
    trial[1].update(prefill_ms=202., wall_ms=204.)

    def write(directory, waves):
        (directory / "rounds.jsonl").write_text("".join(json.dumps(w) + "\n" for w in waves))

    write(control, ref)
    write(candidate, trial)
    result = trace_report.first_window_prefill_tail(candidate, control, 264., 64.)
    assert result["total_prefill_delta_ms"] == 200.
    assert result["median_paired_wall_delta_ms"] == -1.
    assert result["max_abs_prefill_delta_wave"]["wave"] == 1
    with pytest.raises(ValueError, match="prefill ledger"):
        trace_report.first_window_prefill_tail(candidate, control, 64., 64.)
    trial[1]["prefill_group_q"] = [40, 40]
    write(candidate, trial)
    with pytest.raises(ValueError, match="identical per-wave work"):
        trace_report.first_window_prefill_tail(candidate, control, 264., 64.)


@pytest.mark.parametrize("mode", ["True", "False"])
def test_allocator_ab_uses_same_timedb_without_weakening_other_fields(mode):
    reference = {"allocator": "expandable_segments:True", "model": "llada21"}
    expected = {**reference, "allocator": f"expandable_segments:{mode}"}
    if mode == "True":
        assert timing.check_allocator_timedb(reference, expected) is None
    else:
        with pytest.raises(ValueError, match="mismatched"):
            timing.check_allocator_timedb(reference, expected)
    assert timing.check_allocator_timedb(reference, expected, diagnostic=True) == {
        "diagnostic_only": True, "runtime": expected["allocator"], "calibrated": reference["allocator"]
    }
    with pytest.raises(ValueError, match="mismatched"):
        timing.check_allocator_timedb(reference, {**expected, "model": "gemma"}, diagnostic=True)
    with pytest.raises(ValueError, match="explicit True/False"):
        timing.check_allocator_timedb(reference, {**expected, "allocator": None}, diagnostic=True)
    assert reference == {"allocator": "expandable_segments:True", "model": "llada21"}


@pytest.mark.parametrize("prime_mib", (2, 4, 32))
@pytest.mark.parametrize("change", ("none", "missing_allocation", "changed_geometry", "control_allocated", "wrong_mib"))
def test_small_pool_prime_audit_requires_observed_allocation_and_registered_prompt(monkeypatch, prime_mib, change):
    page = 1 << 20
    groups = [dict(q=q, model_allocator_delta={"num_device_alloc": 0},
                   phases={"model_submit": {"wall_ms": 2., "thread_ms": 1.}}, model_stream_ms=3.)
              for q in (4834, 169)]
    wave = dict(wave=1, prefill_q=[4834, 169], prefill_ms=5., groups=groups)
    zero = dict(mib=0, setup_ms=0., transient_active_bytes=0, reserved_small_bytes_before=2*page,
                reserved_small_bytes_after=2*page, device_allocs=0)
    filled = dict(zero, mib=prime_mib, setup_ms=2.5, transient_active_bytes=prime_mib*page,
                  reserved_small_bytes_after=(2+prime_mib)*page, device_allocs=prime_mib//2)
    cand = dict(prompt_small_pool_prime=filled, prompt_trace=[None, wave],
                steady_windows=[{"wall_ms": 11.}, {"wall_ms": 13.}])
    ref = dict(cand, prompt_small_pool_prime=zero)
    if change == "missing_allocation":
        filled["transient_active_bytes"] = 0
    elif change == "changed_geometry":
        wave["prefill_q"] = [5003]
    elif change == "control_allocated":
        zero["device_allocs"] = 1
    elif change == "wrong_mib":
        filled["mib"] = 0
    monkeypatch.setattr(trace_report, "_paired_allocations",
                        lambda _: (({}, {}), (cand, ref), {"matched_quality_receipts": 90}))
    monkeypatch.setattr(trace_report, "allocator_arm", lambda _: [])
    if change == "none":
        result = trace_report.audit_small_pool_prime(None, None, prime_mib=prime_mib)
        assert result["diagnostic_only"]
        assert result["candidate"]["wave_one_groups"][1]["q"] == 169
        assert result["candidate"]["setup"]["mib"] == prime_mib
        assert result["candidate"]["setup_and_measured_windows_ms"] == 26.5
    else:
        with pytest.raises(ValueError, match="small-pool prime"):
            trace_report.audit_small_pool_prime(None, None, prime_mib=prime_mib)


def test_allocator_ab_report_requires_matched_receipts_and_complete_counters(tmp_path):
    deltas = dict.fromkeys(timing.PromptTrace.allocator_counters, 0)
    windows = [
        dict(first_round=start, wall_ms=3200, decoder_F=32, actual_Q=256, M2T=64, committed=32,
             prefill_Q=64, prefill_F=32, request_rounds=32, underfilled=0, fallback_rounds=0,
             numeric_fallback_rounds=0, standalone_prefill_wall_ms=256, decoder_bind_ms=192)
        for start in (0, 32)
    ]
    rows = [
        dict(wave=i, decoder_q=8, prefill_q=[2], prefill_ms=8, wall_ms=100, checks=[],
             groups=[dict(q=2, model_stream_ms=7,
                          phases={"model_submit": {"wall_ms": 5, "thread_ms": 4}},
                          model_allocator_delta={**deltas, "num_device_alloc": int(i == 1)})])
        for i in range(64)
    ]
    summary = dict(prompt_trace=rows, steady_windows=windows,
                   decoder_metadata_sha256="decoder", sample_steps_sha256="samples",
                   warmup_sample_steps_sha256="warmup", window_peak_allocated_bytes=128)
    env = dict(gpu_uuid="h800", seed=1, cohort="extension90", queue_sha256="queue", timedb_sha256="table",
               closing_timedb_sha256="closing", checkpoint_config_sha256="checkpoint",
               decoder_moe_table_sha256="moe", host_kv_leases=True)
    paths = [tmp_path / mode / "1-q" / "n256" / "arm" for mode in ("True", "False")]
    for mode, path in zip(("True", "False"), paths, strict=True):
        path.mkdir(parents=True)
        (path.parents[2] / "exit").write_text("0\n")
        (path / "summary.json").write_text(json.dumps(summary))
        (path / "quality.json").write_text(json.dumps(dict(requests=list(range(90)))))
        receipt = dict(diagnostic_only=True, runtime=f"expandable_segments:{mode}",
                       calibrated="expandable_segments:True")
        (path / "environment.json").write_text(json.dumps(dict(env, allocator_timedb_diagnostic=receipt)))
    report = audit_allocator(*paths)
    assert report["matched_quality_receipts"] == 90
    assert report["disabled"]["windows"][0]["counter_deltas"]["num_device_alloc"] == 1
    assert report["enabled"]["windows"][1]["p95_wave_ms"] == 100
    for path in paths:
        (path / "environment.json").write_text(json.dumps(env))
    with pytest.raises(ValueError, match="exactly one observed scratch arm"):
        audit_prompt_scratch(*paths)
    receipt = dict(bytes=128, eligible_groups=1, norm_calls=40)
    (paths[0] / "summary.json").write_text(json.dumps(dict(summary, prompt_qk_scratch=receipt)))
    assert audit_prompt_scratch(*paths)["scratch_setup"] == receipt
    with pytest.raises(ValueError, match="both windows"):
        audit_fa2_workspace(*paths)
    (paths[0] / "summary.json").write_text(json.dumps(dict(
        summary, fa2_workspace_reuse=dict(waves=72, setup_ms=1))))
    assert audit_fa2_workspace(*paths)["reuse"]["windows"][0]["decoder_bind_ms_per_wave"] == 6
    with pytest.raises(ValueError, match="matching exposure"):
        audit_joint_prelaunch(*paths)
    for row in rows:
        row["checks"] = [dict(deferred=True, wall_ms=1, thread_ms=1)]
    control = dict(summary, joint_prelaunch_ab=True)
    (paths[1] / "summary.json").write_text(json.dumps(control))
    (paths[0] / "summary.json").write_text(json.dumps(dict(control, joint_prelaunch_checks=64)))
    assert audit_joint_prelaunch(*paths)["joint"]["windows"][0]["deferred_check_ms_per_wave"] == 1
    control["joint_prelaunch_checks"] = 64
    (paths[1] / "summary.json").write_text(json.dumps(control))
    with pytest.raises(ValueError, match="certified async path"):
        trace_report.audit_async_joint_prelaunch(*paths)
    (paths[0] / "summary.json").write_text(json.dumps(dict(control, async_joint_prelaunch_checks=64)))
    assert trace_report.audit_async_joint_prelaunch(*paths)["async_checks_all_waves"] == 64
    with pytest.raises(ValueError, match="measured packed-prompt"):
        audit_prompt_metadata(*paths)
    (paths[0] / "summary.json").write_text(json.dumps(dict(summary, packed_prompt_groups=63)))
    with pytest.raises(ValueError, match="measured packed-prompt"):
        audit_prompt_metadata(*paths)
    (paths[0] / "summary.json").write_text(json.dumps(dict(summary, packed_prompt_groups=64)))
    assert audit_prompt_metadata(*paths)["packed"]["windows"][0]["actual_decoder_q"] == 256
    del rows[0]["groups"][0]["model_allocator_delta"]["num_ooms"]
    with pytest.raises(ValueError, match="counter was not captured"):
        allocator_arm(summary)
    (paths[1] / "environment.json").write_text(json.dumps(dict(env, timedb_sha256="new")))
    with pytest.raises(ValueError, match="same GPU, workload and TimeDB"):
        audit_allocator(*paths)


def test_intergroup_report_disallows_missing_hits_and_mismatched_trajectory(tmp_path):
    paths = [tmp_path / name / "1-q" / "n256" / "arm" for name in ("candidate", "control")]
    env = dict(gpu_uuid="h800", use_private_layout=True, reuse_read_ownership=True, host_kv_leases=True)
    windows = [
        dict(first_round=i, wall_ms=3200, decoder_F=32, actual_Q=256, M2T=64, committed=32,
             prefill_Q=128, prefill_F=32 + (3 if i == 0 else 0), request_rounds=32, completed=5,
             underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0, standalone_prefill_wall_ms=256,
             forward_cuda_ms=640, ownership_compact_waves=32, slot_prefix_waves=32, prefix_groups=32,
             ownership_checked_rows=256)
        for i in (0, 32)
    ]
    summary = dict(steady_windows=windows, decoder_metadata_sha256="decoder",
                   sample_steps_sha256="samples", warmup_sample_steps_sha256="warmup")
    for path in paths:
        path.mkdir(parents=True)
        (path.parents[2] / "exit").write_text("0\n")
        (path / "quality.json").write_text(json.dumps(dict(requests=list(range(90)))))
        (path / "environment.json").write_text(json.dumps(env))
        (path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="exactly one"):
        audit_intergroup_prompt_check(*paths)
    candidate = dict(summary, defer_all_prompt_checks=True,
                     steady_windows=[dict(w, intergroup_checks_deferred=0) for w in windows])
    (paths[0] / "summary.json").write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="did not hit a multi-group wave"):
        audit_intergroup_prompt_check(*paths)
    candidate["steady_windows"][0]["intergroup_checks_deferred"] = 3
    (paths[0] / "summary.json").write_text(json.dumps(candidate))
    windows_report = audit_intergroup_prompt_check(*paths)["windows"]
    assert [row["intergroup_checks_deferred"] for row in windows_report] == [3, 0]
    candidate["sample_steps_sha256"] = "changed"
    (paths[0] / "summary.json").write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="changed the frozen trajectory"):
        audit_intergroup_prompt_check(*paths)


def test_linear_prewarm_requires_matching_input_and_exposure(tmp_path):
    env = dict(gpu_uuid="h800", use_private_layout=True, reuse_read_ownership=True, host_kv_leases=True)
    windows = [
        dict(first_round=i, wall_ms=3200, decoder_F=32, actual_Q=256, M2T=64, committed=32,
             prefill_Q=1089 + 31 * 4 if i == 32 else 128, prefill_F=32, request_rounds=32,
             completed=5, underfilled=0, fallback_rounds=0, numeric_fallback_rounds=0,
             standalone_prefill_wall_ms=256, ownership_compact_waves=32, slot_prefix_waves=32)
        for i in (0, 32)
    ]
    rows = [dict(wave=i, decoder_q=8, prefill_q=[1089 if i == 37 else 4], prefill_ms=8,
                 wall_ms=100, checks=[], groups=[dict(model_stream_ms=6, model_allocator_delta={},
                     phases={"model_submit": {"wall_ms": 5, "thread_ms": 4}})]) for i in range(64)]
    obs = dict(shape=[1089, 2048], stride=[2048, 1], alignment=0, dtype="torch.bfloat16",
               contiguous=True)
    arms = []
    for mode, calls in (("warm", 20), ("control", 0)):
        path = tmp_path / mode / "1-q" / "n128" / "arm"
        path.mkdir(parents=True)
        (path.parents[2] / "exit").write_text("0\n")
        (path / "quality.json").write_text(json.dumps(dict(requests=list(range(90)))))
        (path / "environment.json").write_text(json.dumps(env))
        summary = dict(steady_windows=windows, decoder_metadata_sha256="decoder",
                       sample_steps_sha256="samples", warmup_sample_steps_sha256="warmup",
                       prompt_trace=rows, prefill_linear_probe=dict(
                           mode=mode, calls=calls, initial_inputs=[], measured_input=obs, synthetic_input=obs))
        (path / "summary.json").write_text(json.dumps(summary))
        arms.append(path)
    result = audit_prefill_linear(*arms)
    assert result["warm"]["wave37"]["model"]["wall_ms"] == 5
    summary["prefill_linear_probe"]["calls"] = 1
    (arms[1] / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="invalid projection exercise"):
        audit_prefill_linear(*arms)


@pytest.fixture
def fake_cuda(monkeypatch):
    state = SimpleNamespace(milliseconds=0, syncs=0, allocations=0)

    def synchronize():
        state.syncs += 1

    stream = SimpleNamespace(synchronize=synchronize)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            state.allocations += 1

        def record(self, on_stream):
            assert on_stream is stream
            self.at = state.milliseconds

        def elapsed_time(self, end):
            return end.at - self.at

    torch = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda _: stream, Event=Event))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: state.milliseconds * 1_000_000)
    return state


def test_detail_aggregates_intervals_with_one_wait_and_reuses_events(fake_cuda):
    wave = timing.WaveTiming("cuda", detail=True)

    def forward(count):
        assert timing.detailed_forward() is wave
        for _ in range(count):
            with wave.device_interval("kv_write"):
                fake_cuda.milliseconds += 2
        fake_cuda.milliseconds += 1

    for idx, count in enumerate((2, 1), 2):
        wave.begin()
        wave.call(forward, count)
        assert timing.detailed_forward() is None
        result = wave.finish()
        assert result["phase_device_ms"] == {"kv_write": 2 * count}
        assert result["phase_device_calls"] == {"kv_write": count}
        assert result["forward_cuda_ms"] == 2 * count + 1
        assert fake_cuda.syncs == idx
        assert fake_cuda.allocations == 6


def test_coarse_and_failure_clear_detail_scope(fake_cuda):
    def forward():
        assert timing.detailed_forward() is None
        fake_cuda.milliseconds += 1

    coarse = timing.WaveTiming("cuda")
    coarse.begin()
    coarse.call(forward)
    assert "phase_device_ms" not in coarse.finish()
    assert fake_cuda.allocations == 2

    detail = timing.WaveTiming("cuda", detail=True)
    detail.begin()

    def fail():
        with detail.device_interval("kv_write"):
            raise ValueError("test failure")

    with pytest.raises(ValueError, match="test failure"):
        detail.call(fail)
    assert timing.detailed_forward() is None


def test_bind_clock_records_host_intervals_without_extra_device_wait(fake_cuda, monkeypatch):
    wall = iter((0, 1_000_000, 6_000_000))
    thread = iter((0, 1_000_000, 2_000_000))
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: next(wall))
    monkeypatch.setattr(timing.time, "thread_time_ns", lambda: next(thread))
    clock = timing.DecoderBindClock(prompt_pending=True)
    clock.mark("forward_batch")
    clock.mark("ownership_readback")
    assert clock.data == {"prompt_pending": True, "stages": {
        "forward_batch": {"wall_ms": 1, "thread_ms": 1},
        "ownership_readback": {"wall_ms": 5, "thread_ms": 1},
    }}
    assert fake_cuda.syncs == fake_cuda.allocations == 0


def test_detail_flag_enables_wave_timing_without_coarse_flag(fake_cuda, monkeypatch):
    monkeypatch.delenv("BDLM_MIXEDQ_PROFILE", raising=False)
    monkeypatch.setenv("BDLM_MIXEDQ_PROFILE_DETAIL", "1")
    assert timing.WaveTiming.from_environment("receipt.jsonl", "cuda").detail


def test_prompt_trace_reads_events_without_adding_a_sync(fake_cuda, monkeypatch):
    schedstat = iter([(1_000_000, 4_000_000, 20), (3_000_000, 9_000_000, 22)])
    monkeypatch.setattr(timing, "_linux_thread_schedstat", lambda: next(schedstat))
    monkeypatch.setattr(timing, "_linux_schedstats_enabled", lambda: False)
    trace = timing.PromptTrace("cuda", schedstat=True)
    trace.begin_wave(0)
    trace.begin_group([(None, (0, 1), 2, 0)])
    fake_cuda.milliseconds += 2
    trace.mark("reserve_slots")

    def forward(_):
        fake_cuda.milliseconds += 7
        return "same output"

    assert trace.call(forward, None) == "same output"
    trace.mark("model_submit")
    trace.end_group()
    assert trace.record_check(SimpleNamespace(item=lambda: True))
    trace.end_wave(prefill_ms=10, wall_ms=20, prefill_q=[2], decoder_q=8)
    row, = trace.collect(1)
    assert fake_cuda.syncs == 0
    assert row["groups"][0]["model_stream_ms"] == 7
    assert row["groups"][0]["model_schedstat"] == dict(runtime_ms=2, runnable_wait_ms=5, slices=2,
                                                       kernel_enabled=False)
    assert row["groups"][0]["phases"]["reserve_slots"]["wall_ms"] == 2
    assert row["checks"][0]["deferred"]


def test_prompt_call_profile_is_scoped_to_requested_wave(fake_cuda):
    trace = timing.PromptTrace("cuda", profile_waves=(1,))
    for wave in range(2):
        trace.begin_wave(wave)
        trace.begin_group([(None, (0,), 1, 0)])
        assert trace.call(abs, -4) == 4
        trace.mark("model_submit")
        trace.end_group()
        trace.end_wave(prefill_ms=1, wall_ms=2, prefill_q=[1], decoder_q=4)
    before, selected = trace.collect(2)
    assert "model_calls" not in before["groups"][0]
    assert any("abs" in row["call"] for row in selected["groups"][0]["model_calls"]["self"])
    assert fake_cuda.syncs == 0


def test_prompt_allocator_probe_records_counter_deltas(fake_cuda, monkeypatch):
    reads = iter([{"num_device_alloc": 5, "num_ooms": 0}, {"num_device_alloc": 7, "num_ooms": 0}])
    monkeypatch.setattr(sys.modules["torch"].cuda, "memory_stats", lambda device: next(reads), raising=False)
    trace = timing.PromptTrace("cuda", memory_stats=True)
    trace.begin_wave(0)
    trace.begin_group([(None, (0,), 1, 0)])
    assert trace.call(abs, -4) == 4
    trace.mark("model_submit")
    trace.end_group()
    trace.end_wave(prefill_ms=1, wall_ms=2, prefill_q=[1], decoder_q=4)
    row, = trace.collect(1)
    assert row["groups"][0]["model_allocator_delta"] == {"num_device_alloc": 2, "num_ooms": 0}
    assert fake_cuda.syncs == 0


def test_prompt_allocator_history_captures_only_target_and_writes_after_window(fake_cuda, tmp_path, monkeypatch):
    calls = []
    snapshot = {"device_traces": [[{"action": "segment_map", "size": 2097152}]], "segments": []}
    memory = SimpleNamespace(
        _record_memory_history=lambda **kwargs: calls.append(("history", kwargs)),
        _snapshot=lambda device: (calls.append(("snapshot", device)), snapshot)[1],
    )
    monkeypatch.setattr(sys.modules["torch"].cuda, "memory", memory, raising=False)
    path = tmp_path / "allocator.json"
    history = timing.PromptAllocatorHistory("cuda", 1, 2, path)
    trace = timing.PromptTrace("cuda", allocator_history=history)
    for wave, groups in enumerate([(2,), (3, 2), (1,)]):
        trace.begin_wave(wave)
        for q in groups:
            trace.begin_group([(None, tuple(range(q)), q, 0)])
            assert trace.call(abs, -4) == 4
            trace.end_group()
        trace.end_wave(prefill_ms=1, wall_ms=2, prefill_q=list(groups), decoder_q=4)
    assert not path.exists()
    assert [entry[0] for entry in calls] == ["history", "snapshot", "history"]
    assert calls[0][1]["clear_history"] is True
    assert calls[-1][1]["enabled"] is None
    rows = trace.collect(3)
    receipt = rows[1]["groups"][1]["model_allocator_history"]
    assert receipt["segment_events"] == [{"action": "segment_map", "size": 2097152}]
    assert json.loads(path.read_text()) == {"receipt": receipt, "snapshot": snapshot}
    assert fake_cuda.syncs == 0


def test_prompt_allocator_history_stops_when_forward_raises(fake_cuda, tmp_path, monkeypatch):
    modes = []
    memory = SimpleNamespace(_record_memory_history=lambda **kw: modes.append(kw["enabled"]))
    monkeypatch.setattr(sys.modules["torch"].cuda, "memory", memory, raising=False)
    history = timing.PromptAllocatorHistory("cuda", 1, 2, tmp_path / "allocator.json")

    def fail(_):
        raise ValueError("forward failed")

    with pytest.raises(ValueError, match="forward failed"):
        history.call(fail, None, 1, 2)
    assert modes == ["all", None]
