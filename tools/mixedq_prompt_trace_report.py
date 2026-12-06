"""Compare a passive prompt trace with its uninstrumented FIFO run."""
import argparse
from collections import defaultdict
from functools import partial
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean, median

def read_json(directory, name):
    return json.loads((directory / name).read_bytes())


def summarize(rows, windows, reference):
    if len(windows) != 2 or len(reference) != 2 or [w["wave"] for w in rows] != list(range(64)):
        raise ValueError("expected two uninterrupted 32-wave windows")
    counts = ("decoder_F", "actual_Q", "M2T", "committed", "prefill_Q", "prefill_F",
              "request_rounds", "underfilled", "fallback_rounds", "numeric_fallback_rounds")
    result = []
    for start, window, control in zip((0, 32), windows, reference, strict=True):
        samples = rows[start:start+32]
        if (window["first_round"] != start or control["first_round"] != start
                or any(window[k] != control[k] for k in counts)
                or sum(w["decoder_q"] for w in samples) != window["actual_Q"]
                or sum(sum(w["prefill_q"]) for w in samples) != window["prefill_Q"]
                or sum(len(w["groups"]) for w in samples) != window["prefill_F"]
                or not isclose(sum(w["prefill_ms"] for w in samples),
                               window["standalone_prefill_wall_ms"], abs_tol=0.01)):
            raise ValueError("trace, measured ledger and control do not agree")
        parts, waves, kernel_modes = defaultdict(float), [], set()
        for wave in samples:
            phases = defaultdict(float)
            for group in wave["groups"]:
                for name, timing in group["phases"].items():
                    for clock in ("wall_ms", "thread_ms"):
                        phases[f"{name}_{clock}"] += timing[clock]
                phases["model_stream_ms"] += group["model_stream_ms"]
                if "model_schedstat" in group:
                    stat = group["model_schedstat"]
                    kernel_modes.add(stat.get("kernel_enabled"))
                    for key in ("runtime_ms", "runnable_wait_ms", "slices"):
                        phases[f"model_schedstat_{key}"] += stat[key]
                    phases["model_schedstat_groups"] += 1
            for check in wave["checks"]:
                bucket = "deferred_readback" if check["deferred"] else "inline_readback"
                for clock in ("wall_ms", "thread_ms"):
                    phases[f"{bucket}_{clock}"] += check[clock]
            phases["fill_outside_groups_wall_ms"] = wave["prefill_ms"] - sum(
                t["wall_ms"] for g in wave["groups"] for t in g["phases"].values())
            for key, value in phases.items():
                parts[key] += value
            waves.append(dict(wave=wave["wave"], prompt_q=sum(wave["prefill_q"]),
                              wall_ms=wave["wall_ms"], prefill_ms=wave["prefill_ms"], **phases))
        result.append(dict(
            first_wave=start, traced_wall_per_wave_ms=window["wall_ms"]/32,
            control_wall_per_wave_ms=control["wall_ms"]/32,
            mean_phase_ms={k: v/32 for k, v in parts.items()},
            schedstats_kernel_enabled=next(iter(kernel_modes)) if len(kernel_modes) == 1 else None,
            slow_prefill=sorted(waves, key=lambda w: w["prefill_ms"], reverse=True)[:3],
            slow_waves=sorted(waves, key=lambda w: w["wall_ms"], reverse=True)[:3]))
    return result


def audit(trace, control):
    for arm in (trace, control):
        if (arm.parents[2] / "exit").read_text().strip() != "0":
            raise ValueError("run or holder restoration did not finish")
    a, b = (read_json(p, "summary.json") for p in (trace, control))
    qa, qb = (read_json(p, "quality.json")["requests"] for p in (trace, control))
    if (len(qa) != 90 or qa != qb or any(a[k] is None or a[k] != b[k] for k in
            ("decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256"))):
        raise ValueError("passive trace changed the frozen trajectory")
    return summarize(a["prompt_trace"], a["steady_windows"], b["steady_windows"])


def allocator_arm(summary):
    from bdlm_serving.runtime.mixedq_timing import PromptTrace

    rows = summary["prompt_trace"]
    windows = summary["steady_windows"]
    summarize(rows, windows, windows)
    result = []
    fields = set(PromptTrace.allocator_counters)
    for start, window in zip((0, 32), windows, strict=True):
        samples = rows[start:start+32]
        groups = []
        for wave in samples:
            for idx, group in enumerate(wave["groups"]):
                delta = group.get("model_allocator_delta", {})
                if fields - delta.keys():
                    raise ValueError("allocator counter was not captured")
                model = group["phases"]["model_submit"]
                groups.append(dict(wave=wave["wave"], group=idx, q=group["q"], delta=delta,
                                   model_wall_ms=model["wall_ms"], model_thread_ms=model["thread_ms"],
                                   model_stream_ms=group["model_stream_ms"]))
        wall = sorted(w["wall_ms"] for w in samples)
        allocated = "reserved_bytes.all.current"
        result.append(dict(
            first_wave=start, actual_decoder_q=window["actual_Q"], actual_prompt_q=window["prefill_Q"],
            m2t=window["M2T"], committed=window["committed"],
            wall_per_wave_ms=window["wall_ms"]/32, median_wave_ms=median(wall),
            p95_wave_ms=wall[ceil(.95*len(wall))-1], max_wave_ms=max(wall),
            prefill_per_wave_ms=window["standalone_prefill_wall_ms"]/32,
            groups_with_counter_change={k: sum(g["delta"][k] != 0 for g in groups) for k in sorted(fields)},
            counter_deltas={k: sum(g["delta"][k] for g in groups) for k in sorted(fields - {allocated})},
            maximum_group_reserved_increase_bytes=max((g["delta"][allocated] for g in groups), default=None),
            slow_model_groups=sorted(groups, key=lambda g: g["model_wall_ms"], reverse=True)[:3],
        ))
    return result


def _paired_allocations(paths):
    for arm in paths:
        if (arm.parents[2] / "exit").read_text().strip() != "0":
            raise ValueError("run or holder restoration did not finish")
    env = [read_json(p, "environment.json") for p in paths]
    keys = ("gpu_uuid", "seed", "cohort", "queue_sha256", "timedb_sha256",
            "closing_timedb_sha256", "checkpoint_config_sha256", "decoder_moe_table_sha256")
    if any(env[0].get(k) is None or env[0][k] != env[1].get(k) for k in keys):
        raise ValueError("allocator A/B must have the same GPU, workload and TimeDB")
    if not all(e.get("host_kv_leases") for e in env):
        raise ValueError("allocator measurements require Host KV")
    a, b = [read_json(p, "summary.json") for p in paths]
    qa, qb = [read_json(p, "quality.json")["requests"] for p in paths]
    if (len(qa) != 90 or qa != qb or any(a[k] is None or a[k] != b[k] for k in
            ("decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256"))):
        raise ValueError("allocator diagnostic changed the frozen trajectory")
    for left, right in ((a, b), (b, a)):
        summarize(left["prompt_trace"], left["steady_windows"], right["steady_windows"])
    geometry = lambda s: [(r["decoder_q"], r["prefill_q"]) for r in s["prompt_trace"]]
    if geometry(a) != geometry(b):
        raise ValueError("allocator diagnostic changed per-wave Q geometry")
    return env, (a, b), dict(gpu_uuid=env[0]["gpu_uuid"], matched_quality_receipts=len(qa),
                             timedb_sha256=env[0]["timedb_sha256"])


def audit_allocator(enabled, disabled):
    env, (a, b), provenance = _paired_allocations((enabled, disabled))
    for receipt, mode in zip(env, ("True", "False"), strict=True):
        if receipt.get("allocator_timedb_diagnostic") != dict(
                diagnostic_only=True, calibrated="expandable_segments:True",
                runtime=f"expandable_segments:{mode}"):
            raise ValueError("allocator diagnostic receipt does not match its arm")
    return dict(**provenance,
                enabled=dict(window_peak_allocated_bytes=a["window_peak_allocated_bytes"], windows=allocator_arm(a)),
                disabled=dict(window_peak_allocated_bytes=b["window_peak_allocated_bytes"], windows=allocator_arm(b)))


def audit_small_pool_prime(candidate, control, *, prime_mib=32):
    from bdlm_serving.runtime.mixedq_timing import PROMPT_SMALL_POOL_PRIME_MIBS

    if prime_mib not in PROMPT_SMALL_POOL_PRIME_MIBS or not prime_mib:
        raise ValueError("expected a nonzero small-pool diagnostic size")
    env, summaries, provenance = _paired_allocations((candidate, control))
    arms = {}
    for name, mib, e, summary in zip(("candidate", "control"), (prime_mib, 0), env, summaries, strict=True):
        receipt = summary.get("prompt_small_pool_prime", {})
        if (e.get("allocator_timedb_diagnostic") is not None or receipt.get("mib") != mib
                or not isfinite(receipt.get("setup_ms", -1)) or receipt.get("setup_ms", -1) < 0
                or receipt.get("transient_active_bytes", -1) < mib * (1 << 20)
                or not 0 <= receipt.get("reserved_small_bytes_before", -1) <=
                   receipt.get("reserved_small_bytes_after", -1)
                or receipt.get("device_allocs", -1) < 0
                or (not mib and (receipt["device_allocs"] or receipt["transient_active_bytes"]
                                 or receipt["reserved_small_bytes_before"] != receipt["reserved_small_bytes_after"]))):
            raise ValueError("small-pool prime receipt does not match the diagnostic arm")
        windows = allocator_arm(summary)
        wave = summary["prompt_trace"][1]
        if wave["wave"] != 1 or wave["prefill_q"] != [4834, 169]:
            raise ValueError("small-pool prime comparison requires the registered two-group prompt wave")
        arms[name] = dict(
            setup=receipt,
            windows=windows,
            setup_and_measured_windows_ms=receipt["setup_ms"] + sum(w["wall_ms"] for w in summary["steady_windows"]),
            wave_one_prefill_ms=wave["prefill_ms"],
            wave_one_groups=[dict(q=g["q"], delta=g["model_allocator_delta"],
                                  model_submit=g["phases"]["model_submit"],
                                  model_stream_ms=g["model_stream_ms"]) for g in wave["groups"]],
        )
    return dict(**provenance, diagnostic_only=True, **arms)


def audit_prompt_scratch(scratch, control):
    env, (a, b), provenance = _paired_allocations((scratch, control))
    info = a.get("prompt_qk_scratch", {})
    if (not info.get("norm_calls") or not info.get("eligible_groups") or not info.get("bytes")
            or b.get("prompt_qk_scratch") is not None
            or any(e.get("allocator_timedb_diagnostic") is not None for e in env)):
        raise ValueError("scratch comparison needs exactly one observed scratch arm and normal calibration")
    return dict(**provenance, scratch_setup=info,
                scratch=dict(window_peak_allocated_bytes=a["window_peak_allocated_bytes"], windows=allocator_arm(a)),
                control=dict(window_peak_allocated_bytes=b["window_peak_allocated_bytes"], windows=allocator_arm(b)))


def _binding_arm(s):
    rows = s["prompt_trace"]
    windows = []
    for start, window in zip((0, 32), s["steady_windows"], strict=True):
        samples = rows[start:start+32]
        wall = sorted(r["wall_ms"] for r in samples)
        checks = [c["wall_ms"] for r in samples for c in r["checks"] if c["deferred"]]
        windows.append(dict(wall_per_wave_ms=window["wall_ms"]/32,
                            p95_wave_ms=wall[ceil(.95*len(wall))-1],
                            actual_decoder_q=window["actual_Q"], m2t=window["M2T"],
                            delivered_per_s=window["committed"]/(window["wall_ms"]/1000),
                            decoder_bind_ms_per_wave=window["decoder_bind_ms"]/32,
                            prefill_ms_per_wave=window["standalone_prefill_wall_ms"]/32,
                            deferred_checks=len(checks), deferred_check_ms_per_wave=sum(checks)/32))
    return dict(windows=windows, window_peak_allocated_bytes=s["window_peak_allocated_bytes"])


def audit_fa2_workspace(reuse, control):
    _, (a, b), provenance = _paired_allocations((reuse, control))
    setup = a.get("fa2_workspace_reuse", {})
    if setup.get("waves", 0) < 72 or b.get("fa2_workspace_reuse") is not None:
        raise ValueError("expected the persistent FA2 workspace to run both windows")
    return dict(**provenance, setup=setup, reuse=_binding_arm(a), control=_binding_arm(b))


def audit_joint_prelaunch(joint, control):
    _, (a, b), provenance = _paired_allocations((joint, control))
    arm, reference = _binding_arm(a), _binding_arm(b)
    count = a.get("joint_prelaunch_checks", 0)
    observed = [w["deferred_checks"] for w in arm["windows"]]
    if (not all(s.get("joint_prelaunch_ab") is True for s in (a, b))
            or min(observed) < 1 or count < sum(observed) or b.get("joint_prelaunch_checks") is not None
            or observed != [w["deferred_checks"] for w in reference["windows"]]):
        raise ValueError("expected matching exposure and certified joint checks")
    return dict(**provenance, joint_checks_all_waves=count, joint=arm, control=reference)


def audit_async_joint_prelaunch(candidate, control):
    env, (a, b), provenance = _paired_allocations((candidate, control))
    arm, ref = _binding_arm(a), _binding_arm(b)
    exposure = [w["deferred_checks"] for w in arm["windows"]]
    hits = a.get("async_joint_prelaunch_checks", 0)
    if (env[0] != env[1] or not all(s.get("joint_prelaunch_ab") is True for s in (a, b))
            or min(exposure) < 1 or exposure != [w["deferred_checks"] for w in ref["windows"]]
            or not sum(exposure) <= hits == a.get("joint_prelaunch_checks") == b.get("joint_prelaunch_checks")
            or "async_joint_prelaunch_checks" in b):
        raise ValueError("async joint prelaunch A/B lacks identical coverage or the certified async path")
    return dict(**provenance, async_checks_all_waves=hits, candidate=arm, control=ref)


def audit_prompt_metadata(packed, control):
    _, (a, b), provenance = _paired_allocations((packed, control))
    count = a.get("packed_prompt_groups", 0)
    measured = sum(w["prefill_F"] for w in a["steady_windows"])
    if not 0 < measured <= count or "packed_prompt_groups" in b:
        raise ValueError("expected a measured packed-prompt candidate and an unpacked control")
    return dict(**provenance, packed_groups_all_waves=count,
                packed=_binding_arm(a), control=_binding_arm(b),
                stages=summarize(a["prompt_trace"], a["steady_windows"], b["steady_windows"]),
                control_stages=summarize(b["prompt_trace"], b["steady_windows"], a["steady_windows"]))


def _host_kv_pair(paths, *, wider_prefill=False):
    env = [read_json(p, "environment.json") for p in paths]
    expected = dict(env[1], prefill_width=64) if wider_prefill else env[1]
    if ((wider_prefill and env[1].get("prefill_width") != 32)
            or env[0] != expected or not env[0].get("gpu_uuid") or not env[0].get("host_kv_leases")
            or not env[0].get("use_private_layout") or not env[0].get("reuse_read_ownership")):
        raise ValueError("runtime A/B must use identical same-card Host KV environments")
    for arm in paths:
        if (arm.parents[2] / "exit").read_text().strip() != "0":
            raise ValueError("run or holder restoration did not finish")
    summaries = [read_json(p, "summary.json") for p in paths]
    quality = [read_json(p, "quality.json")["requests"] for p in paths]
    return env[0]["gpu_uuid"], summaries, quality


def _matched_host_kv_windows(paths):
    gpu, (a, b), (qa, qb) = _host_kv_pair(paths)
    if (len(qa) != 90 or qa != qb or any(not a[k] or a[k] != b[k] for k in
            ("decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256"))):
        raise ValueError("runtime A/B changed the frozen trajectory")
    keys = ("actual_Q", "prefill_Q", "prefill_F", "M2T", "committed", "request_rounds", "completed",
            "underfilled", "fallback_rounds", "numeric_fallback_rounds")
    windows = list(zip((0, 32), a["steady_windows"], b["steady_windows"], strict=True))
    for start, c, ref in windows:
        if (c["first_round"] != start or ref["first_round"] != start
                or c["decoder_F"] != 32 or ref["decoder_F"] != 32 or any(c[k] != ref[k] for k in keys)):
            raise ValueError("runtime A/B has differing measured work")
    return dict(gpu_uuid=gpu, matched_quality_receipts=len(qa)), keys, windows


def summarize_prompt_readiness(samples):
    order = ("after_prefill", "before_layout", "after_layout", "forward_batch", "bind_host_checks",
             "ownership_operands", "ownership_check_and_sync", "fa2_plan", "validate_batch",
             "after_prelaunch_checks")
    if set(samples) != {str(i) for i in range(64)}:
        raise ValueError("prompt probe must cover both complete measured windows")
    result = []
    for start in (0, 32):
        first_ready, times = defaultdict(int), defaultdict(list)
        for i in range(start, start+32):
            sample = samples[str(i)]
            marks = sample["checkpoints"]
            if not marks and "prompt_q" not in sample:
                first_ready["no_prompt"] += 1
                continue
            if sample.get("prompt_q", 0) <= 0 or set(marks) != set(order):
                raise ValueError(f"missing readiness checkpoint in wave {i}")
            ready = [marks[k]["ready"] for k in order]
            host_ms = [marks[k]["ms_since_submit"] for k in order]
            if not ready[-1] or ready != sorted(ready) or host_ms != sorted(host_ms) or host_ms[0] < 0:
                raise ValueError(f"invalid readiness timeline in wave {i}")
            first_ready[order[ready.index(True)]] += 1
            for stage, ms in zip(order, host_ms, strict=True):
                times[stage].append(ms)
        result.append(dict(first_wave=start, first_ready=dict(first_ready),
                           host_ms_p50={k: median(v) for k, v in times.items()}))
    return result


def audit_prompt_readiness(traced, control):
    info, _, windows = _matched_host_kv_windows((traced, control))
    summary = read_json(traced, "summary.json")
    rows = summarize_prompt_readiness(summary["prompt_ready_probe"])
    for row, (_, probe, original) in zip(rows, windows, strict=True):
        with_prompt = 32 - row["first_ready"].get("no_prompt", 0)
        if not 0 < with_prompt <= probe["prefill_F"]:
            raise ValueError("prompt readiness coverage is inconsistent with the prefill ledger")
        row.update(prefill_F=probe["prefill_F"], traced_wall_ms=probe["wall_ms"]/32,
                   control_wall_ms=original["wall_ms"]/32)
    return dict(**info, windows=rows)


def audit_decoder_pinned_upload(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    timeline = [read_json(arm, "summary.json")["prompt_ready_probe"] for arm in (candidate, control)]
    ready_pair = [summarize_prompt_readiness(samples) for samples in timeline]
    rows = []
    for j, (start, c, ref) in enumerate(windows):
        if any(w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"]
               or w.get("ownership_compact_waves") != 32 or w.get("slot_prefix_waves") != 32 for w in (c, ref)):
            raise ValueError("pinned upload requires full batches on the audited compact Host KV route")
        if not 0 < c["ownership_checked_rows"] == ref["ownership_checked_rows"]:
            raise ValueError("pinned upload changed device ownership coverage")
        paired = list(zip(*([arm[str(i)] for i in range(start, start+32)] for arm in timeline), strict=True))
        if any(c_sample.get("prompt_q") != r_sample.get("prompt_q") for c_sample, r_sample in paired):
            raise ValueError("pinned upload changed the final prefill group")
        paid = [(a, b) for a, b in paired if "prompt_q" in a]
        if not paid or any(a.get("decoder_pinned_uploads") is not True or
                           b.get("decoder_pinned_uploads") is not False for a, b in paid):
            raise ValueError("pinned upload A/B has not exercised its registered transport")

        def arm(w, k):
            samples = [p[k]["checkpoints"] for p in paid]
            bounds = (("forward_batch", "after_layout", "forward_batch"),
                      ("bind_until_host_checks", "forward_batch", "bind_host_checks"),
                      ("layout_to_verified", "after_layout", "after_prelaunch_checks"))
            return dict(**ready_pair[k][j], wall_ms=w["wall_ms"]/32,
                        bind_ms=w["decoder_bind_ms"]/32, prefill_ms=w["standalone_prefill_wall_ms"]/32,
                        decoder_cuda_ms=w["forward_cuda_ms"]/32,
                        stage_ms_p50={name: median(s[end]["ms_since_submit"]-s[begin]["ms_since_submit"]
                                                  for s in samples) for name, begin, end in bounds})

        rows.append(dict(first_wave=start, **{k: c[k] for k in keys}, verified_upload_waves=len(paid),
                         candidate=arm(c, 0), control=arm(ref, 1)))
    return dict(**info, windows=rows)


def audit_separate_ownership(compact, control):
    """Compare two uninstrumented runs that proved the expected check on every wave."""
    info, keys, windows = _matched_host_kv_windows((compact, control))
    rows = []
    for start, c, ref in windows:
        if (c.get("ownership_compact_waves") != 32 or ref.get("ownership_expanded_waves") != 32 or
                c.get("ownership_expanded_waves", 0) or ref.get("ownership_compact_waves", 0) or
                not 0 < c["ownership_checked_rows"] == ref["ownership_checked_rows"]):
            raise ValueError("ownership A/B has missing check coverage")
        rows.append(dict(first_wave=start, **{k: c[k] for k in keys},
                         ownership_checked_rows=c["ownership_checked_rows"],
                         compact_ms=c["wall_ms"]/32, expanded_ms=ref["wall_ms"]/32,
                         wall_reduction=1-c["wall_ms"]/ref["wall_ms"],
                         compact_bind_ms=c["decoder_bind_ms"]/32, expanded_bind_ms=ref["decoder_bind_ms"]/32,
                         compact_tps=1000*c["committed"]/c["wall_ms"],
                         expanded_tps=1000*ref["committed"]/ref["wall_ms"]))
    return dict(**info, windows=rows)


def audit_split_read_prefix(candidate, control, *, both_split=False, device_cache=False):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    rows = []
    for start, c, ref in windows:
        if any(w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"]
               or w.get("ownership_compact_waves") != 32 or w.get("slot_prefix_waves") != 32 for w in (c, ref)):
            raise ValueError("split read prefix requires full batches on the audited compact Host KV route")
        if (c.get("split_prefix_waves") != 32 or ref.get("split_prefix_waves", 0) != (32 if both_split else 0)
                or not 0 < c["split_prefix_groups"] == c["slot_prefix_groups"] == ref["slot_prefix_groups"]
                or (both_split and ref["split_prefix_groups"] != c["split_prefix_groups"])
                or not 0 < c["ownership_checked_rows"] == ref["ownership_checked_rows"]):
            raise ValueError("split read prefix changed ownership coverage or did not exercise its path")

        def arm(w):
            return dict(wall_ms=w["wall_ms"]/32, layout_ms=w["compiled_layout_ms"]/32,
                        bind_ms=w["decoder_bind_ms"]/32, prefill_ms=w["standalone_prefill_wall_ms"]/32,
                        decoder_cuda_ms=w["forward_cuda_ms"]/32)

        rows.append(dict(first_wave=start, **{k: c[k] for k in keys}, split_prefix_groups=c["split_prefix_groups"],
                         checked_rows=c["ownership_checked_rows"], candidate=arm(c), control=arm(ref)))
        if device_cache:
            saved = c.get("device_prefix_saved_rows", 0)
            staged = c.get("device_prefix_staged_rows", 0)
            suffix = c.get("device_prefix_suffix_rows", 0)
            if (c.get("device_prefix_waves") != 32 or ref.get("device_prefix_waves", 0)
                    or min(saved, staged, suffix) <= 0 or saved+staged+suffix != c["ownership_checked_rows"]):
                raise ValueError("device prefix cache upload counters do not cover the checked slots")
            rows[-1].update(device_staged_prefix_rows=staged, uploaded_suffix_rows=suffix,
                            saved_slot_rows=saved, saved_slot_fraction=saved/c["ownership_checked_rows"])
    return dict(**info, windows=rows)


def first_window_bind_phases(directory):
    with (directory / "rounds.jsonl").open() as raw:
        rows = [json.loads(line) for line in raw]
    if [r["round"] for r in rows] != list(range(32)):
        raise ValueError("binding breakdown needs all 32 first-window waves")
    stages = [r.get("decoder_bind_split", {}).get("stages", {}) for r in rows]
    required = {"forward_batch", "bind_host_checks", "ownership_operands", "ownership_check_and_sync", "fa2_plan"}
    clocks = ("wall_ms", "thread_ms")
    if (not required <= stages[0].keys() or any(s.keys() != stages[0].keys() for s in stages)
            or any(set(c) != set(clocks) or any(not isfinite(v) or v < 0 for v in c.values())
                   for s in stages for c in s.values())):
        raise ValueError("missing or inconsistent decoder bind stages")
    return dict(waves=len(rows), prompt_pending=sum(r["decoder_bind_split"]["prompt_pending"] for r in rows),
                stages={name: {clock: {
                    "mean": mean(w[name][clock] for w in stages),
                    "median": median(w[name][clock] for w in stages),
                } for clock in clocks} for name in stages[0]})


def audit_combined_bind_profile(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    if any(w.get("split_prefix_waves") != 32 or w.get("ownership_compact_waves") != 32
           for _, c, ref in windows for w in (c, ref)):
        raise ValueError("binding probe must cover the combined split-prefix path")
    return dict(**info, diagnostic_only=True, binding=first_window_bind_phases(candidate),
                windows=[dict(first_wave=start, **{k: c[k] for k in keys}) for start, c, _ in windows])


def audit_layout_phases(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    phase_names = ("projection", "prefix", "slots_and_aliases", "visibility",
                   "read_groups", "request_output", "final_output")
    rows = []
    for start, c, ref in windows:
        expected = {"layout_thread_ns_" + phase for phase in phase_names}
        present = {k for k in c if k.startswith("layout_thread_ns_")}
        if (c.get("layout_phase_waves") != 32 or c.get("layout_phase_requests") != c["request_rounds"]
                or ref.get("layout_phase_waves", 0) or present != expected
                or c.get("split_prefix_waves") != 32 or c.get("ownership_compact_waves") != 32
                or any(type(c[k]) is not int or c[k] <= 0 for k in expected)):
            raise ValueError("layout phase probe has missing or inconsistent coverage")
        phases = {phase: c["layout_thread_ns_" + phase]/32e6 for phase in phase_names}
        rows.append(dict(first_wave=start, **{k: c[k] for k in keys}, phases_thread_ms=phases,
                         measured_compiler_thread_ms=sum(phases.values()),
                         profiled_layout_wall_ms=c["compiled_layout_ms"]/32,
                         control_layout_wall_ms=ref["compiled_layout_ms"]/32))
    return dict(**info, diagnostic_only=True, windows=rows)


def first_window_prefill_tail(candidate, control, candidate_total, control_total):
    def load(directory, total):
        with (directory / "rounds.jsonl").open() as raw:
            waves = [json.loads(line) for line in raw]
        if ([w["round"] for w in waves] != list(range(32))
                or any(not isfinite(w[k]) or w[k] < 0 for w in waves for k in ("prefill_ms", "wall_ms"))
                or not isclose(sum(w["prefill_ms"] for w in waves), total, abs_tol=0.01)):
            raise ValueError("first-window waves do not reconcile with the prefill ledger")
        return waves

    pairs = list(zip(load(candidate, candidate_total), load(control, control_total), strict=True))
    match = ("actual_Q", "prefill_Q", "prefill_group_q", "M2T", "committed")
    if any(any(c[k] != ref[k] for k in match) for c, ref in pairs):
        raise ValueError("first-window prefill tail requires identical per-wave work")

    def prefill_delta(pair):
        c, ref = pair
        return c["prefill_ms"] - ref["prefill_ms"]

    c, ref = max(pairs, key=lambda pair: abs(prefill_delta(pair)))
    return dict(
        waves=len(pairs),
        median_paired_wall_delta_ms=median(c["wall_ms"] - ref["wall_ms"] for c, ref in pairs),
        total_prefill_delta_ms=candidate_total-control_total,
        max_abs_prefill_delta_wave=dict(
            wave=c["round"], prompt_q=c["prefill_Q"], prompt_groups_q=c["prefill_group_q"],
            candidate_prefill_ms=c["prefill_ms"], control_prefill_ms=ref["prefill_ms"],
            candidate_wall_ms=c["wall_ms"], control_wall_ms=ref["wall_ms"],
        ),
    )


def audit_prefix_alias_index(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    rows = []
    for start, c, ref in windows:
        reused = c.get("prefix_alias_reused_slots", 0)
        checked = c.get("ownership_checked_rows", 0)
        if (c.get("prefix_alias_index_waves") != 32 or ref.get("prefix_alias_index_waves", 0)
                or not 0 < reused <= checked or checked != ref.get("ownership_checked_rows")
                or c.get("split_prefix_groups") != ref.get("split_prefix_groups")
                or any(w.get("split_prefix_waves") != 32 or w.get("ownership_compact_waves") != 32
                       or w.get("layout_phase_waves", 0) for w in (c, ref))):
            raise ValueError("prefix alias index has missing reuse or unequal device coverage")

        def per_wave(w):
            return dict(layout_ms=w["compiled_layout_ms"]/32, bind_ms=w["decoder_bind_ms"]/32,
                        prefill_ms=w["standalone_prefill_wall_ms"]/32, wall_ms=w["wall_ms"]/32)

        rows.append(dict(first_wave=start, **{k: c[k] for k in keys}, reused_prefix_slots=reused,
                         checked_slots=checked, candidate=per_wave(c), control=per_wave(ref)))
        if start == 0:
            rows[-1]["prefill_tail"] = first_window_prefill_tail(
                candidate, control, c["standalone_prefill_wall_ms"], ref["standalone_prefill_wall_ms"])
    return dict(**info, windows=rows)


def audit_packed_ownership_upload(candidate, control, *, typed_prefix=False):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    mode = "typed_prefix_waves" if typed_prefix else "packed_ownership_upload_waves"
    rows = []
    for start, c, ref in windows:
        if (c.get(mode) != 32 or ref.get(mode) != 0
                or any(w.get("ownership_compact_waves") != 32 or w.get("slot_prefix_waves") != 32
                       or w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"]
                       for w in (c, ref))
                or c["ownership_checked_rows"] <= 0
                or any(c[k] != ref[k] for k in ("ownership_checked_rows", "slot_prefix_groups"))):
            raise ValueError("compact operand upload A/B does not have identical check coverage")

        def per_wave(w):
            return dict(wall_ms=w["wall_ms"]/32, prefill_ms=w["standalone_prefill_wall_ms"]/32,
                        bind_ms=w["decoder_bind_ms"]/32, layout_ms=w["compiled_layout_ms"]/32,
                        decoder_cuda_ms=w["forward_cuda_ms"]/32,
                        tpf=w["M2T"]/32, delivered_tps=1000*w["committed"]/w["wall_ms"])

        coverage = dict(packed_upload_waves=c[mode])
        if typed_prefix:
            typed_rows = c.get("typed_prefix_rows", 0)
            if (not 0 < typed_rows <= c["ownership_checked_rows"] or ref.get("typed_prefix_rows") != 0
                    or any(w.get("split_prefix_waves") != 32 or w.get("packed_ownership_upload_waves", 0)
                           for w in (c, ref))):
                raise ValueError("typed prefix A/B has invalid cached row coverage")
            coverage = dict(typed_prefix_waves=c[mode], typed_prefix_rows=typed_rows)
        rows.append(dict(first_wave=start, **{key: c[key] for key in keys}, **coverage,
                         checked_rows=c["ownership_checked_rows"], candidate=per_wave(c), control=per_wave(ref)))
    return dict(**info, windows=rows, binding={
        "candidate": first_window_bind_phases(candidate), "control": first_window_bind_phases(control),
    })


def audit_slot_prefix(slots, control):
    info, keys, windows = _matched_host_kv_windows((slots, control))
    rows = []
    for start, candidate, ref in windows:
        if (candidate.get("slot_prefix_waves") != 32 or ref.get("slot_prefix_waves") != 32
                or not 0 < candidate["prefix_groups"] == ref["prefix_groups"] == candidate["slot_prefix_groups"]
                or ref.get("slot_prefix_groups") != 0):
            raise ValueError("slot prefix A/B has missing prefix coverage")

        def phases(w):
            return dict(wall_ms=w["wall_ms"]/32, compiled_layout_ms=w["compiled_layout_ms"]/32,
                        prefill_ms=w["standalone_prefill_wall_ms"]/32, cuda_ms=w["forward_cuda_ms"]/32,
                        delivered_tps=1000*w["committed"]/w["wall_ms"])

        rows.append(dict(first_wave=start, **{k: candidate[k] for k in keys},
                         prefix_groups=candidate["prefix_groups"],
                         slot_prefix=phases(candidate), control=phases(ref)))
    return dict(**info, windows=rows)


def audit_partitioned_paid_keys(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    rows = []
    for start, c, ref in windows:
        if (any(w.get("paid_key_waves") != 32 or w.get("ownership_compact_waves") != 32
                or w.get("slot_prefix_waves") != 32 for w in (c, ref))
                or not 0 < c["partitioned_paid_keys"] <= c["request_rounds"]
                or ref["partitioned_paid_keys"] != 0):
            raise ValueError("paid-key A/B has missing path coverage")
        if any(c[k] != ref[k] for k in ("prefix_groups", "slot_prefix_groups", "ownership_checked_rows")):
            raise ValueError("paid-key A/B changed the combined decoder paths")

        def phases(w):
            return dict(wall_ms=w["wall_ms"]/32, prefill_ms=w["standalone_prefill_wall_ms"]/32,
                        sample_commit_ms=w["decoder_sample_commit_ms"]/32,
                        forward_cuda_ms=w["forward_cuda_ms"]/32,
                        tpf=w["M2T"]/32, delivered_tps=1000*w["committed"]/w["wall_ms"])

        rows.append(dict(first_wave=start, **{k: c[k] for k in keys},
                         partitioned_paid_keys=c["partitioned_paid_keys"],
                         candidate=phases(c), control=phases(ref)))
    return dict(**info, windows=rows)


def audit_batched_host_kv_clear(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    rows = []
    for start, c, ref in windows:
        launched = c.get("reclaim_clear_launches", 0)
        slots = c.get("reclaim_cleared_slots", 0)
        if (ref.get("batch_clear_waves", 0) or not 0 < launched < ref["completed"]
                or launched != c.get("batch_clear_waves") or ref.get("reclaim_clear_launches") != ref["completed"]
                or not 0 < slots == ref.get("reclaim_cleared_slots")
                or any(w.get("ownership_compact_waves") != 32
                       or w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"] for w in (c, ref))
                or not 0 < c["ownership_checked_rows"] == ref["ownership_checked_rows"]):
            raise ValueError("batched clears did not preserve the frozen lease and ownership coverage")

        def arm(w):
            return dict(wall_ms=w["wall_ms"]/32, sample_commit_ms=w["decoder_sample_commit_ms"]/32,
                        prefill_ms=w["standalone_prefill_wall_ms"]/32, cuda_ms=w["forward_cuda_ms"]/32)

        rows.append(dict(first_wave=start, **{k: c[k] for k in keys}, cleared_slots=slots,
                         candidate_launches=launched, control_launches=ref["completed"],
                         candidate=arm(c), control=arm(ref)))
    return dict(**info, windows=rows)


def audit_native_paid_span(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    rows = []
    for start, c, ref in windows:
        built = c.get("native_paid_snapshots", 0)
        if (not 0 < built == ref.get("native_paid_snapshots")
                or c.get("native_paid_span_snapshots") != built or ref.get("native_paid_span_snapshots", 0)
                or any(w.get("native_paid_snapshot_waves") != 32
                       or w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"] for w in (c, ref))):
            raise ValueError("native paid span A/B did not use both registered factories")

        def arm(w, directory):
            phases = dict(wall_ms=w["wall_ms"]/32, sample_commit_ms=w["decoder_sample_commit_ms"]/32,
                          prefill_ms=w["standalone_prefill_wall_ms"]/32)
            if start == 0:
                with (directory / "rounds.jsonl").open() as raw:
                    rounds = [json.loads(line) for line in raw]
                if [r["round"] for r in rounds] != list(range(32)) or (
                        sum(r["packed_heads_built"] for r in rounds) != built):
                    raise ValueError("native paid span A/B does not have the expected first-window profile")
                phases.update({key: mean(r["settlement_profile"][key] for r in rounds) for key in
                               ("controller_ms", "ledger_audit_ms", "scores_ms", "bookkeeping_ms")})
            return phases

        rows.append(dict(first_wave=start, **{k: c[k] for k in keys}, native_snapshots=built,
                         candidate=arm(c, candidate), control=arm(ref, control)))
    return dict(**info, windows=rows)


def audit_wider_prefill(candidate, control):
    gpu, (a, b), (qa, qb) = _host_kv_pair((candidate, control), wider_prefill=True)
    if len(qa) != 90 or len(qb) != 90:
        raise ValueError("expected both registered 90-request receipts")
    fingerprints = {k: bool(a[k] and a[k] == b[k]) for k in
                    ("decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256")}
    rows = []
    for start, c, ref in zip((0, 32), a["steady_windows"], b["steady_windows"], strict=True):
        if any(w["first_round"] != start or w["decoder_F"] != 32
               or w.get("ownership_compact_waves") != 32 or w.get("slot_prefix_waves") != 32
               or w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"] for w in (c, ref)):
            raise ValueError("expected full windows on the combined decoder path")

        def phases(w):
            return dict(actual_Q=w["actual_Q"], prefill_Q=w["prefill_Q"], M2T=w["M2T"], committed=w["committed"],
                        prefill_F=w["prefill_F"], wall_ms=w["wall_ms"]/32,
                        prefill_ms=w["standalone_prefill_wall_ms"]/32,
                        forward_cuda_ms=w["forward_cuda_ms"]/32,
                        tpf=w["M2T"]/32, delivered_tps=1000*w["committed"]/w["wall_ms"])

        same_work = all(c[k] == ref[k] for k in ("actual_Q", "prefill_Q", "M2T", "committed", "completed",
                                                 "request_rounds", "ownership_checked_rows"))
        rows.append(dict(first_wave=start, same_work=same_work, candidate=phases(c), control=phases(ref)))
    return dict(gpu_uuid=gpu, fingerprints=fingerprints, identical_quality_receipts=qa == qb,
                exact_comparison=qa == qb and all(fingerprints.values()) and all(r["same_work"] for r in rows),
                candidate_peak_bytes=a["window_peak_allocated_bytes"],
                control_peak_bytes=b["window_peak_allocated_bytes"], windows=rows)


def audit_intergroup_prompt_check(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    a, b = (read_json(p, "summary.json") for p in (candidate, control))
    if a.get("defer_all_prompt_checks") is not True or "defer_all_prompt_checks" in b:
        raise ValueError("expected exactly one inter-group prompt check candidate")
    rows = []
    for start, c, ref in windows:
        moved = c["intergroup_checks_deferred"]
        if (any(w.get("ownership_compact_waves") != 32 or w.get("slot_prefix_waves") != 32
                or w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"] for w in (c, ref))
                or not 0 <= moved < c["prefill_F"] or ref.get("intergroup_checks_deferred", 0)
                or any(c[k] != ref[k] for k in ("prefix_groups", "ownership_checked_rows"))):
            raise ValueError("inter-group prompt check A/B has invalid path coverage")

        def phases(w):
            return dict(wall_ms=w["wall_ms"]/32, prefill_ms=w["standalone_prefill_wall_ms"]/32,
                        forward_cuda_ms=w["forward_cuda_ms"]/32,
                        tpf=w["M2T"]/32, delivered_tps=1000*w["committed"]/w["wall_ms"])

        rows.append(dict(first_wave=start, **{k: c[k] for k in keys}, intergroup_checks_deferred=moved,
                         candidate=phases(c), control=phases(ref)))
    if not any(w["intergroup_checks_deferred"] for w in rows):
        raise ValueError("inter-group prompt check candidate did not hit a multi-group wave")
    return dict(**info, windows=rows)


def audit_prefill_linear(candidate, control):
    info, _, windows = _matched_host_kv_windows((candidate, control))
    for _, c, ref in windows:
        if any(w.get("ownership_compact_waves") != 32 or w.get("slot_prefix_waves") != 32
               or w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"]
               for w in (c, ref)):
            raise ValueError("linear prewarm A/B did not exercise the combined runtime in every wave")
    arms = []
    for mode, path in (("warm", candidate), ("control", control)):
        s = read_json(path, "summary.json")
        r = s["prefill_linear_probe"]
        x = r["measured_input"]
        calls_ok = r["calls"] > 0 if mode == "warm" else r["calls"] == 0
        if (r["mode"] != mode or not calls_ok
                or x != r["synthetic_input"] or len(x["shape"]) != 2 or x["shape"][0] != 1089
                or x["stride"] != [x["shape"][1], 1] or x["alignment"] != 0
                or x["dtype"] != "torch.bfloat16" or not x["contiguous"]):
            raise ValueError("invalid projection exercise or input signature")
        rows = s["prompt_trace"]
        phases = summarize(rows, s["steady_windows"], s["steady_windows"])
        if rows[37]["prefill_q"] != [1089]:
            raise ValueError("wave 37 does not contain exactly one Q1089 prefill")
        g, = rows[37]["groups"]
        arms.append(dict(probe=r, windows=phases, wave37=dict(prefill_ms=rows[37]["prefill_ms"],
                         wall_ms=rows[37]["wall_ms"], allocator=g["model_allocator_delta"],
                         model=g["phases"]["model_submit"])))
    if any(arms[0]["probe"][k] != arms[1]["probe"][k] for k in ("initial_inputs", "measured_input")):
        raise ValueError("projection inputs changed between A/B")
    return dict(**info, warm=arms[0], control=arms[1])


def audit_host_score_only(candidate, control):
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    phases = audit(candidate, control)
    rows = []
    for (start, c, ref), phase in zip(windows, phases, strict=True):
        hits = c["host_score_only_payments"]
        if (not hits or hits != c["request_rounds"] or ref["host_score_only_payments"]
                or any(w.get("ownership_compact_waves") != 32 or w.get("slot_prefix_waves") != 32
                       or w["underfilled"] or w["fallback_rounds"] or w["numeric_fallback_rounds"]
                       for w in (c, ref))):
            raise ValueError("host-score-only A/B does not have full path coverage")

        def per_wave(w):
            return dict(wall_ms=w["wall_ms"]/32, prefill_ms=w["standalone_prefill_wall_ms"]/32,
                        cuda_forward_ms=w["forward_cuda_ms"]/32,
                        sample_commit_ms=w["decoder_sample_commit_ms"]/32,
                        tpf=w["M2T"]/32, delivered_tps=1000*w["committed"]/w["wall_ms"])

        rows.append(dict(first_wave=start, **{key: c[key] for key in keys}, hits=hits,
                         candidate=per_wave(c), control=per_wave(ref),
                         slow_prefill=phase["slow_prefill"]))
    return dict(**info, windows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="traced 1-tuned_decoder_moe receipt")
    parser.add_argument("control", type=Path, help="untraced 1-tuned_decoder_moe receipt")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--allocator-ab", action="store_true",
                       help="instead compare traced allocator enabled and disabled receipts")
    modes.add_argument("--prompt-small-pool-prime-ab", action="store_true",
                       help="compare traced small-pool priming against zero priming")
    modes.add_argument("--prompt-scratch-ab", action="store_true",
                       help="instead compare traced prompt Q/K scratch and control receipts")
    modes.add_argument("--fa2-workspace-ab", action="store_true",
                       help="instead compare traced persistent and per-wave FA2 workspace receipts")
    modes.add_argument("--joint-prelaunch-ab", action="store_true",
                       help="instead compare joined and separate prelaunch checks")
    modes.add_argument("--async-joint-prelaunch-ab", action="store_true",
                       help="compare asynchronous and blocking uploads within the joint check")
    modes.add_argument("--prompt-metadata-ab", action="store_true",
                       help="instead compare packed prompt metadata and the original preparation")
    modes.add_argument("--separate-ownership-ab", action="store_true",
                       help="instead compare compact and expanded separate decoder ownership checks")
    modes.add_argument("--packed-ownership-upload-ab", action="store_true",
                       help="compare one upload with two for already-compact ownership operands")
    modes.add_argument("--typed-prefix-ab", action="store_true",
                       help="compare cached int32 prefixes with fresh conversion for compact ownership")
    modes.add_argument("--combined-bind-profile", action="store_true",
                       help="attribute binding costs on the active split-prefix decoder path")
    modes.add_argument("--layout-phases", action="store_true",
                       help="attribute layout compiler work with a matched uninstrumented receipt")
    modes.add_argument("--prefix-alias-index-ab", action="store_true",
                       help="compare incremental prefix alias checking with per-wave reconstruction")
    modes.add_argument("--prompt-readiness", action="store_true",
                       help="audit the last prompt group's stream readiness against an unprobed run")
    modes.add_argument("--decoder-pinned-upload-ab", action="store_true",
                       help="compare pinned nonblocking decoder metadata uploads with blocking uploads")
    modes.add_argument("--split-read-prefix-ab", action="store_true",
                       help="compare compact split read positions with materialized read positions")
    modes.add_argument("--bounded-prefix-scan-ab", action="store_true",
                       help="compare two split-prefix runs differing in the bounded host scan")
    modes.add_argument("--device-prefix-cache-ab", action="store_true",
                       help="compare split-prefix runs with and without device-resident prefix slots")
    modes.add_argument("--slot-prefix-ab", action="store_true",
                       help="instead compare slot-vector and ResidentSlot prefixes")
    modes.add_argument("--paid-key-ab", action="store_true",
                       help="compare partitioned and materialized paid visibility checks")
    modes.add_argument("--batched-host-kv-clear-ab", action="store_true",
                       help="compare batched and per-request clearing of retired request rows")
    modes.add_argument("--native-paid-span-ab", action="store_true",
                       help="compare native paid snapshots with and without repeated Python row validation")
    modes.add_argument("--prefill-width-ab", action="store_true",
                       help="compare widths 64 and 32 on the combined Host KV path")
    modes.add_argument("--intergroup-prompt-check-ab", action="store_true",
                       help="compare deferring intermediate prefill checks with deferring the last one only")
    modes.add_argument("--prefill-linear-ab", action="store_true",
                       help="compare exact-shape projection prewarm with an input-only control")
    modes.add_argument("--host-score-only-ab", action="store_true",
                       help="compare frozen settlement with and without per-request logits views")
    parser.add_argument("--prime-mib", type=int, default=32,
                        help="expected nonzero size of the small-pool priming arm")
    args = parser.parse_args()
    report = (audit_allocator if args.allocator_ab else audit_prompt_scratch if args.prompt_scratch_ab
              else partial(audit_small_pool_prime, prime_mib=args.prime_mib) if args.prompt_small_pool_prime_ab
              else audit_fa2_workspace if args.fa2_workspace_ab
              else audit_joint_prelaunch if args.joint_prelaunch_ab
              else audit_prompt_metadata if args.prompt_metadata_ab
              else audit_separate_ownership if args.separate_ownership_ab
              else audit_packed_ownership_upload if args.packed_ownership_upload_ab
              else partial(audit_packed_ownership_upload, typed_prefix=True) if args.typed_prefix_ab
              else audit_combined_bind_profile if args.combined_bind_profile
              else audit_layout_phases if args.layout_phases
              else audit_prefix_alias_index if args.prefix_alias_index_ab
              else audit_prompt_readiness if args.prompt_readiness
              else audit_decoder_pinned_upload if args.decoder_pinned_upload_ab
              else audit_split_read_prefix if args.split_read_prefix_ab
              else audit_partitioned_paid_keys if args.paid_key_ab
              else audit_batched_host_kv_clear if args.batched_host_kv_clear_ab
              else audit_native_paid_span if args.native_paid_span_ab
              else audit_wider_prefill if args.prefill_width_ab
              else audit_intergroup_prompt_check if args.intergroup_prompt_check_ab
              else audit_prefill_linear if args.prefill_linear_ab
              else audit_host_score_only if args.host_score_only_ab
              else audit_slot_prefix if args.slot_prefix_ab
              else audit_async_joint_prelaunch if args.async_joint_prelaunch_ab else audit)
    result = (audit_split_read_prefix(args.trace, args.control, both_split=True, device_cache=True)
              if args.device_prefix_cache_ab else
              audit_split_read_prefix(args.trace, args.control, both_split=True)
              if args.bounded_prefix_scan_ab else report(args.trace, args.control))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
