"""Export compact 32-round scheduler evidence and render the review figures."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median, quantiles

from bdlm_serving.runtime.mixedq_timedb import fingerprint
from tools.mixedq_scheduler32 import (
    B, CAP, MEASURED, OFFERS, WARMUP, FIXED_ORDER, PREVIEW_ORDER, LIGHT_FIXED_ORDER, SAMPLE_ORDER, SOLVER_ORDER,
    RESIDENT_ORDER, PREFIX_ORDER, TIME_ORDER, LOGIT_ORDER, HEAD_CLOSE_ORDER, PREFILL_ORDER,
    PREFILL_WIDTH_ORDERS, LIVE_PREFILL_ORDER, REQUEST_METADATA_ORDER, HOST_EDIT_ORDER,
    READ_OWNERSHIP_ORDER, QUOTE_MENU_ORDER, PRICE_ORDER, KV_LEASE_ORDER, PREFILL_ATTN_ORDER, SPAWN_ORDER,
    TRANSPORT_CHECK_ORDER, SLOT_CHECK_ORDER, PROJECTION_ORDER, PROJECTION_ROWS_ORDER, PAID_PREFIX_ORDER,
    DIRECT_TRANSPORT_ORDER, READ_PREFIX_ORDER, BATCH_PLANNER_ORDER, NATIVE_PLANNER_ORDER, COUNTED_MENU_ORDER,
    GAIN_TABLE_ORDER, ORDERED_BUDGET_ORDER, COMPACT_STATE_ORDER, SLOT_ENTRY_ORDER, COMBINED_PLAN_ORDER,
    SAMPLED_LOGIT_ORDER, PRIVATE_LAYOUT_ORDER, BATCH_UPLOAD_ORDER, PREWRITE_HEAD_ORDER,
    LEDGER_PREFIX_ORDER, DEVICE_OWNERSHIP_ORDER, GROUPED_PRICE_ORDER, NATIVE_QUOTE_ORDER, ORDINARY_CHOICE_ORDER,
    TERMINAL_QUOTE_ORDER, JOINT_CHOICE_ORDER, UNIQUE_PRICE_ORDER, DECODER_MOE_ORDER, REUSED_PAYMENT_MODES,
    POST_PREWRITE_MODES,
)


STAGES = ("U > 0", "M > 16", "8 < M ≤ 16", "0 < M ≤ 8", "M = 0, D > 0", "M = D = 0")
STRICT_RUNTIME_PAIRS = {
    KV_LEASE_ORDER: ("batch_kv_leases", "batched_kv_leases"),
    TRANSPORT_CHECK_ORDER: ("batch_transport_checks", "batched_transport"),
    SLOT_CHECK_ORDER: ("setwise_slot_checks", "setwise_slot_checks"),
    PROJECTION_ORDER: ("reuse_projection_prefix", "prefix_visibility"),
    PROJECTION_ROWS_ORDER: ("direct_projection_rows", "direct_rows"),
    PAID_PREFIX_ORDER: ("reuse_paid_prefix", "paid_prefix_visibility"),
    DIRECT_TRANSPORT_ORDER: ("direct_transport", "direct_transport"),
    READ_PREFIX_ORDER: ("reuse_read_prefix", "validate_read_suffix"),
    BATCH_PLANNER_ORDER: ("batch_planner", "batch_planner"),
    NATIVE_PLANNER_ORDER: ("native_price", "native_price"),
    COUNTED_MENU_ORDER: ("counted_menu", "counted_menu"),
    GAIN_TABLE_ORDER: ("gain_table", "table_gains"),
    ORDERED_BUDGET_ORDER: ("ordered_budget", "ordered_budget"),
    COMPACT_STATE_ORDER: ("compact_state", "compact_state"),
    SLOT_ENTRY_ORDER: ("reuse_slot_entries", "reused_slot_entries"),
    COMBINED_PLAN_ORDER: ("compact_state", "combined_plan"),
    SAMPLED_LOGIT_ORDER: ("sampled_vocab_rows", "sampled_vocab_rows"),
    PRIVATE_LAYOUT_ORDER: ("use_private_layout", "compiled_layout"),
    BATCH_UPLOAD_ORDER: ("batch_uploads", "batched_uploads"),
    PREWRITE_HEAD_ORDER: ("reuse_prewrite_head", "cached_prewrite_head"),
    LEDGER_PREFIX_ORDER: ("prefix_ledger", "prefix_ledger"),
    DEVICE_OWNERSHIP_ORDER: ("private_device_validation", "fused_device_checks"),
    GROUPED_PRICE_ORDER: ("grouped_price", "grouped_price"),
    NATIVE_QUOTE_ORDER: ("native_quotes", "native_quotes"),
    ORDINARY_CHOICE_ORDER: ("reuse_ordinary_choice", "reused_choice"),
    TERMINAL_QUOTE_ORDER: ("terminal_debt_counts", "terminal_debt_counts"),
    JOINT_CHOICE_ORDER: ("reuse_joint_choice", "reused_joint_choice"),
    UNIQUE_PRICE_ORDER: ("unique_price_vectors", "unique_price_vectors"),
    DECODER_MOE_ORDER: ("tuned_decoder_moe", "tuned_decoder_moe"),
}
STRICT_RUNTIME_MODES = {mode: flag for order, (flag, _) in STRICT_RUNTIME_PAIRS.items() for mode in order}
PROJECTION_MODES = frozenset((*PROJECTION_ORDER, *PROJECTION_ROWS_ORDER))
PLAN_PRICE_MODES = frozenset((*NATIVE_PLANNER_ORDER, *COUNTED_MENU_ORDER, *GAIN_TABLE_ORDER, *ORDERED_BUDGET_ORDER,
                            *COMPACT_STATE_ORDER, *SLOT_ENTRY_ORDER, *COMBINED_PLAN_ORDER, *SAMPLED_LOGIT_ORDER,
                            *PRIVATE_LAYOUT_ORDER, *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER, *POST_PREWRITE_MODES))
COMPILED_LAYOUT_MODES = frozenset(("compiled_layout", *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER,
                                   *POST_PREWRITE_MODES))
PLAN_MODES = frozenset((*READ_PREFIX_ORDER, *BATCH_PLANNER_ORDER, *PLAN_PRICE_MODES))
SETTLEMENT_MODES = frozenset((*PAID_PREFIX_ORDER, *DIRECT_TRANSPORT_ORDER, *PLAN_MODES))
PREFILL_WIDTH_MODES = {mode for order in PREFILL_WIDTH_ORDERS.values() for mode in order}


def mud_stage(row):
    if row["U"]:
        return STAGES[0]
    if row["M"] > 16:
        return STAGES[1]
    if row["M"] > 8:
        return STAGES[2]
    if row["M"]:
        return STAGES[3]
    return STAGES[4] if row["D"] else STAGES[5]


def load_json(path):
    return json.loads(path.read_bytes())


def summarize_prefill(path, waves, env):
    records = []
    for wave in waves:
        entries = wave["prefill_profile"]
        physical_wall = sum(v["iteration_wall_ms"] for v in entries)
        if ([v["q"] for v in entries] != wave["prefill_group_q"] or physical_wall > wave["prefill_ms"]
                or sum(v["requests"] for v in entries) != len(wave["admitted"])):
            raise ValueError(f"{path}: prefill timings do not match the physical batch ledger")
        for entry in entries:
            if (not 1 <= entry["requests"] <= env["prefill_width"]
                    or not 0 < entry["q"] <= env["max_prefill_q"]
                    or not 0 < entry["forward_cuda_ms"] <= entry["iteration_wall_ms"]
                    or not isclose(sum(entry["phase_wall_ms"].values()), entry["iteration_wall_ms"])):
                raise ValueError(f"{path}: invalid prefill batch phases")
        records.extend(entries)
    phases = Counter()
    for entry in records:
        phases.update(entry["phase_wall_ms"])
    physical_wall = sum(v["iteration_wall_ms"] for v in records)
    return dict(forward_F=len(records), model_cuda_ms=sum(v["forward_cuda_ms"] for v in records),
                physical_wall_ms=physical_wall, phases_wall_ms=dict(phases),
                outside_group_ms=sum(w["prefill_ms"] for w in waves) - physical_wall,
                batch_request_hist=dict(Counter(v["requests"] for v in records)),
                q_range=[min(v["q"] for v in records), max(v["q"] for v in records)] if records else None)


def summarize_live_prefill(path, waves, summary, env):
    if not env.get("next_wave_admission") or env["decoder_transport"] != "direct":
        raise ValueError(f"{path}: live prefill arms need a common direct decoder and delayed admission")
    last_admitted = set()
    startup = []
    for wave in summary["warmup"]+waves:
        paid = [row["rid"] for row in wave["requests"]]
        admitted = {rid for rid, _ in wave["admitted"]}
        mixed = wave["mixed_F"]
        if (len(admitted) != len(wave["admitted"]) or len(set(paid)) != len(paid)
                or len(paid)+len(admitted) != summary["n_target"] or admitted.intersection(paid)
                or not last_admitted.issubset(paid) or mixed not in (0, 1)
                or mixed != int(wave["mixed_prefill_q"] > 0)
                or (mixed and (wave["round"] < 0 or not env["mixed_prefill"]))
                or wave["physical_F"] != wave["decoder_F"]+wave["prefill_F"]
                or wave["prefill_Q"] != sum(q for _, q in wave["admitted"])):
            raise ValueError(f"{path}: delayed residency or physical model ledger is inconsistent")
        last_admitted = admitted
        if wave["round"] < 0:
            startup.append([wave["admitted"], [(row["rid"], row["revision"], row["offer"], row["actual_rows"])
                                                for row in wave["requests"]]])
    if env["mixed_prefill"] and not any(w["mixed_F"] for w in waves):
        raise ValueError(f"{path}: mixed execution was not exercised")
    return dict(mixed_prefill=env["mixed_prefill"], startup_schedule_sha256=fingerprint(startup),
                active_mean=sum(w["n_actual"] for w in waves)/len(waves),
                **{k: sum(w[k] for w in waves) for k in ("mixed_F", "mixed_prefill_q", "physical_F", "split_row_limit")},
                selected_lookup=dict(Counter(w["predicted_iter"]["status"] if w["predicted_iter"] else "fallback"
                                             for w in waves)),
                chosen_phase=dict(Counter(w["predicted_iter"]["phase"] if w["predicted_iter"] else "fallback"
                                          for w in waves)),
                candidate_coverage=dict(sum((Counter(w["coverage"]) for w in waves), Counter())),
                price_fallback=sum(w["price_fallback"] for w in waves))


def read_window(path, mode, position=None):
    env = load_json(path/"environment.json")
    summary = load_json(path/"summary.json")
    raw = (path/"rounds.jsonl").read_bytes()
    waves = [json.loads(row) for row in raw.splitlines()]
    if (summary["status"] != "complete" or summary["decoder_F"] != MEASURED
            or [w["round"] for w in waves] != list(range(MEASURED))):
        raise ValueError(f"{path}: incomplete window")
    if mode != "native" and not summary["allocator_restored"]:
        raise ValueError(f"{path}: allocator did not recover")
    if mode in COMPILED_LAYOUT_MODES and (
            env.get("use_private_layout") is not True
            or len(summary["warmup"]) != WARMUP
            or not all(w.get("decoder_plan_profile", {}).get("reference_checked") for w in summary["warmup"])
            or any(w["decoder_plan_profile"].get("reference_checked") for w in waves)):
        raise ValueError(f"{path}: expected an independent receipt check in each warmup wave only")
    for wave in waves:
        requests = wave["requests"]
        if (wave["n_actual"] != len(requests) or wave["decoder_F"] != 1
                or any(wave[key] != sum(r[field] for r in requests)
                       for key, field in (("actual_Q", "actual_rows"), ("M2T", "m2t"),
                                          ("committed", "committed")))):
            raise ValueError(f"{path}: physical wave and request ledgers disagree")
        groups = wave.get("prefill_group_q")
        if groups is not None and (len(groups) != wave["prefill_F"]
                                   or sum(groups)+wave.get("mixed_prefill_q", 0) != wave["prefill_Q"]):
            raise ValueError(f"{path}: physical prefill group ledger disagrees")
    counts = {key: sum(w[key] for w in waves) for key in ("actual_Q", "M2T", "committed")}
    if any(summary[k] != value for k, value in counts.items()):
        raise ValueError(f"{path}: summary differs from wave ledger")
    target = env.get("row_target")
    floors = [w["legal_row_floor"] for w in waves if w.get("legal_row_floor") is not None]
    if target is not None and floors and (
            len(floors) != len(waves) or any(w["actual_Q"] > max(target, floor)
                                             for w, floor in zip(waves, floors, strict=True))):
        raise ValueError(f"{path}: paid physical rows exceed the target and legal floor")

    offers, error = Counter(), []
    if mode in {"fixed", "fixed_rows"}:
        for wave in waves:
            for row in wave["requests"]:
                if row["offer"] != B and (row["offer"] != 2*B or row["paid_phase"] != "paid_eos"
                                          or row["successor_offer"] != "eos_debt"):
                    raise ValueError(f"{path}: unexpected fixed-block offer")
    if mode in {"pilot", "dynamic", "dynamic_rows",
                *PREVIEW_ORDER, *SAMPLE_ORDER, *SOLVER_ORDER, *RESIDENT_ORDER, *PREFIX_ORDER, *TIME_ORDER,
                *LOGIT_ORDER, *HEAD_CLOSE_ORDER, *PREFILL_ORDER, *PREFILL_WIDTH_MODES, *REQUEST_METADATA_ORDER,
                *HOST_EDIT_ORDER, *READ_OWNERSHIP_ORDER, *QUOTE_MENU_ORDER, *PRICE_ORDER,
                *PREFILL_ATTN_ORDER, *STRICT_RUNTIME_MODES, *SPAWN_ORDER, *LIVE_PREFILL_ORDER}:
        for wave in waves:
            offers.update((mud_stage(r), r["offer"]) for r in wave["requests"])
            estimate = wave["predicted_iter"]
            if estimate and estimate["phase"] == "closing" and not wave.get("mixed_F"):
                actual = wave["iteration_wall_ms"]
                error.append(100*abs(estimate["time_ms"]-actual)/actual)

    transitions = [[w["admitted"], [(r["rid"], r["offer"], r["actual_rows"], r["m2t"], r["committed"],
                                    r.get("retired"), r.get("tail_q"), r.get("visible_k"))
                                  for r in w["requests"]]] for w in waves]
    boundary = load_json(path/"gc_boundary.json") if position is not None else {}
    batch_root = path.parents[0 if position is None else 1]
    gpu_receipt = batch_root/"gpu.uuid"
    if not gpu_receipt.is_file():
        gpu_receipt = batch_root.parent/"gpu.uuid"
    card = gpu_receipt.read_text().strip()
    if mode in PROJECTION_MODES | SETTLEMENT_MODES and env["gpu_uuid"].removeprefix("GPU-") != card.removeprefix("GPU-"):
        raise ValueError(f"{path}: worker GPU does not match the guard receipt")
    inventory = {s: {k: sum(r[k] for r in summary[f"inventory_{s}"] if k in r)
                     for k in ("decoded_pending", "debt")}
                 for s in ("before", "after")} if mode != "native" else None
    cleanup_ms = boundary.get("post_window_gc_ms", 0.)
    tail_audit = summary.get("tail_delivery")
    if tail_audit is not None:
        measured = [r for r in tail_audit["paid"] if r["cohort"] == "measured"]
        drafts = [r for r in tail_audit["partitions"] if r["cohort"] == "measured"]
        if (sum(r["physical_q"] for r in measured) != counts["actual_Q"]
                or sum(r["m2t"] for r in measured) != counts["M2T"]
                or sum(r["delivered"] for r in measured) != counts["committed"]
                or sum(r["request_rounds"] for r in measured) != sum(w["n_actual"] for w in waves)
                or sum(r["tail_m2t"] for r in measured) != sum(r["drafted"] for r in drafts)
                or sum(r.get("tail_q", 0) for r in measured) != sum(
                    r["tail_q"] for w in waves for r in w["requests"])):
            raise ValueError(f"{path}: attribution does not reconcile with the physical decoder ledger")
    phases = Counter()
    check_cost = Counter()
    for wave in waves:
        phases.update(wave.get("phase_wall_ms", {}))
        if mode in TRANSPORT_CHECK_ORDER:
            checks = wave.get("transport_field_check_ms", {})
            if (checks.keys() != {"schedule", "worker", "ready"} or min(checks.values()) <= 0
                    or checks["schedule"] + checks["worker"] > wave["phase_wall_ms"]["worker_and_bind"]
                    or checks["ready"] > wave["phase_wall_ms"]["model_submit"]):
                raise ValueError(f"{path}: invalid decoder transport check timings")
            check_cost.update(checks)
    initial = summary.get("initial_prefill", {})
    return dict(mode=mode, position=position, source="/".join(path.parts[-(2 if position is None else 3):]),
                cohort=env.get("cohort"), seed=env["seed"], queue_sha256=env["queue_sha256"],
                frozen_sampling=env.get("frozen_sampling"), bounded_dp_rows=env.get("bounded_dp_rows"),
                reuse_committed_residents=env.get("reuse_committed_residents"),
                committed_prefix=env.get("committed_prefix"),
                reduce_logit_extrema=env.get("reduce_logit_extrema"),
                cuda_bf16_logit_check=env.get("cuda_bf16_logit_check"),
                head_close_bonus=env.get("head_close_bonus"),
                prefill_kv_only=env.get("prefill_kv_only"),
                prefill_width=env.get("prefill_width"),
                **(dict(prefill_profile=summarize_prefill(path, waves, env))
                   if env.get("profile_prefill") else {}),
                reuse_ordered_visibility=env.get("reuse_ordered_visibility"),
                index_trace_groups=env.get("index_trace_groups"),
                share_joint_reads=env.get("share_joint_reads"),
                host_edit_selection=env.get("host_edit_selection"),
                reuse_read_ownership=env.get("reuse_read_ownership"),
                shared_quote_menu=env.get("shared_quote_menu"),
                budget_solver=env.get("budget_solver"),
                **({STRICT_RUNTIME_MODES[mode]: env[STRICT_RUNTIME_MODES[mode]],
                    "prefill_bills_sha256": fingerprint([w["prefill_group_q"] for w in waves])}
                   if mode in STRICT_RUNTIME_MODES else {}),
                **(dict(setwise_slot_checks=env.get("setwise_slot_checks", False))
                   if mode not in SLOT_CHECK_ORDER and "setwise_slot_checks" in env else {}),
                **(dict(transport_field_check_ms=dict(check_cost)) if mode in TRANSPORT_CHECK_ORDER else {}),
                **(summarize_projection(path, waves, summary, env, mode) if mode in PROJECTION_MODES else {}),
                **(summarize_settlement(path, waves, summary, env, mode) if mode in SETTLEMENT_MODES else {}),
                **(summarize_plan_phases(path, waves, env, mode) if mode in PLAN_MODES else {}),
                **(dict(prefill_attention=env["prefill_attention"], decoder_attention=env["decoder_attention"])
                   if mode in PREFILL_ATTN_ORDER else {}),
                **(summarize_live_prefill(path, waves, summary, env) if mode in LIVE_PREFILL_ORDER else {}),
                max_prefill_q=env.get("max_prefill_q"),
                delay_early_spawn=env.get("delay_early_spawn"),
                closing_timedb_sha256=env.get("closing_timedb_sha256"),
                warmup_closing_timedb_sha256=env.get("warmup_closing_timedb_sha256"),
                row_target=target,
                physical_q_range=[min(w["actual_Q"] for w in waves), max(w["actual_Q"] for w in waves)],
                legal_row_floor_range=[min(floors), max(floors)] if floors else None,
                row_target_hits=sum(w["actual_Q"] == target for w in waves) if target is not None else None,
                row_target_overruns=sum(w.get("soft_row_overrun", 0)>0 for w in waves),
                max_target_overrun=max(w.get("soft_row_overrun", 0) for w in waves),
                gpu_uuid=card, timedb_source_gpu=env.get("timedb_source_gpu"),
                decoder_F=summary["decoder_F"], tpf=counts["M2T"]/summary["decoder_F"],
                committed_tps=1000*counts["committed"]/(summary["wall_ms"]+cleanup_ms),
                n=summary["n_target"], active=[min(w["n_actual"] for w in waves),
                                              max(w["n_actual"] for w in waves)],
                **counts, completed=sum(w["completed"] for w in waves), inventory=inventory,
                admitted=sum(len(w["admitted"]) for w in waves), wall_ms=summary["wall_ms"],
                prefill_Q=summary.get("prefill_Q"), prefill_F=summary.get("prefill_F"),
                max_prefill_group_q=max((q for w in waves for q in w.get("prefill_group_q", ())), default=None),
                initial_prefill_ms=initial.get("wall_ms"),
                initial_prefill_f=len(initial["group_q"]) if "group_q" in initial else None,
                max_initial_prefill_group_q=max(initial.get("group_q", ()), default=None),
                initial_prefill_peak_allocated_bytes=initial.get("peak_allocated_bytes"),
                window_peak_allocated_bytes=summary.get("window_peak_allocated_bytes"),
                forward_cuda_ms=summary["forward_cuda_ms"], prefill_ms=sum(w["prefill_ms"] for w in waves),
                phase_wall_ms=dict(phases),
                preview_ms=summary.get("preview_ms"), solver_ms=summary.get("solver_ms"),
                quote_ms=summary.get("quote_ms"), quote_audit=summary.get("quote_audit"),
                **({"price_audits": [w["price_audit"] for w in summary["warmup"]],
                    "price_fallback": sum(w.get("price_fallback", False) for w in waves),
                    "solver_coverage": dict(sum((Counter(w["coverage"]) for w in waves), Counter())),
                    "observed_solvers": sorted({w.get("solver", "") for w in waves})}
                   if mode in PRICE_ORDER else {}),
                fallback=sum(bool(w.get("fallback_reason")) for w in waves),
                q64_offers=sum(r["offer"] == 2*B for w in waves for r in w["requests"]),
                early_spawn_taken=sum(r["offer"] == 2*B and r["M"] > B//4 and r.get("successor_offer") == "spawn"
                                      for w in waves for r in w["requests"]),
                early_spawn_deferred=sum(bool(r.get("deferred_early_spawn")) for w in waves for r in w["requests"]),
                distinct_head_close=sum(bool(r.get("head_close_offers")) for w in waves for r in w["requests"]),
                selected_head_close=sum(bool(r.get("head_close_bonus")) for w in waves for r in w["requests"]),
                retired_blocks=sum(len(r.get("retired", ())) for w in waves for r in w["requests"]),
                post_gc_ms=cleanup_ms,
                **({"tail_delivery": tail_audit, "tail_audit_ms": summary["tail_audit_ms"]}
                   if tail_audit is not None else {}),
                gen2=sum(event[1] == 2 for w in waves for event in w.get("gc_events_ms", ())),
                closing_error_pct=[len(error), median(error), quantiles(error, n=100, method="inclusive")[94]]
                if len(error) >= 2 else None,
                mud_offers=[[stage, offer, count] for (stage, offer), count in sorted(offers.items())],
                rounds_sha256=sha256(raw).hexdigest(),
                transition_sha256=sha256(json.dumps(transitions).encode()).hexdigest(),
                sample_steps_sha256=summary.get("sample_steps_sha256"),
                decoder_metadata_sha256=summary.get("decoder_metadata_sha256"),
                warmup_sample_steps_sha256=summary.get("warmup_sample_steps_sha256"),
                start_inventory_sha256=fingerprint(summary["inventory_before"]) if mode != "native" else None,
                completed_sha256=sha256(json.dumps(summary["completed"]).encode()).hexdigest())


def quantile_ms(values):
    return dict(p50=median(values), p95=quantiles(values, n=100, method="inclusive")[94])


def summarize_planner_gc(waves):
    details = []
    for wave in waves:
        start = wave["planner_offset_ms"]
        stop = start + wave["planner_ms"]
        overlap = sum(max(0., min(stop, tick + duration) - max(start, tick))
                      for tick, _, duration in wave["gc_events_ms"])
        details.append(dict(round=wave["round"], choose_gc_ms=overlap,
                            validated_ms=wave["planner_ms"]+wave["budget_vector_ms"]))
    return dict(overlap_waves=sum(row["choose_gc_ms"] > 0 for row in details),
                overlap_ms=sum(row["choose_gc_ms"] for row in details),
                slowest=max(details, key=lambda row: row["validated_ms"]),
                post_solver_ms=quantile_ms([w["planner_ms"]-w["preview_ms"]-w["solver_ms"] for w in waves]))


def summarize_numeric_quote_split(waves):
    names = ("native", "eos", "joint", "other")
    values = {name: [] for name in (*names, "residual")}
    counts = Counter()
    for wave in waves:
        split = wave["numeric_quote_split"]
        ms = (split["native_ms"], *split["fallback_ms"])
        visits = (split["native_hits"], *split["fallback_counts"])
        if (len(ms) != len(names) or len(visits) != len(names) or any(t < 0 for t in ms)
                or any(n < 0 for n in visits) or sum(visits) != wave["n_actual"]
                or visits[0] != wave["numeric_menu_hits"] or sum(ms) > wave["preview_ms"]
                or wave.get("numeric_wave_fallback")):
            raise ValueError("quote timing does not reconcile with the measured batch")
        for name, t, n in zip(names, ms, visits, strict=True):
            values[name].append(t)
            counts[name] += n
        values["residual"].append(wave["preview_ms"]-sum(ms))
    return dict(waves=len(waves), requests=sum(counts.values()), visits=dict(counts),
                per_wave_ms={name: quantile_ms(t) for name, t in values.items()},
                summed_ms={name: sum(t) for name, t in values.items()})


def summarize_projection(path, waves, summary, env, mode):
    records = [wave["projection_profile"] for wave in waves]
    direct = mode == "direct_rows"
    prefix = mode != "full_visibility"
    if (env.get("reuse_projection_prefix") != prefix
            or env.get("direct_projection_rows", False) != direct
            or not env.get("reuse_request_menu") or not env.get("quote_usage")
            or any(record["quoted_requests"] != wave["n_actual"]
                   or not 0 <= record.get("direct_rows", 0) <= record["prefix_reused"] <= wave["n_actual"]
                   or (not prefix and record["prefix_reused"]) or (not direct and record.get("direct_rows", 0))
                   for record, wave in zip(records, waves, strict=True))
            or (prefix and not any(r["prefix_reused"] for r in records))
            or (direct and not any(r["direct_rows"] for r in records))):
        raise ValueError(f"{path}: projection configuration or row accounting changed")
    selected = [wave["phase_wall_ms"]["selected_grants"] for wave in waves]
    planner = [wave["planner_ms"] for wave in waves]
    return dict(
        projection=dict(reused_prefix=sum(r["prefix_reused"] for r in records),
                        direct_rows=sum(r.get("direct_rows", 0) for r in records),
                        quoted=sum(r["quoted_requests"] for r in records),
                        **{k: quantile_ms([x[k] for x in records]) for k in
                           ("vector_ms", "rows_and_quote_ms", "visibility_and_inputs_ms")},
                        planner_ms=quantile_ms(planner), selected_ms=quantile_ms(selected),
                        planner_plus_selected_ms=quantile_ms([p+s for p, s in zip(planner, selected, strict=True)])),
        scheduled_ledger_sha256=fingerprint([[w[k] for k in ("admitted", "prefill_group_q", "requests")]
                                             for w in waves]),
        inline_committed_tps=summary["committed_tps"],
        price_fallback=sum(w.get("price_fallback", False) for w in waves),
    )


def summarize_settlement(path, waves, summary, env, mode):
    fields = ("scores_ms", "controller_ms", "ledger_audit_ms", "bookkeeping_ms")
    records = [w["settlement_profile"] for w in waves]
    enabled = mode == "paid_prefix_visibility" or mode in DIRECT_TRANSPORT_ORDER or mode in PLAN_MODES
    direct = mode == "direct_transport" or mode in PLAN_MODES
    if (not all(env.get(k) for k in ("reuse_projection_prefix", "direct_projection_rows",
                                      "reuse_request_menu", "quote_usage", "host_edit_selection"))
            or env.get("reuse_paid_prefix") != enabled
            or env.get("direct_transport", False) != direct
            or any(("native_plan_and_prepare" in w["phase_wall_ms"]) == direct for w in waves)
            or any(r["paid_requests"] != w["n_actual"]
                   or not 0 <= r["paid_prefix_reused"] <= r["paid_requests"]
                   or any(r[k] < 0 for k in fields)
                   or sum(r[k] for k in fields) > w["phase_wall_ms"]["sample_and_commit"]
                   for r, w in zip(records, waves, strict=True))
            or bool(sum(r["paid_prefix_reused"] for r in records)) != enabled):
        raise ValueError(f"{path}: paid projection timing or request accounting changed")
    ledger_rows = sum(r.get("prefix_ledger_rows", 0) for r in records)
    if bool(ledger_rows) != (mode == "prefix_ledger"):
        raise ValueError(f"{path}: unexpected contiguous-prefix ledger coverage")
    return dict(
        settlement=dict(reused_prefix=sum(r["paid_prefix_reused"] for r in records),
                        paid=sum(r["paid_requests"] for r in records),
                        **({"prefix_ledger_rows": ledger_rows} if mode in LEDGER_PREFIX_ORDER else {}),
                        **{k: quantile_ms([r[k] for r in records]) for k in fields},
                        selected_ms=quantile_ms([w["phase_wall_ms"]["selected_grants"] for w in waves]),
                        reserve_ms=quantile_ms([w["phase_wall_ms"]["selection_and_reserve"] for w in waves]),
                        sample_and_commit_ms=quantile_ms([w["phase_wall_ms"]["sample_and_commit"] for w in waves])),
        decoder_prepare_ms=quantile_ms([
            sum(w["phase_wall_ms"].get(k, 0) for k in
                ("receipt_and_validation_plan", "native_plan_and_prepare", "worker_and_bind"))
            for w in waves
        ]),
        scheduled_ledger_sha256=fingerprint([[w[k] for k in ("admitted", "prefill_group_q", "requests")]
                                             for w in waves]),
        inline_committed_tps=summary["committed_tps"],
        price_fallback=sum(w.get("price_fallback", False) for w in waves),
    )


def summarize_plan_phases(path, waves, env, mode):
    fields = (("compiled_layout_ms",) if mode in COMPILED_LAYOUT_MODES
              else ("receipt_ms", "validate_ms", "read_maps_ms", "pack_ms", "visibility_check_ms"))
    records = [wave["decoder_plan_profile"] for wave in waves]
    paid_head = mode == "batch_planner" or mode in PLAN_PRICE_MODES
    if (env.get("reuse_read_prefix") != (mode != "validate_full_read")
            or env.get("batch_planner", False) != paid_head
            or not env.get("committed_prefix") or not env.get("setwise_slot_checks")
            or any(not w["n_actual"] <= r["groups"] <= 2*w["n_actual"]
                   or not 0 <= r["prefix_groups"] <= r["groups"]
                   or sum(r[k] for k in fields) > w["phase_wall_ms"]["receipt_and_validation_plan"]
                   or any(r[k] < 0 for k in fields)
                   for r, w in zip(records, waves, strict=True))):
        raise ValueError(f"{path}: planner phases or attention group accounting changed")
    paid_head_hits = [w.get("paid_head_hits", 0) for w in waves]
    compact_reads = [w.get("compact_state_reads", 0) for w in waves]
    if (bool(sum(paid_head_hits)) != paid_head
            or any(not 0 <= h <= w["n_actual"] for h, w in zip(paid_head_hits, waves, strict=True))):
        raise ValueError(f"{path}: retirement-state reuse coverage is inconsistent")
    expects_compact = mode in ("compact_state", "combined_plan", *SAMPLED_LOGIT_ORDER,
                               *PRIVATE_LAYOUT_ORDER, *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER,
                               *POST_PREWRITE_MODES)
    if ((not (env.get("native_live_quotes") or env.get("native_numeric_menus"))
         and bool(sum(compact_reads)) != expects_compact)
            or any(not 0 <= c <= w["n_actual"]-h
                   for c, h, w in zip(compact_reads, paid_head_hits, waves, strict=True))):
        raise ValueError(f"{path}: compact read coverage is inconsistent")
    if mode in COMBINED_PLAN_ORDER and env.get("reuse_slot_entries") != (mode == "combined_plan"):
        raise ValueError(f"{path}: combined planner arm did not match its descriptor setting")
    vocab_rows = {}
    if mode in (*SAMPLED_LOGIT_ORDER, *PRIVATE_LAYOUT_ORDER, *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER,
                *POST_PREWRITE_MODES):
        rows = [w["vocab_projection_rows"] for w in waves]
        compact_waves = sum(w["sampled_vocab_rows"] for w in waves)
        if (not env.get("reuse_slot_entries") or not env.get("compact_state")
                or bool(compact_waves) != (mode in ("sampled_vocab_rows", *PRIVATE_LAYOUT_ORDER, *BATCH_UPLOAD_ORDER,
                                                    *PREWRITE_HEAD_ORDER, *POST_PREWRITE_MODES))
                or any(not 0 < n <= w["actual_Q"] or (n < w["actual_Q"]) != w["sampled_vocab_rows"]
                       for n, w in zip(rows, waves, strict=True))):
            raise ValueError(f"{path}: sampled vocabulary projection did not match the plan")
        vocab_rows = dict(vocab_projection_rows=sum(rows), sampled_vocab_waves=compact_waves)
    prewrite_hits = [w.get("prewrite_head_reused", 0) for w in waves]
    expected_prewrite = mode in ("cached_prewrite_head", *POST_PREWRITE_MODES)
    if ((mode not in ("reused_joint_choice", *REUSED_PAYMENT_MODES) and bool(sum(prewrite_hits)) != expected_prewrite)
            or any(not 0 <= h <= w["n_actual"] for h, w in zip(prewrite_hits, waves, strict=True))):
        raise ValueError(f"{path}: expected revision-local head reuse only in the candidate arm")
    ownership = {}
    if mode in DEVICE_OWNERSHIP_ORDER:
        reads = [r["attention_read_rows"] for r in records]
        checks = [r["ownership_rows"] for r in records]
        if (any(not 0 < c <= a for c, a in zip(checks, reads, strict=True))
                or (sum(checks) < sum(reads)) != (mode == "fused_device_checks")):
            raise ValueError(f"{path}: ownership coverage does not match the device-check ablation")
        ownership = dict(ownership_rows=sum(checks), attention_read_rows=sum(reads))
    quote_hits = [w.get("native_quote_hits", 0) for w in waves]
    if mode in NATIVE_QUOTE_ORDER and (bool(sum(quote_hits)) != (mode == "native_quotes")
                                      or any(not 0 <= n <= h for n, h in zip(quote_hits, paid_head_hits, strict=True))):
        raise ValueError(f"{path}: native ordinary quote coverage is inconsistent")
    if env.get("native_live_quotes") and (not sum(quote_hits)
            or any(not 0 <= count <= wave["n_actual"] for count, wave in zip(quote_hits, waves, strict=True))):
        raise ValueError(f"{path}: live-head native quote coverage is inconsistent")
    numeric_hits = [w.get("numeric_menu_hits", 0) for w in waves]
    numeric_fallbacks = [w.get("numeric_wave_fallback", False) for w in waves]
    if env.get("native_numeric_menus") and (not sum(numeric_hits)
            or any(not 0 <= hit <= wave["n_actual"] or (fallback and hit)
                   for hit, fallback, wave in zip(numeric_hits, numeric_fallbacks, waves, strict=True))):
        raise ValueError(f"{path}: numeric menu coverage is inconsistent")
    ordinary_hits = [w.get("ordinary_choice_reused", 0) for w in waves]
    paid_reuse_modes = (*JOINT_CHOICE_ORDER, *REUSED_PAYMENT_MODES)
    if mode in (*ORDINARY_CHOICE_ORDER, *paid_reuse_modes) and (
            bool(sum(ordinary_hits)) != (mode == "reused_choice" or mode in paid_reuse_modes)
            or any(not 0 <= n <= sum(row["paid_phase"] == "ordinary" for row in w["requests"])
                   for n, w in zip(ordinary_hits, waves, strict=True))):
        raise ValueError(f"{path}: prepared choice must pay only an ordinary frozen call")
    terminal_hits = [w.get("terminal_quote_hits", 0) for w in waves]
    native_eos_hits = [w.get("numeric_eos_hits", 0) for w in waves]
    if (not env.get("numeric_eos_menu") and any(native_eos_hits)) or any(
            not 0 <= native <= min(terminal, all_native)
            for native, terminal, all_native in zip(native_eos_hits, terminal_hits, numeric_hits, strict=True)):
        raise ValueError(f"{path}: native EOS quote coverage is inconsistent")
    packed_head_hits = [w.get("packed_paid_head_hits", 0) for w in waves]
    if (bool(sum(packed_head_hits)) != bool(env.get("packed_paid_head"))
            or any(not 0 <= hits <= min(paid, native - terminal)
                   for hits, paid, native, terminal in zip(
                       packed_head_hits, paid_head_hits, numeric_hits, native_eos_hits, strict=True))):
        raise ValueError(f"{path}: packed paid-head coverage is inconsistent")
    if env.get("packed_paid_head") and any(
            not 0 <= w["packed_heads_published"] <= min(w["packed_heads_built"], w["n_actual"])
            for w in waves):
        raise ValueError(f"{path}: invalid packed paid-head settlement ledger")
    uses_terminal_counts = mode == "terminal_debt_counts" or mode in paid_reuse_modes
    if mode in (*TERMINAL_QUOTE_ORDER, *paid_reuse_modes) and (
            bool(sum(terminal_hits)) != uses_terminal_counts
            or (uses_terminal_counts and any(
                n != sum(row["paid_phase"] == "paid_eos" for row in w["requests"])
                for n, w in zip(terminal_hits, waves, strict=True)))):
        raise ValueError(f"{path}: terminal counts missed a mandatory EOS payment")
    joint_hits = [w.get("joint_choice_reused", 0) for w in waves]
    if mode in paid_reuse_modes and (env.get("reuse_ordinary_choice") is not True
                                      or env.get("terminal_debt_counts") is not True
                                      or bool(sum(joint_hits)) != (mode in ("reused_joint_choice", *REUSED_PAYMENT_MODES))
                                      or any(not 0 <= n <= sum(r["paid_phase"] == "dense_joint" for r in w["requests"])
                                             for n, w in zip(joint_hits, waves, strict=True))):
        raise ValueError(f"{path}: reuse spilled beyond a legal dense-joint payment")
    price_profile = {}
    if mode in UNIQUE_PRICE_ORDER or env.get("profile_numeric_price"):
        detail = [wave["native_price_profile"] for wave in waves]
        keys = ("packed_ms", "candidate_ms", "aggregate_ms", "rank_ms")
        if any(not 0 < d["scored_cells"] <= d["candidates"] <= 68
               or any(d[k] < 0 for k in keys) or sum(d[k] for k in keys) > w["solver_ms"]
               for d, w in zip(detail, waves, strict=True)):
            raise ValueError(f"{path}: inconsistent price-stage accounting")
        price_profile = dict(native_price_profile={
            **{k: quantile_ms([d[k] for d in detail]) for k in keys},
            **{k: sum(d[k] for d in detail) for k in ("candidates", "scored_cells")}})
    if mode in DECODER_MOE_ORDER and len(env.get("decoder_moe_table_sha256", "")) != 64:
        raise ValueError(f"{path}: missing decoder MoE table fingerprint")
    return dict(plan_phases=dict(
        groups=sum(r["groups"] for r in records), prefix_groups=sum(r["prefix_groups"] for r in records),
        paid_head_hits=sum(paid_head_hits),
        **({"native_quote_hits": sum(quote_hits)}
           if mode in NATIVE_QUOTE_ORDER or env.get("native_live_quotes") else {}),
        **({"numeric_menu_hits": sum(numeric_hits), "numeric_eos_hits": sum(native_eos_hits),
            "numeric_wave_fallbacks": sum(numeric_fallbacks)}
           if env.get("native_numeric_menus") else {}),
        **({"packed_paid_head_hits": sum(packed_head_hits),
            "packed_heads_built": sum(w["packed_heads_built"] for w in waves),
            "packed_heads_published": sum(w["packed_heads_published"] for w in waves)}
           if env.get("packed_paid_head") else {}),
        **({"planner_gc": summarize_planner_gc(waves)}
           if (env.get("native_live_quotes") or env.get("native_numeric_menus")) and all(
               all(k in wave for k in ("planner_offset_ms", "gc_events_ms", "budget_vector_ms"))
               for wave in waves) else {}),
        **({"ordinary_choice_reused": sum(ordinary_hits)} if mode in (*ORDINARY_CHOICE_ORDER, *paid_reuse_modes) else {}),
        **({"terminal_quote_hits": sum(terminal_hits)} if mode in (*TERMINAL_QUOTE_ORDER, *paid_reuse_modes) else {}),
        **({"joint_choice_reused": sum(joint_hits)} if mode in paid_reuse_modes else {}),
        **price_profile,
        **({"decoder_moe_table_sha256": env["decoder_moe_table_sha256"]} if mode in DECODER_MOE_ORDER else {}),
        **({"compact_state_reads": sum(compact_reads)}
           if mode in (*COMPACT_STATE_ORDER, *COMBINED_PLAN_ORDER, *SAMPLED_LOGIT_ORDER, *PRIVATE_LAYOUT_ORDER,
                       *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER, *POST_PREWRITE_MODES)
           else {}),
        **vocab_rows,
        **ownership,
        **({"prewrite_head_reused": sum(prewrite_hits)} if mode in (*PREWRITE_HEAD_ORDER, *POST_PREWRITE_MODES)
           else {}),
        **{k: quantile_ms([r[k] for r in records]) for k in fields},
        planner_ms=quantile_ms([w["planner_ms"] for w in waves]),
        planner_preview_ms=quantile_ms([w["preview_ms"] for w in waves]),
        planner_solver_ms=quantile_ms([w["solver_ms"] for w in waves]),
        **(dict(quote_ms=quantile_ms([w["quote_ms"] for w in waves]),
                menu_reuse={k: sum(w["menu_reuse"][k] for w in waves) for k in ("eligible", "hits")})
           if all("quote_ms" in w and "menu_reuse" in w for w in waves) else {}),
        **(dict(validated_budget_ms=quantile_ms([w["planner_ms"]+w["budget_vector_ms"] for w in waves]),
                budget_vector_ms=quantile_ms([w["budget_vector_ms"] for w in waves]))
           if all("budget_vector_ms" in w for w in waves) else {}),
        decoder_prepare_from_planning_ms=quantile_ms([
            w["planner_ms"] + sum(w["phase_wall_ms"][k] for k in
                ("selected_grants", "selection_and_reserve", "receipt_and_validation_plan", "worker_and_bind"))
            for w in waves
        ]),
        plan_total_ms=quantile_ms([w["phase_wall_ms"]["receipt_and_validation_plan"] for w in waves]),
        bind_ms=quantile_ms([w["phase_wall_ms"]["worker_and_bind"] for w in waves]),
    ))


def summarize(pair_paths, native_paths, *, pilot_paths=()):
    result = [read_window(path, "pilot") for path in pilot_paths]
    for path in pair_paths:
        receipt = load_json(path/"summary.json")
        order = tuple(receipt["order"])
        matching = order in (PREVIEW_ORDER, SAMPLE_ORDER, SOLVER_ORDER, RESIDENT_ORDER, PREFIX_ORDER,
                             LOGIT_ORDER, PREFILL_ORDER, REQUEST_METADATA_ORDER, HOST_EDIT_ORDER,
                             READ_OWNERSHIP_ORDER, QUOTE_MENU_ORDER, *STRICT_RUNTIME_PAIRS)
        if receipt["status"] != "complete" or (
                not matching and order not in (FIXED_ORDER, LIGHT_FIXED_ORDER, TIME_ORDER, HEAD_CLOSE_ORDER,
                                               SPAWN_ORDER, *PREFILL_WIDTH_ORDERS.values(), PRICE_ORDER,
                                               PREFILL_ATTN_ORDER, LIVE_PREFILL_ORDER)):
            raise ValueError(f"{path}: incomplete comparison")
        group = [read_window(path/f"{i}-{mode}", mode, i) for i, mode in enumerate(order, 1)]
        identity = {(r["cohort"], r["seed"], r["queue_sha256"], r["n"]) for r in group}
        fingerprints = defaultdict(set)
        for r in group:
            fingerprints[r["mode"]].add((r["transition_sha256"], r["completed_sha256"]))
        if (len(identity) != 1 or any(r["gen2"] for r in group)
                or any(len(seen) != 1 for seen in fingerprints.values())
                or (matching and len(set().union(*fingerprints.values())) != 1)):
            raise ValueError(f"{path}: comparison is not reproducible under the recorded protocol")
        result.extend(group)
        if order in (SAMPLE_ORDER, SOLVER_ORDER, RESIDENT_ORDER, PREFIX_ORDER, LOGIT_ORDER, PREFILL_ORDER,
                     REQUEST_METADATA_ORDER, HOST_EDIT_ORDER, READ_OWNERSHIP_ORDER, QUOTE_MENU_ORDER,
                     *STRICT_RUNTIME_PAIRS):
            sample_steps = {r["sample_steps_sha256"] for r in group}
            if len(sample_steps) != 1 or None in sample_steps:
                raise ValueError(f"{path}: frozen token updates or spawn observations changed")
        if order == LOGIT_ORDER and any(r["reduce_logit_extrema"] != (r["mode"] == "extrema_logits")
                                        or r["cuda_bf16_logit_check"] != "finite_and_nan_and_both_infinities"
                                        for r in group):
            raise ValueError(f"{path}: finiteness-check settings or the CUDA bf16 preflight are missing")
        if order == PREFILL_ORDER:
            work = {(r["prefill_Q"], r["prefill_F"], r["warmup_sample_steps_sha256"]) for r in group}
            if len(work) != 1 or any(r["prefill_kv_only"] != (r["mode"] == "prefill_kv_only") for r in group):
                raise ValueError(f"{path}: prefill ablation changed the prefill work or flags")
        if order in (REQUEST_METADATA_ORDER, HOST_EDIT_ORDER, READ_OWNERSHIP_ORDER, QUOTE_MENU_ORDER,
                     *STRICT_RUNTIME_PAIRS):
            hashes = {r["decoder_metadata_sha256"] for r in group}
            if len(hashes) != 1 or None in hashes:
                raise ValueError(f"{path}: full runtime metadata changed")
        if order in STRICT_RUNTIME_PAIRS:
            matches = {tuple(r[key] for key in ("row_target", "actual_Q", "prefill_Q", "gpu_uuid",
                       "warmup_sample_steps_sha256", "start_inventory_sha256", "prefill_bills_sha256",
                       "closing_timedb_sha256", "budget_solver")) for r in group}
            flag, candidate = STRICT_RUNTIME_PAIRS[order]
            if (len(matches) != 1 or any(r["active"] != [r["n"]]*2 or r[flag] != (r["mode"] == candidate)
                                         for r in group)):
                raise ValueError(f"{path}: runtime comparison changed startup, physical work or settings")
        if order in (PROJECTION_ORDER, PROJECTION_ROWS_ORDER, PAID_PREFIX_ORDER, DIRECT_TRANSPORT_ORDER) or (
                order[0] in PLAN_MODES):
            if len({r["scheduled_ledger_sha256"] for r in group}) != 1:
                raise ValueError(f"{path}: request revisions or grants changed")
        if order[0] in PLAN_MODES:
            exposure = {(r["plan_phases"]["groups"], r["plan_phases"]["prefix_groups"]) for r in group}
            if len(exposure) != 1 or not group[0]["plan_phases"]["prefix_groups"]:
                raise ValueError(f"{path}: committed-prefix group exposure changed or was empty")
        if order == PREFILL_ATTN_ORDER:
            alternate = {r["prefill_attention"] for r in group if r["mode"] == "prefill_alternate"}
            settings = {tuple(r[key] for key in ("row_target", "prefill_width", "gpu_uuid", "budget_solver",
                                                "closing_timedb_sha256")) for r in group}
            same_arm = defaultdict(set)
            for r in group:
                same_arm[r["mode"]].add(tuple(r[k] for k in ("sample_steps_sha256", "warmup_sample_steps_sha256",
                                                            "decoder_metadata_sha256")))
            if (len(alternate) != 1 or not alternate <= {"flashinfer_fa2", "sgl_fa3"} or len(settings) != 1
                    or any(len(values) != 1 or None in next(iter(values)) for values in same_arm.values())
                    or any(r["active"] != [r["n"]]*2 or r["decoder_attention"] != "flashinfer_fa2"
                           or not r["prefill_kv_only"] or (r["mode"] == "prefill_triton"
                               and r["prefill_attention"] != "sglang_triton") for r in group)):
                raise ValueError(f"{path}: prefill attention comparison changed routing or repeatability")
        if order == REQUEST_METADATA_ORDER:
            if any(r["reuse_ordered_visibility"] != (r["mode"] == "ordered_visibility")
                   or r["index_trace_groups"] != (r["mode"] == "indexed_group_trace")
                   or r["share_joint_reads"] != (r["mode"] == "shared_joint_reads") for r in group):
                raise ValueError(f"{path}: runtime metadata or comparison settings changed")
        if order == HOST_EDIT_ORDER:
            if any(r["host_edit_selection"] != (r["mode"] == "host_scalar_edits")
                   or r["frozen_sampling"] != "batched" for r in group):
                raise ValueError(f"{path}: host edits comparison changed its sampler or mode")
        if order == READ_OWNERSHIP_ORDER:
            if (len({r["host_edit_selection"] for r in group}) != 1
                    or any(r["reuse_read_ownership"] != (r["mode"] == "shared_read_ownership") for r in group)):
                raise ValueError(f"{path}: ownership comparison changed its sampler or mode")
        if order == QUOTE_MENU_ORDER:
            if (any(r["shared_quote_menu"] != (r["mode"] == "shared_menu")
                    or not r["quote_audit"] or r["quote_audit"]["states"] != WARMUP*r["n"]
                    or not 0 < r["quote_ms"] <= r["preview_ms"] for r in group)
                    or len({fingerprint(r["quote_audit"]) for r in group}) != 1):
                raise ValueError(f"{path}: shared quote menu audit or timing differs from the protocol")
        if order == PRICE_ORDER:
            starts = {(r["warmup_sample_steps_sha256"], r["start_inventory_sha256"], r["closing_timedb_sha256"])
                      for r in group}
            settings = {tuple(r[k] for k in ("row_target", "gpu_uuid", "host_edit_selection", "reuse_read_ownership"))
                        for r in group}
            audits = {fingerprint([{k: v for k, v in audit.items() if k not in ("exact_ms", "price_ms")}
                                   for audit in r["price_audits"]]) for r in group}
            if (len(starts) != 1 or None in next(iter(starts)) or len(settings) != 1 or len(audits) != 1
                    or any(not r["shared_quote_menu"] or r["active"] != [r["n"]]*2
                           or len(r["price_audits"]) != WARMUP
                           or r["budget_solver"] != ("price" if r["mode"] == "resource_price" else "dp")
                           or r["observed_solvers"] != [r["budget_solver"]] for r in group)):
                raise ValueError(f"{path}: price comparison changed common startup, audit, or solver settings")
        if order in PREFILL_WIDTH_ORDERS.values():
            if any(not r["prefill_kv_only"] or r["prefill_width"] != int(r["mode"].split("_")[-1])
                   or max(r["max_initial_prefill_group_q"] or 0, r["max_prefill_group_q"] or 0) > r["max_prefill_q"]
                   for r in group):
                raise ValueError(f"{path}: invalid shared prefill route or group size")
            paths = {(r["transition_sha256"], r["sample_steps_sha256"], r["completed_sha256"],
                      r["warmup_sample_steps_sha256"]) for r in group}
            exact = len(paths) == 1 and all(value is not None for value in next(iter(paths)))
            if exact and len({(r["prefill_Q"], r["actual_Q"], r["closing_timedb_sha256"], r["max_prefill_q"])
                              for r in group}) != 1:
                raise ValueError(f"{path}: exact prefill-width pairing changed measured work")
            if any(r.get("prefill_profile") for r in group):
                settings = {(r["row_target"], r["budget_solver"], r.get("setwise_slot_checks", False), r["gpu_uuid"],
                             r["closing_timedb_sha256"], r["max_prefill_q"]) for r in group}
                repeated = defaultdict(set)
                for r in group:
                    repeated[r["mode"]].add((r["sample_steps_sha256"], r["warmup_sample_steps_sha256"],
                                             r["decoder_metadata_sha256"]))
                if (not all(r.get("prefill_profile") for r in group) or len(settings) != 1
                        or any(len(v) != 1 or None in next(iter(v)) for v in repeated.values())):
                    raise ValueError(f"{path}: profiled width comparison changed settings or repeatability")
            for r in group:
                r["prefill_width_trajectory_exact"] = exact
        if order == LIVE_PREFILL_ORDER:
            shared = {(r["startup_schedule_sha256"], r["warmup_sample_steps_sha256"], r["start_inventory_sha256"],
                       r["gpu_uuid"], r["row_target"], r["closing_timedb_sha256"], r["prefill_width"],
                       r["budget_solver"], r["shared_quote_menu"], r["host_edit_selection"],
                       r.get("setwise_slot_checks", False)) for r in group}
            same_arm = defaultdict(set)
            for r in group:
                same_arm[r["mode"]].add((r["sample_steps_sha256"], r["decoder_metadata_sha256"], r["mixed_F"]))
            if (len(shared) != 1 or any(r["warmup_sample_steps_sha256"] is None
                                        or r["start_inventory_sha256"] is None for r in group)
                    or any(r["mixed_prefill"] != (r["mode"] == "delayed_mixed") for r in group)
                    or any(len(v) != 1 or None in next(iter(v)) for v in same_arm.values())):
                raise ValueError(f"{path}: live prefills did not reproduce common startup and same-arm decisions")
        if order == HEAD_CLOSE_ORDER:
            starts = {(r["warmup_sample_steps_sha256"], r["start_inventory_sha256"],
                       r["closing_timedb_sha256"]) for r in group}
            if (len(starts) != 1 or None in next(iter(starts))
                    or any(r["head_close_bonus"] != (r["mode"] == "reward_head_close") for r in group)):
                raise ValueError(f"{path}: the settlement comparison needs the declared bonus and shared warmup")
        if order == SPAWN_ORDER:
            starts = {(r["warmup_sample_steps_sha256"], r["start_inventory_sha256"],
                       r["closing_timedb_sha256"]) for r in group}
            shared = {(r["row_target"], r["prefill_kv_only"], r["reduce_logit_extrema"], r["gpu_uuid"])
                      for r in group}
            if (len(starts) != 1 or None in next(iter(starts)) or len(shared) != 1
                    or any(r["row_target"] is not None and r["legal_row_floor_range"] is None for r in group)
                    or any(r["delay_early_spawn"] != (r["mode"] == "delay_early_spawn") for r in group)
                    or any(r["early_spawn_taken"] for r in group if r["delay_early_spawn"])):
                raise ValueError(f"{path}: invalid early-spawn ablation settings or warmup")
        if order == TIME_ORDER:
            starts = {(r["warmup_sample_steps_sha256"], r["start_inventory_sha256"],
                       r["warmup_closing_timedb_sha256"]) for r in group}
            tables = {(r["mode"], r["closing_timedb_sha256"]) for r in group}
            if (len(starts) != 1 or None in next(iter(starts))
                    or len(tables) != 2
                    or len({r["closing_timedb_sha256"] for r in group}) != 2
                    or any(r["closing_timedb_sha256"] is None for r in group)
                    or ("prior_time", group[0]["warmup_closing_timedb_sha256"]) not in tables):
                raise ValueError(f"{path}: table comparison needs two declared tables and identical warmup states")
    for path in native_paths:
        native = read_window(path, "native")
        matches = {row["cohort"] for row in result
                   if all(native[k] == row[k] for k in ("seed", "queue_sha256", "n"))}
        if len(matches) != 1 or (native["cohort"] is not None and native["cohort"] not in matches):
            raise ValueError(f"{path}: Native queue and concurrency have no match")
        native["cohort"] = matches.pop()
        result.append(native)
    return result


def _score_registered_cases(quality, prompt_order, admitted, tokenizer, tasks, score_cache, steady_windows, score):
    declared = [i for i, _ in prompt_order]
    rows = quality["requests"]
    final_wave = WARMUP+MEASURED+quality["followup"].get("decoder_F", 0)
    if set(declared) != tasks.keys() or len(declared) != 90 or len(rows) != 90:
        raise ValueError("quality receipt must cover exactly 90 registered questions")
    admissions = quality.get("fifo_admissions")
    admission_waves = {}
    if admissions is None:
        refs = {rid: i for (rid, _), i in zip(admitted[:90], declared, strict=True)}
    else:
        expected = [(f"fifo-{offset:04d}-task-{index:03d}", length)
                    for offset, (index, length) in enumerate(prompt_order)]
        waves = [wave for _, _, wave in admissions]
        if (not 0 < len(admitted) < 90
                or [(rid, length) for rid, length, _ in admissions] != expected
                or [(rid, length) for rid, length, wave in admissions if wave == 0] != [
                    tuple(entry) for entry in admitted]
                or any(type(wave) is not int or not 0 <= wave <= final_wave for wave in waves)
                or waves != sorted(waves)):
            raise ValueError("quality admissions differ from the first cycle of the registered FIFO")
        refs = {rid: index for (rid, _), index in zip(expected, declared, strict=True)}
        admission_waves = {rid: wave for rid, _, wave in admissions}
    if {r["rid"]: r["index"] for r in rows} != refs:
        raise ValueError("quality receipt must cover the first FIFO request for every registered question")
    case_results = {}
    eos = tokenizer.eos_token_id
    for r in rows:
        ids, index = r["output_ids"], r["index"]
        completed_wave = r["after_round"]+WARMUP+1
        first_wave = max(admission_waves.get(r["rid"], 0), 1)
        if (not 0 < len(ids) <= CAP or r["decoder_Q"] <= 0
                or not 0 < r["decoder_F"] <= completed_wave-first_wave+1
                or completed_wave > final_wave):
            raise ValueError("invalid prompt completion")
        valid_stop = (r["reason"] == "eos" and ids[-1] == eos and ids.count(eos) == 1) or (
            r["reason"] == "max_new_tokens" and len(ids) == CAP and eos not in ids)
        if not valid_stop:
            raise ValueError("quality entry did not reach EOS or the exact cap")
        text = tokenizer.decode(ids, skip_special_tokens=True)
        key = index, text
        if key not in score_cache:
            scored = score(text, tasks[index])
            score_cache[key] = bool(scored["correct"]), bool(scored.get("timeout"))
        correct, timeout = score_cache[key]
        case_results[index] = dict(correct=correct, timeout=timeout, reason=r["reason"], decoder_F=r["decoder_F"],
                                   decoder_Q=r["decoder_Q"], completed_wave=completed_wave,
                                   output_tokens=len(ids), output_sha256=fingerprint(ids))
    completed = max(row["completed_wave"] for row in case_results.values())
    declared_complete = quality.get("quality_completed_at_wave")
    if declared_complete is not None and declared_complete != completed:
        raise ValueError("registered 90th completion does not match the declared cutoff")
    if ((steady_windows > 1 and declared_complete is None)
            or final_wave != max(WARMUP+MEASURED*steady_windows, completed)):
        raise ValueError("followup did not end at the completion of the registered cohort")
    return tuple(refs.items()), case_results, completed, final_wave


def _quality_groups(tasks, a, b, control, candidate):
    groups = []
    for dataset in ("mbpp", "mmlu", "all"):
        indices = [i for i, item in tasks.items() if dataset == "all" or item["dataset"] == dataset]
        groups.append(dict(dataset=dataset, n=len(indices),
                           same_ids=sum(a[i]["output_sha256"] == b[i]["output_sha256"] for i in indices),
                           **{f"correct_{control}": sum(a[i]["correct"] for i in indices),
                              f"correct_{candidate}": sum(b[i]["correct"] for i in indices),
                              f"wins_{candidate}": sum(b[i]["correct"] and not a[i]["correct"] for i in indices),
                              f"losses_{candidate}": sum(a[i]["correct"] and not b[i]["correct"] for i in indices),
                              f"timeouts_{control}": sum(a[i]["timeout"] for i in indices),
                              f"timeouts_{candidate}": sum(b[i]["timeout"] for i in indices)}))
    return groups


def score_registered_quality(root, baseline, corpus, checkpoint, *, comparison="prefill"):
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.evaluation.response_extension import load_tasks

    current = load_json(root/"summary.json")
    prior = load_json(baseline/"summary.json")
    if (current["status"] != "complete" or prior["status"] != "complete"
            or current["n_target"] != prior["n_target"]):
        raise ValueError("find complete quality and short-window comparisons at the same concurrency")
    if comparison == "row-cap":
        targets = current["row_targets"]
        if (not current.get("complete_first_cycle") or len(targets) != 2 or targets[0] is not None
                or targets[1] is None or targets[1] not in prior["row_targets"][1:-1]):
            raise ValueError("row quality needs the uncapped control and one measured target")
        measured = read_row_sweep((baseline,))
        cap_index = prior["row_targets"].index(targets[1])
        arms = (("uncapped", "1-quncapped", measured[-1]),
                ("capped", f"2-q{targets[1]}", measured[cap_index]))
        suffixes = ("uncapped", "capped")
    else:
        if comparison == "price":
            quality_order, performance_order, suffixes = PRICE_ORDER[:2], PRICE_ORDER, ("dp", "price")
        elif comparison == "live-prefill":
            quality_order, performance_order, suffixes = LIVE_PREFILL_ORDER[:2], LIVE_PREFILL_ORDER, ("split", "mixed")
        elif comparison == "decoder-moe":
            quality_order, performance_order, suffixes = DECODER_MOE_ORDER[:2], DECODER_MOE_ORDER, ("default", "tuned")
        else:
            performance_order = tuple(prior["order"])
            if performance_order not in PREFILL_WIDTH_ORDERS.values():
                raise ValueError("find a registered prefill-width performance ABBA")
            quality_order = performance_order[:2]
            suffixes = tuple(mode.rsplit("_", 1)[1] for mode in quality_order)
        actual_order = tuple(current["order"])
        allowed_orders = (quality_order, quality_order[::-1]) if comparison == "decoder-moe" else (quality_order,)
        if actual_order not in allowed_orders or tuple(prior["order"]) != performance_order:
            raise ValueError("find the two quality arms and the matching performance ABBA")
        arms = tuple((mode, f"{actual_order.index(mode)+1}-{mode}", read_window(baseline/f"{base_pos}-{mode}", mode, base_pos))
                     for mode, base_pos in zip(quality_order, (4, 3), strict=True))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    checkpoint_key = fingerprint(load_json(checkpoint/"config.json"))
    corpus_key = sha256(corpus.read_bytes()).hexdigest()
    tasks = load_tasks(corpus, "extension90")
    result, outcomes, identities = [], {}, set()
    score_cache = {}
    keys = ("cohort", "n", "seed", "queue_sha256", "gpu_uuid", "closing_timedb_sha256", "frozen_sampling",
            "bounded_dp_rows", "committed_prefix", "reduce_logit_extrema", "prefill_kv_only", "prefill_width",
            "row_target")
    if comparison in ("price", "prefill", "live-prefill", "decoder-moe"):
        keys += ("budget_solver", "shared_quote_menu", "reuse_read_ownership", "host_edit_selection")
    if comparison == "live-prefill":
        keys += ("startup_schedule_sha256", "mixed_prefill")
    for label, dirname, base in arms:
        pos = int(dirname.split("-", 1)[0])
        path = root/dirname
        window = read_window(path, base["mode"], pos)
        summary = load_json(path/"summary.json")
        env = load_json(path/"environment.json")
        raw = (path/"quality.json").read_bytes()
        quality = json.loads(raw)
        if (any(window[k] != base[k] for k in keys)
                or (comparison in ("prefill", "live-prefill")
                    and window.get("setwise_slot_checks") != base.get("setwise_slot_checks"))
                or (comparison == "decoder-moe" and (
                    env.get("tuned_decoder_moe") != base["tuned_decoder_moe"]
                    or window["plan_phases"]["decoder_moe_table_sha256"] != base["plan_phases"]["decoder_moe_table_sha256"]
                    or any(env.get(k) is not True for k in
                           ("reuse_ordinary_choice", "reuse_joint_choice", "terminal_debt_counts", "setwise_slot_checks"))))
                or window["cohort"] != "extension90"
                or env["corpus_sha256"] != corpus_key or env["checkpoint_config_sha256"] != checkpoint_key
                or env["cap"] != CAP or not window["prefill_kv_only"]
                or (comparison != "live-prefill" and window["active"] != [window["n"]]*2)):
            raise ValueError("quality environment differs from the registered prompt or performance arm")
        refs, case_results, score_complete, final_wave = _score_registered_cases(
            quality, env["prompt_order"], summary["initial_prefill"]["admitted"], tokenizer, tasks, score_cache,
            current.get("steady_windows", 1), scoring.score)
        rows = quality["requests"]
        identities.add(refs)
        outcomes[label] = case_results
        replay_fields = ("M2T", "committed", "actual_Q", "prefill_Q", "prefill_F", "warmup_sample_steps_sha256",
                         "sample_steps_sha256", "transition_sha256", "completed_sha256")
        if comparison == "live-prefill":
            replay_fields += ("mixed_F", "mixed_prefill_q", "physical_F")
        differing = [k for k in replay_fields if window[k] != base[k]]
        # GC is restored after the full followup in this run. Its cost must
        # not be charged to the initial 32 timed waves.
        window["after_followup_gc_ms"] = window.pop("post_gc_ms")
        window.pop("committed_tps")
        result.append(dict(window=window, baseline_rounds_sha256=base["rounds_sha256"],
                           differing_short_window_fields=differing, full_result_sha256=sha256(raw).hexdigest(),
                           quality_completed_at_wave=score_complete, stopped_at_wave=final_wave,
                           quality_completed_ms_after_first_window=quality.get("quality_completed_ms_after_first_window"),
                           followup=quality["followup"], followup_ms=quality["followup_ms"],
                           remaining_at_window_end=quality.get("remaining_at_window_end"),
                           stops=dict(Counter(row["reason"] for row in rows)),
                           total_decoder_F=sum(row["decoder_F"] for row in rows),
                           total_decoder_Q=sum(row["decoder_Q"] for row in rows)))
    if len(identities) != 1:
        raise ValueError("scored tickets differ between configurations")
    a, b = (outcomes[label] for label, _, _ in arms)
    return dict(cohort="extension90", corpus_sha256=corpus_key, scoring="registered shared scorer",
                scorer_sha256=sha256(Path(scoring.__file__).read_bytes()).hexdigest(),
                tokenizer_sha256=sha256((checkpoint/"tokenizer.json").read_bytes()).hexdigest(),
                runs=result, groups=_quality_groups(tasks, a, b, *suffixes), cases=outcomes)


def score_isolated_paid_head_quality(control, candidate, corpus, checkpoint, *, option="packed_paid_head"):
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.evaluation.response_extension import load_tasks

    if option not in ("packed_paid_head", "compact_decoder_audit", "unique_prompt_ownership", "tuned_prefill_moe"):
        raise ValueError("unknown isolated runtime comparison")
    mode = "tuned_decoder_moe"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    checkpoint_key = fingerprint(load_json(checkpoint/"config.json"))
    corpus_key = sha256(corpus.read_bytes()).hexdigest()
    tasks = load_tasks(corpus, "extension90")
    results, outcomes, identities, ledgers = [], {}, set(), set()
    score_cache = {}
    for label, root in (("control", control), ("candidate", candidate)):
        meta = load_json(root/"summary.json")
        if (meta.get("status") != "complete" or meta.get("order") != [mode]
                or meta.get("decoder_moe_arm") != mode or not meta.get("complete_first_cycle")
                or meta.get("steady_windows", 0) < 2):
            raise ValueError("runtime quality requires completed isolated tuned runs")
        path = root/f"1-{mode}"
        window = read_window(path, mode, 1)
        summary = load_json(path/"summary.json")
        env = load_json(path/"environment.json")
        if (window["cohort"] != "extension90" or env["corpus_sha256"] != corpus_key
                or env["checkpoint_config_sha256"] != checkpoint_key or env["cap"] != CAP
                or window["active"] != [window["n"]]*2 or not window["prefill_kv_only"]
                or not all(env.get(k) for k in ("bracket_price", "native_budget_validator", "batched_quote"))
                or bool(env.get(option)) != (label == "candidate")):
            raise ValueError("quality environment differs from the registered runtime comparison")
        if option != "packed_paid_head" and not env.get("packed_paid_head"):
            raise ValueError("the serving comparison requires the same packed paid-head planner")
        if option in ("unique_prompt_ownership", "tuned_prefill_moe") and not env.get("profile_prefill"):
            raise ValueError("the prompt comparison requires standalone prefill timings")
        raw = (path/"quality.json").read_bytes()
        quality = json.loads(raw)
        refs, cases, completed, final_wave = _score_registered_cases(
            quality, env["prompt_order"], summary["initial_prefill"]["admitted"], tokenizer, tasks, score_cache,
            meta["steady_windows"], scoring.score)
        blocks = summary["steady_windows"]
        steady = _summarize_steady_blocks(blocks, window["n"], meta["steady_windows"])
        if steady["underfilled"] or any(w["fallback_rounds"] for w in blocks):
            raise ValueError("quality steady interval underfilled or fell back")
        if option == "compact_decoder_audit":
            expected_detailed = MEASURED if label == "candidate" else steady["decoder_F"]
            if sum(b["detailed_decoder_waves"] for b in blocks) != expected_detailed:
                raise ValueError("compact audit lost first-window receipts or kept follow-up receipts")
        identities.add((refs, window["gpu_uuid"], window["n"], window["seed"], window["queue_sha256"],
                        window["row_target"], window["closing_timedb_sha256"],
                        window["plan_phases"]["decoder_moe_table_sha256"],
                        env["trace_retention"], meta["steady_windows"],
                        bool(env.get("compact_decoder_audit")) if option != "compact_decoder_audit" else None,
                        bool(env.get("unique_prompt_ownership")) if option != "unique_prompt_ownership" else None))
        ledgers.add(tuple(window[k] for k in ("scheduled_ledger_sha256", "decoder_metadata_sha256",
                                             "warmup_sample_steps_sha256", "sample_steps_sha256", "completed_sha256"))
                    + tuple(tuple(b[k] for k in ("actual_Q", "M2T", "committed", "prefill_Q", "prefill_F"))
                            for b in blocks))
        outcomes[label] = cases
        results.append(dict(arm=label, time_window=steady, raw_result_sha256=sha256(raw).hexdigest(),
                            gpu_uuid=window["gpu_uuid"], seed=window["seed"], queue_sha256=window["queue_sha256"],
                            quality_completed_at_wave=completed, stopped_at_wave=final_wave,
                            total_decoder_F=sum(case["decoder_F"] for case in cases.values()),
                            total_decoder_Q=sum(case["decoder_Q"] for case in cases.values()),
                            stops=dict(Counter(case["reason"] for case in cases.values())),
                            **({"steady_blocks": blocks,
                                "first_window_planning_ms": window["plan_phases"]["validated_budget_ms"]}
                               if option != "packed_paid_head" else {})))
    if len(identities) != 1:
        raise ValueError("runtime quality comparison changed the registered inputs")
    if len(ledgers) != 1 and option != "tuned_prefill_moe":
        raise ValueError("runtime quality comparison changed the short physical ledger")
    return dict(cohort="extension90", corpus_sha256=corpus_key,
                scorer_sha256=sha256(Path(scoring.__file__).read_bytes()).hexdigest(),
                tokenizer_sha256=sha256((checkpoint/"tokenizer.json").read_bytes()).hexdigest(), runs=results,
                time_model_sha256=_matching_first_window_time_model(control, candidate,
                                                                   require_match=option != "tuned_prefill_moe"),
                cases=outcomes,
                **({"matched_physical_ledger": len(ledgers) == 1} if option == "tuned_prefill_moe" else {}),
                groups=_quality_groups(tasks, outcomes["control"], outcomes["candidate"], "control", "candidate"))


def _summarize_steady_blocks(blocks, n, expected):
    count_keys = ("committed", "M2T", "actual_Q", "request_rounds", "underfilled")
    if (len(blocks) != expected or [b["first_round"] for b in blocks] != list(range(0, expected*MEASURED, MEASURED))
            or any(b["decoder_F"] != MEASURED or b["wall_ms"] <= 0 or not 0 < b["request_rounds"] <= n*MEASURED
                   or bool(b["underfilled"]) != (b["request_rounds"] < n*MEASURED) for b in blocks)):
        raise ValueError("incomplete steady blocks or incorrect batch accounting")
    wall_ms = sum(b["wall_ms"] for b in blocks)
    totals = {k: sum(b[k] for b in blocks) for k in count_keys}
    return dict(decoder_F=expected*MEASURED, wall_ms=wall_ms,
                committed_tps=1000*totals["committed"]/wall_ms,
                tpf=totals["M2T"]/(expected*MEASURED), **totals)


def _read_steady_optimus(optimus, expected, target):
    baseline = load_json(optimus/"summary.json")
    opt_blocks = baseline["steady_windows"]
    opt_rows = (optimus/"rounds.jsonl").read_bytes()
    opt_waves = [json.loads(line) for line in opt_rows.splitlines()]
    if (baseline["status"] != "complete" or baseline["physical_decoder_F"] != expected*MEASURED
            or [w["round"] for w in opt_waves] != list(range(1, 1+expected*MEASURED))
            or any(w["decoder_F"] != 1 for w in opt_waves) or target != baseline["n_target"]):
        raise ValueError("Optimus ran a different continuous window")
    for block in opt_blocks:
        rows = opt_waves[block["first_round"]:block["first_round"]+MEASURED]
        expected_counts = dict(committed=sum(w["committed"] for w in rows), M2T=sum(w["m2t"] for w in rows),
                               actual_Q=sum(w["actual_q"] for w in rows), request_rounds=sum(w["actual_n"] for w in rows),
                               underfilled=sum(w["actual_n"] < target for w in rows))
        if any(block[k] != val for k, val in expected_counts.items()):
            raise ValueError("Optimus steady blocks differ from the physical wave ledger")
    opt = _summarize_steady_blocks(opt_blocks, target, expected)
    if not isclose(opt["wall_ms"], baseline["wall_ms"], abs_tol=.05):
        raise ValueError("Optimus blocks do not sum to continuous wall clock")
    opt_card = (optimus.parent/"gpu.uuid").read_text().strip().removeprefix("GPU-")
    return baseline, opt_card, dict(**opt, blocks=opt_blocks, rounds_sha256=sha256(opt_rows).hexdigest(),
                                   artifacts_sha256=baseline["artifacts_sha256"])


def read_steady_moe(root, optimus):
    current = load_json(root/"summary.json")
    expected = current["steady_windows"]
    order = tuple(current["order"])
    if (current["status"] != "complete" or expected < 2
            or order not in (DECODER_MOE_ORDER[:2], DECODER_MOE_ORDER[:2][::-1])):
        raise ValueError("expected the two completed steady MoE arms")
    target = current["n_target"]
    baseline, opt_card, opt = _read_steady_optimus(optimus, expected, target)
    results = []
    for pos, mode in enumerate(order, 1):
        path = root/f"{pos}-{mode}"
        window = read_window(path, mode, pos)
        env = load_json(path/"environment.json")
        summary = load_json(path/"summary.json")
        blocks = summary["steady_windows"]
        observed = _summarize_steady_blocks(blocks, target, expected)
        if (any(window[k] != baseline[k] for k in ("cohort", "seed", "queue_sha256"))
                or window["gpu_uuid"].removeprefix("GPU-") != opt_card or env["cap"] != baseline["cap"]
                or env["gc_mode"] != "normal"
                or any(blocks[0][k] != window[k] for k in ("M2T", "committed", "actual_Q", "wall_ms"))
                or not all("inline_gc_ms" in b and "gen2" in b for b in blocks)):
            raise ValueError("steady SGLang run does not match the comparison receipt")
        results.append(dict(
            mode=mode, position=pos, blocks=blocks, **observed,
            initial_prefill_ms=window["initial_prefill_ms"], final_cleanup_gc_ms=window["post_gc_ms"],
            tuning_table_sha256=window["plan_phases"]["decoder_moe_table_sha256"],
            fallback_rounds=sum(b["fallback_rounds"] for b in blocks),
            inline_gc_ms=sum(b["inline_gc_ms"] for b in blocks), gen2=sum(b["gen2"] for b in blocks)))
    if len({r["tuning_table_sha256"] for r in results}) != 1:
        raise ValueError("MoE arms do not name the same tuning table")
    return dict(
        n=target, seed=baseline["seed"], cohort=baseline["cohort"], queue_sha256=baseline["queue_sha256"],
        gpu_uuid=opt_card, scope="fixed contiguous decoder waves after warmup, including inline GC and refill",
        optimus=opt, sglang=results)


def _summarize_row_target_abba(runs, tasks, scored):
    if len(runs) != 4:
        raise ValueError("ABBA requires four chronological arms")
    a, b, b_prime, a_prime = (run["target_Q"] for run in runs)
    if a is None or b is None or a == b or a != a_prime or b != b_prime:
        raise ValueError("expected two distinct row targets in ABBA order")
    if any(run["underfilled"] or run["fallback_rounds"] for run in runs):
        raise ValueError("ABBA interval underfilled or fell back")

    block_counts = ("actual_Q", "M2T", "committed", "completed", "prefill_Q", "prefill_F")
    detail_keys = ("transition_sha256", "decoder_metadata_sha256", "sample_steps_sha256",
                   "warmup_sample_steps_sha256")
    timing_keys = ("wall_ms", "forward_cuda_ms", "standalone_prefill_wall_ms", "prefill_forward_cuda_ms",
                   "decoder_bind_ms", "decoder_layout_ms", "decoder_sample_commit_ms",
                   "decoder_bookkeeping_ms", "decoder_ledger_audit_ms", "budget_total_ms")
    repeats = []
    for i, j in ((0, 3), (1, 2)):
        first, second = runs[i], runs[j]
        repeats.append(dict(
            target_Q=first["target_Q"], arms=[i + 1, j + 1],
            same_first_window_fingerprints={
                key: (first["first_window"][key] is not None
                      and first["first_window"][key] == second["first_window"][key])
                for key in detail_keys
            },
            same_steady_block_counts={
                key: [block[key] for block in first["blocks"]] == [block[key] for block in second["blocks"]]
                for key in block_counts
            },
            same_quality_receipts=first["cases_sha256"] == second["cases_sha256"],
            committed_tps=[first["committed_tps"], second["committed_tps"]],
            timing_ms_per_wave={
                key: [sum(block[key] for block in run["blocks"]) / run["decoder_F"] for run in (first, second)]
                for key in timing_keys
            },
            quality=_quality_groups(tasks, scored[i], scored[j], "first", "repeat"),
        ))
    return dict(order=[a, b, b, a], repeats=repeats, comparisons=[
        dict(arms=[i + 1, j + 1], quality=_quality_groups(tasks, scored[i], scored[j], "a", "b"))
        for i, j in ((0, 1), (3, 2))
    ])


def read_steady_row_targets(windows, optimus, corpus, checkpoint, *, abba=False, stage_bias=False,
                            solver_comparison=False, timing_variant=None):
    if not windows or (abba and (optimus is not None or len(windows) != 4)):
        raise ValueError("ABBA requires four standalone arms")
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.evaluation.response_extension import load_tasks

    mode = "tuned_decoder_moe"
    first = load_json(windows[0]/"summary.json")
    n, expected = first["n_target"], first["steady_windows"]
    if optimus is None:
        if abba and expected != 2:
            raise ValueError("the registered ABBA measures two continuous 32-wave windows")
        first_path = windows[0]/f"1-{mode}"
        baseline = load_json(first_path/"environment.json")
        gpu = read_window(first_path, mode, 1)["gpu_uuid"].removeprefix("GPU-")
    else:
        baseline, gpu, opt = _read_steady_optimus(optimus, expected, n)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    tasks, score_cache = load_tasks(corpus, "extension90"), {}
    corpus_sha = sha256(corpus.read_bytes()).hexdigest()
    checkpoint_key = fingerprint(load_json(checkpoint/"config.json"))
    common, references, results, scored = set(), set(), [], []
    for root in windows:
        meta = load_json(root/"summary.json")
        if (meta["status"] != "complete" or meta["order"] != [mode] or meta["n_target"] != n
                or meta["steady_windows"] != expected or not meta["complete_first_cycle"] or expected < 2):
            raise ValueError(f"{root}: expected complete registered quality and continuous windows")
        path = root/f"1-{mode}"
        env, summary = load_json(path/"environment.json"), load_json(path/"summary.json")
        window = read_window(path, mode, 1)
        if (window["gpu_uuid"].removeprefix("GPU-") != gpu or window["row_target"] is None
                or any(env[k] != baseline[k] for k in ("cohort", "seed", "queue_sha256", "cap"))
                or env["cohort"] != "extension90" or env["cap"] != CAP or env["corpus_sha256"] != corpus_sha
                or env["checkpoint_config_sha256"] != checkpoint_key
                or (not solver_comparison and env["budget_solver"] != "price")
                or not all(env.get(k) for k in ("tuned_prefill_moe", "unique_prompt_ownership", "compact_decoder_audit"))):
            raise ValueError(f"{path}: budget scan changed the cohort, hardware, or tuned runtime")
        variant_keys = {"row_target", "stage_bias"} if stage_bias else {"row_target"}
        if solver_comparison:
            variant_keys.add("budget_solver")
        if timing_variant:
            variant_keys.add(timing_variant)
        common.add(fingerprint({k: v for k, v in env.items() if k not in variant_keys}))
        blocks = summary["steady_windows"]
        stats = _summarize_steady_blocks(blocks, n, expected)
        if any(blocks[0][k] != window[k] for k in ("wall_ms", "M2T", "committed", "actual_Q")):
            raise ValueError(f"{path}: first block does not match the physical ledger")
        quality_raw = (path/"quality.json").read_bytes()
        refs, cases, complete, final = _score_registered_cases(
            json.loads(quality_raw), env["prompt_order"], summary["initial_prefill"]["admitted"],
            tokenizer, tasks, score_cache, expected, scoring.score)
        references.add(refs)
        scored.append(cases)
        first_window_keys = (
            "active", "physical_q_range", "legal_row_floor_range", "row_target_hits", "row_target_overruns",
            "max_target_overrun", "closing_error_pct", "inventory", "mud_offers", "rounds_sha256",
            "transition_sha256", "decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256",
        )
        results.append(dict(
            source=str(root.parent.name), target_Q=window["row_target"], blocks=blocks, **stats,
            fallback_rounds=sum(b["fallback_rounds"] for b in blocks),
            first_window={k: window[k] for k in first_window_keys},
            first_window_planning_ms=window["plan_phases"]["validated_budget_ms"],
            quality_completed_at_wave=complete, stopped_at_wave=final, quality_source_sha256=sha256(quality_raw).hexdigest(),
            cases_sha256=fingerprint(cases), stops=dict(Counter(case["reason"] for case in cases.values())),
            quality_total_Q=sum(case["decoder_Q"] for case in cases.values()),
            quality_total_F=sum(case["decoder_F"] for case in cases.values())))
    if len(common) != 1 or len(references) != 1:
        raise ValueError("row targets do not share the same registered runtime and prompts")
    for result, cases in zip(results, scored, strict=True):
        result["quality_vs_first"] = _quality_groups(tasks, scored[0], cases, "first", "current")
    result = dict(n=n, gpu_uuid=gpu, seed=baseline["seed"], cohort=baseline["cohort"],
                  queue_sha256=baseline["queue_sha256"], corpus_sha256=corpus_sha,
                  config_sha256=common.pop(), scorer_sha256=sha256(Path(scoring.__file__).read_bytes()).hexdigest(),
                  sglang=results)
    if abba:
        result["abba"] = _summarize_row_target_abba(results, tasks, scored)
    elif optimus is not None:
        result["optimus"] = opt
    return result


def read_prefill_attention_windows(roots, corpus, checkpoint):
    """Score a prefill-only route change without claiming trajectory parity."""
    backends = ("sglang_triton", "sgl_fa3", "flashinfer_fa2")
    if len(roots) != len(backends):
        raise ValueError("prefill comparison requires Triton, FA3, and FA2 in that order")
    for root, backend in zip(roots, backends, strict=True):
        if (root.parents[1] / "exit").read_text().strip() != "0":
            raise ValueError(f"{root}: run or holder recovery did not finish")
        env = load_json(root / "1-tuned_decoder_moe/environment.json")
        if (env.get("prefill_attention") != backend or env.get("decoder_attention") != "flashinfer_fa2"
                or env.get("prefill_width") != 32 or env.get("prefill_kv_only") is not True):
            raise ValueError(f"{root}: unexpected prefill or decoder route")
    result = read_steady_row_targets(roots, None, corpus, checkpoint, timing_variant="prefill_attention")
    arms = result["sglang"]
    if (result["n"] != 128 or result["seed"] != 20261204
            or any(arm["decoder_F"] != 2 * MEASURED or arm["underfilled"] or arm["fallback_rounds"]
                   or arm["target_Q"] != 1150 for arm in arms)):
        raise ValueError("prefill comparison must keep the registered 128-request workload")
    reference = arms[0]
    keys = ("actual_Q", "prefill_Q", "prefill_F", "M2T", "committed", "request_rounds", "completed")
    fingerprints = ("decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256")
    for backend, arm in zip(backends, arms, strict=True):
        if any(w.get("split_prefix_waves") != MEASURED or not w.get("ownership_checked_rows")
               or w["numeric_fallback_rounds"] for w in arm["blocks"]):
            raise ValueError("prefill comparison did not exercise the frozen decoder fast paths")
        arm["prefill_backend"] = backend
        arm["same_work_vs_triton"] = all(x[k] == y[k] for x, y in zip(
            arm["blocks"], reference["blocks"], strict=True) for k in keys)
        arm["same_fingerprints_vs_triton"] = all(arm["first_window"][k]
            and arm["first_window"][k] == reference["first_window"][k] for k in fingerprints)
    return result


def _read_steady_arms(arms, *, allow_different_budgets=False):
    entries = []
    common, ledger = set(), set()
    mode = "tuned_decoder_moe"
    for root, uses_freeze, retention in arms:
        meta = load_json(root/"summary.json")
        if (meta["status"] != "complete" or meta["order"] != [mode]
                or meta["decoder_moe_arm"] != mode or meta["complete_first_cycle"] or meta["steady_windows"] < 2):
            raise ValueError("comparison requires isolated tuned decoder arms")
        path = root/f"1-{mode}"
        env = load_json(path/"environment.json")
        boundary = load_json(path/"gc_boundary.json")
        window = read_window(path, mode, 1)
        summary = load_json(path/"summary.json")
        blocks = summary["steady_windows"]
        trace = summary.get("trace_retention")
        stats = _summarize_steady_blocks(blocks, meta["n_target"], meta["steady_windows"])
        if (env["gc_mode"] != "normal" or env["freeze_startup_gc"] != uses_freeze
                or env.get("trace_retention", "full") != (retention or "full")
                or bool(boundary.get("startup_frozen_objects")) != uses_freeze
                or (uses_freeze and boundary["startup_frozen_objects"] <= boundary["upstream_frozen_objects"])
                or any(block["underfilled"] or block["fallback_rounds"] for block in blocks)
                or not 0 <= boundary["pre_window_gc_ms"] + boundary["post_window_gc_ms"] + stats["wall_ms"]
                <= boundary["arm_elapsed_through_final_gc_ms"]):
            raise ValueError("GC arm lacks full concurrency, normal collection or lifecycle timing")
        if retention is not None:
            if (trace is None or trace["mode"] != retention
                    or any((b["historical_events_retained"] > 0) != (retention == "full") for b in blocks)
                    or any((trace[k] > 0) != (retention == "packed") for k in ("pack_ms", "unpack_ms", "packed_bytes"))):
                raise ValueError(f"{retention}: trace retention counters do not match the requested arm")
        common.add(tuple(window[k] for k in ("seed", "cohort", "queue_sha256", "gpu_uuid", "row_target", "n"))
                   + (meta["steady_windows"], env["decoder_moe_table_sha256"], env["closing_timedb_sha256"]))
        ledger.add(tuple(window[k] for k in ("scheduled_ledger_sha256", "decoder_metadata_sha256",
                                             "warmup_sample_steps_sha256", "sample_steps_sha256",
                                             "completed_sha256"))
                   + tuple(tuple(b[k] for k in ("committed", "M2T", "actual_Q", "request_rounds",
                                                "prefill_Q", "prefill_F", "completed")) for b in blocks))
        entry = dict(
            frozen=uses_freeze, blocks=blocks, **stats,
            queue_sha256=window["queue_sha256"], seed=window["seed"], gpu_uuid=window["gpu_uuid"],
            n=window["n"], initial_prefill_ms=window["initial_prefill_ms"], gc_boundary=boundary,
            native_first_window_rounds_sha256=window["rounds_sha256"],
            gen2=sum(b["gen2"] for b in blocks), gen2_gc_ms=sum(b["gen2_gc_ms"] for b in blocks),
            inline_gc_ms=sum(b["inline_gc_ms"] for b in blocks))
        if retention is not None:
            entry["trace_retention"] = trace
            entry["first_window_budget_ms"] = window["plan_phases"]["validated_budget_ms"]
            entry["native_live_quotes"] = bool(env.get("native_live_quotes"))
            entry["first_window_native_quote_hits"] = window["plan_phases"].get("native_quote_hits", 0)
            if "planner_gc" in window["plan_phases"]:
                entry["first_window_planner_gc"] = window["plan_phases"]["planner_gc"]
            if env.get("native_numeric_menus"):
                entry["native_numeric_menus"] = True
                entry["numeric_menu_columns"] = bool(env.get("numeric_menu_columns"))
                entry["numeric_joint_menu"] = bool(env.get("numeric_joint_menu"))
                entry["numeric_eos_menu"] = bool(env.get("numeric_eos_menu"))
                if env.get("batched_quote"):
                    entry["batched_quote"] = True
                if env.get("bracket_price"):
                    entry["bracket_price"] = True
                if env.get("native_budget_validator"):
                    entry["native_budget_validator"] = True
                if env.get("packed_paid_head"):
                    entry["packed_paid_head"] = True
                    for key in ("packed_paid_head_hits", "packed_heads_built", "packed_heads_published"):
                        entry[f"first_window_{key}"] = window["plan_phases"][key]
                entry["first_window_numeric_menu_hits"] = window["plan_phases"]["numeric_menu_hits"]
                entry["first_window_numeric_eos_hits"] = window["plan_phases"]["numeric_eos_hits"]
                entry["first_window_numeric_fallbacks"] = window["plan_phases"]["numeric_wave_fallbacks"]
        entries.append(entry)
    if len(common) != 1 or (len(ledger) != 1 and not allow_different_budgets):
        raise ValueError("GC comparison changed inputs or physical work")
    return entries


def read_steady_gc(control, frozen):
    return dict(scope="two isolated tuned decoder arms with normal GC and fixed contiguous waves",
                runs=_read_steady_arms(((control, False, None), (frozen, True, None))))


def read_steady_retention(full, events, packed):
    return dict(scope="three tuned decoder arms with startup objects frozen and normal runtime GC",
                runs=_read_steady_arms(((full, True, "full"), (events, True, "events"), (packed, True, "packed"))))


def read_steady_native_quotes(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    if entries[0]["native_live_quotes"] or not (entries[1]["native_live_quotes"]
                                                and entries[1]["first_window_native_quote_hits"] > 0):
        raise ValueError("expected control and live-head native cache comparison")
    return dict(scope="fixed contiguous tuned decoder waves with one native quote change", runs=entries)


def read_steady_numeric_menus(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    if not (entries[0]["native_live_quotes"] and entries[0]["first_window_native_quote_hits"] > 0
            and entries[1].get("native_numeric_menus") and not entries[1]["native_live_quotes"]):
        raise ValueError("expected live-head cache and packed numeric menu arms")
    return dict(scope="fixed contiguous tuned decoder waves with native numeric menus", runs=entries)


def _matching_first_window_time_model(control, candidate, *, require_match=True):
    keys = ("coverage", "predicted_iter", "legal_row_floor", "price_fallback", "fallback_reason")
    timings = []
    for root in (control, candidate):
        source = root/"1-tuned_decoder_moe"/"rounds.jsonl"
        timings.append(fingerprint([[wave.get(k) for k in keys]
                                    for wave in map(json.loads, source.read_bytes().splitlines())]))
    if not require_match:
        return dict(zip(("control", "candidate"), timings, strict=True))
    if timings[0] != timings[1]:
        raise ValueError("numeric menu comparison changed first-window TimeDB decisions")
    return timings[0]


def read_steady_numeric_columns(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    if (not all(entry.get("native_numeric_menus") and not entry["native_live_quotes"]
                and not entry["numeric_joint_menu"] and not entry["numeric_eos_menu"] for entry in entries)
            or [entry["numeric_menu_columns"] for entry in entries] != [False, True]):
        raise ValueError("expected numeric menus with tuple state and reusable state columns")
    compare_counts = ("first_window_numeric_menu_hits", "first_window_numeric_fallbacks")
    if any(entries[0][key] != entries[1][key] for key in compare_counts):
        raise ValueError("numeric state reuse changed first-window quote coverage")
    return dict(scope="fixed contiguous tuned decoder waves with reusable state and winning columns",
                time_model_sha256=_matching_first_window_time_model(control, candidate), runs=entries)


def read_steady_numeric_joint(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    if (not all(entry.get("numeric_menu_columns") and not entry["native_live_quotes"]
                and not entry["numeric_eos_menu"] for entry in entries)
            or [entry["numeric_joint_menu"] for entry in entries] != [False, True]
            or entries[1]["first_window_numeric_menu_hits"] <= entries[0]["first_window_numeric_menu_hits"]):
        raise ValueError("expected numeric column arms with increased native joint coverage in the candidate")
    if any(b.get("numeric_fallback_rounds", 0) for entry in entries for b in entry["blocks"]):
        raise ValueError("numeric joint comparison has whole-wave fallbacks")
    return dict(scope="fixed contiguous tuned decoder waves with joint menus packed from native counts",
                time_model_sha256=_matching_first_window_time_model(control, candidate), runs=entries)


def read_steady_numeric_eos(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    base, eos = entries
    added = eos["first_window_numeric_menu_hits"] - base["first_window_numeric_menu_hits"]
    if (not all(e.get("numeric_menu_columns") and e["numeric_joint_menu"] for e in entries)
            or [e["numeric_eos_menu"] for e in entries] != [False, True]
            or not 0 < added == eos["first_window_numeric_eos_hits"]):
        raise ValueError("expected numeric column arms differing only in native EOS coverage")
    if any(b.get("numeric_fallback_rounds", 0) for e in entries for b in e["blocks"]):
        raise ValueError("numeric EOS comparison has whole-wave fallbacks")
    return dict(scope="fixed contiguous tuned decoder waves with native EOS payment menus",
                time_model_sha256=_matching_first_window_time_model(control, candidate), runs=entries)


def read_steady_batched_quote(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    if (not all(e.get("numeric_menu_columns") and e["numeric_joint_menu"] and e["numeric_eos_menu"] for e in entries)
            or [e.get("batched_quote", False) for e in entries] != [False, True]):
        raise ValueError("expected only the candidate to use the batched quote workspace")
    for field in ("first_window_numeric_menu_hits", "first_window_numeric_eos_hits"):
        if entries[0][field] != entries[1][field]:
            raise ValueError("batched quote changed first-window native coverage")
    if any(b.get("numeric_fallback_rounds", 0) for e in entries for b in e["blocks"]):
        raise ValueError("batched quote comparison has whole-wave fallbacks")
    return dict(scope="fixed contiguous tuned decoder waves with live batched quotes and reusable price workspace",
                time_model_sha256=_matching_first_window_time_model(control, candidate), runs=entries)


def read_steady_bracket_price(control, candidate):
    arms = ((control, True, "full"), (candidate, True, "full"))
    entries = _read_steady_arms(arms, allow_different_budgets=True)
    if (not all(e.get("batched_quote") and e["numeric_joint_menu"] and e["numeric_eos_menu"] for e in entries)
            or [e.get("bracket_price", False) for e in entries] != [False, True]
            or any(e.get("native_budget_validator") for e in entries)):
        raise ValueError("expected identical batched planners with bracket probes only in the candidate")
    try:
        _read_steady_arms(arms)
    except ValueError as exc:
        if str(exc) != "GC comparison changed inputs or physical work":
            raise
        matched = False
    else:
        matched = True
    return dict(scope="fixed contiguous tuned decoder waves with sparse price probes",
                matched_physical_ledger=matched, runs=entries)


def read_steady_budget_validator(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    if (not all(e.get("batched_quote") and e.get("bracket_price") for e in entries)
            or [e.get("native_budget_validator", False) for e in entries] != [False, True]):
        raise ValueError("expected the same bracket price planner with native grant validation in the candidate")
    return dict(scope="fixed contiguous tuned decoder waves with native ordered budget validation",
                time_model_sha256=_matching_first_window_time_model(control, candidate), runs=entries)


def read_steady_paid_head(control, candidate):
    entries = _read_steady_arms(((control, True, "full"), (candidate, True, "full")))
    common = ("native_budget_validator", "bracket_price", "first_window_numeric_menu_hits",
              "first_window_numeric_eos_hits", "first_window_numeric_fallbacks")
    if ([e.get("packed_paid_head", False) for e in entries] != [False, True]
            or any(entries[0].get(key) != entries[1].get(key) for key in common)
            or entries[1]["first_window_packed_paid_head_hits"] == 0
            or not all(e.get("batched_quote") and e.get("numeric_eos_menu") for e in entries)):
        raise ValueError("expected the same price planner with a hit on the fused paid-head path")
    return dict(scope="fixed contiguous tuned decoder waves with packed paid heads",
                time_model_sha256=_matching_first_window_time_model(control, candidate), runs=entries)


def read_optimus(paths):
    output = []
    for path in paths:
        summary = load_json(path/"summary.json")
        raw = (path/"rounds.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if (summary["status"] != "complete" or summary["physical_decoder_F"] != MEASURED
                or [row["round"] for row in rows] != list(range(1, MEASURED+1))):
            raise ValueError(f"{path}: incomplete Optimus window")
        for row in rows:
            if (row["decoder_F"] != 1 or row["actual_n"] != len(row["request_ids"])
                    or len(set(row["request_ids"])) != row["actual_n"]
                    or not 1 <= row["chunk"] <= B or not 0 <= row["m2t"] <= row["actual_q"]):
                raise ValueError(f"{path}: Optimus physical decoder ledger does not reconcile")
        if (any(summary[k] != sum(r[k] for r in rows) for k in ("m2t", "actual_q", "committed"))
                or summary["chunks"] != dict(Counter(str(row["chunk"]) for row in rows))
                or summary["actual_n_hist"] != dict(Counter(str(row["actual_n"]) for row in rows))):
            raise ValueError(f"{path}: Optimus summary differs from wave ledger")
        profile = summary.get("forward_profile")
        if profile is not None and (
                not isclose(profile["decoder_ms"], sum(r["forward_profile_ms"] for r in rows))
                or profile["prefill_count"] != summary["prefill_batches"]):
            raise ValueError(f"{path}: Optimus forward profile differs from its physical ledger")
        record = dict(summary, source="/".join(path.parts[-2:]),
                      gpu_uuid=(path.parent/"gpu.uuid").read_text().strip(),
                      rounds_sha256=sha256(raw).hexdigest())
        if summary.get("admission_trace"):
            record["admission"] = read_optimus_admission(path/"admission.jsonl", summary["n_target"])
        output.append(record)
    return output


def read_row_sweep(paths):
    windows = []
    for path in paths:
        receipt = load_json(path/"summary.json")
        targets = receipt["row_targets"]
        if receipt["status"] != "complete" or targets[0] is not None or targets[-1] is not None:
            raise ValueError(f"{path}: incomplete Q sweep or missing uncapped controls")
        group = [read_window(path/f"{i}-q{target if target is not None else 'uncapped'}", "dynamic_rows", i)
                 for i, target in enumerate(targets, 1)]
        n = receipt["n_target"]
        starts = {(r["gpu_uuid"], r["queue_sha256"], r["warmup_sample_steps_sha256"],
                   r["start_inventory_sha256"]) for r in group}
        if (len(starts) != 1
                or group[0]["warmup_sample_steps_sha256"] is None
                or [r["row_target"] for r in group] != targets
                or any(r["active"] != [n, n] or r["gen2"] for r in group)
                or group[0]["transition_sha256"] != group[-1]["transition_sha256"]
                or group[0]["completed_sha256"] != group[-1]["completed_sha256"]):
            raise ValueError(f"{path}: Q sweep changed warmup state or uncapped controls")
        windows.extend(group)
    return windows


def read_optimus_admission(path, cap, measured=MEASURED):
    raw = path.read_bytes()
    events = [json.loads(line) for line in raw.splitlines()]
    if not events or any(not 0 <= e["completed_decoder_waves"] < WARMUP+measured for e in events):
        raise ValueError(f"{path}: invalid Optimus admission trace")
    result = {"sha256": sha256(raw).hexdigest(), "events_total": len(events)}
    for name, events in (
        ("warmup", [e for e in events if e["completed_decoder_waves"] < WARMUP]),
        ("measured", [e for e in events if e["completed_decoder_waves"] >= WARMUP]),
    ):
        if not events:
            raise ValueError(f"{path}: missing {name} admission events")
        prefill = [e for e in events if e["prefill"]]
        decode = [e for e in events if not e["prefill"]]
        pages = {e["before"]["total_pages"] for e in events}
        if len(pages) != 1:
            raise ValueError(f"{path}: GPU page pool changed during {name}")
        remaining = [cap-e["before"]["ready"]-e["before"]["running"] for e in prefill]
        eligible = [(e, min(room, e["before"]["waiting"])) for e, room in zip(prefill, remaining, strict=True)
                    if room > 0 and e["before"]["waiting"] > 0]
        result[name] = dict(
            prefill_calls=len(prefill), decode_calls=len(decode),
            prefill_requests=sum(e["selected"] for e in prefill),
            prefill_rows=sum(e["selected_prefill_rows"] for e in prefill),
            max_prefill_rows=max((e["selected_prefill_rows"] for e in prefill), default=0),
            prefill_with_no_admission_slot=sum(room <= 0 for room in remaining),
            eligible_prefill_calls=len(eligible),
            eligible_prefill_shortfall=sum(e["selected"] < count for e, count in eligible),
            decode_with_waiting=sum(e["before"]["waiting"] > 0 for e in decode),
            underfilled_decode_with_waiting=sum(e["selected"] < cap and e["before"]["waiting"] > 0 for e in decode),
            underfilled_decode_with_inflight=sum(e["selected"] < cap and e["before"]["running"] > 0 for e in decode),
            decode_clients_median=median(e["clients"] for e in decode) if decode else None,
            decode_queue_median=median(e["before"]["waiting"] for e in decode) if decode else None,
            decode_inflight_median=median(e["before"]["running"] for e in decode) if decode else None,
            min_free_pages=min(e[stage]["free_pages"] for e in events for stage in ("before", "after")),
            total_pages=pages.pop(),
        )
    return result


def plot(records, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cohorts = {"frozen90": "Original 90", "extension90": "Independent 90"}
    palette = {"native": "#556275", "fixed": "#ae5818", "dynamic": "#007b70"}
    labels = {"native": "Transformers Native", "fixed": "SGLang fixed B", "dynamic": "SGLang dynamic"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True, layout="constrained")
    for (cohort, title), ax in zip(cohorts.items(), axes, strict=True):
        for mode, color in palette.items():
            by_n = defaultdict(list)
            for row in records:
                if row["cohort"] == cohort and row["mode"] == mode:
                    by_n[row["n"]].append(row)
            points = []
            for n, rows in sorted(by_n.items()):
                rates = [1000*r["committed"]/(r["wall_ms"]+r["post_gc_ms"]) for r in rows]
                points.append((n, rates[-1]))
                ax.scatter([n]*len(rows), rates,
                           color=color, alpha=.45, s=23)
            if points:
                ax.plot(*zip(*points), "o-", color=color, label=labels[mode])
        ax.set(title=title, xlabel="Target concurrent requests", xticks=(32, 64), ylim=(0, None))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Committed output tokens / second")
    axes[0].legend(loc="best", frameon=False)
    fig.suptitle("Late ABBA pair connected. Earlier windows shown as faint points.", fontsize=11)
    fig.savefig(out/"committed-throughput.png", dpi=170)
    plt.close(fig)

    groups = defaultdict(Counter)
    for row in records:
        if row["mode"] == "dynamic":
            for stage, offer, count in row["mud_offers"]:
                groups[row["cohort"], row["n"]][stage, offer] += count
    fig, grid = plt.subplots(len(cohorts), 2, figsize=(10.4, 6.5), layout="constrained")
    for axes, (cohort, title) in zip(grid, cohorts.items(), strict=True):
        for ax, n in zip(axes, (32, 64), strict=True):
            count = groups[cohort, n]
            totals = [sum(count[stage, o] for o in OFFERS) for stage in STAGES]
            colors = ("#d7eafa", "#91c8ed", "#4499cd", "#166586", "#164057")
            left = [0.] * len(STAGES)
            for offer, color in zip(OFFERS, colors, strict=True):
                parts = [100*count[stage, offer]/denom if denom else 0. for stage, denom in zip(STAGES, totals)]
                ax.barh(range(len(STAGES)), parts, left=left, color=color, label=f"Q{offer}")
                left = [a+b for a, b in zip(left, parts)]
            ax.set(title=f"{title}, n={n}", xlabel="Share of requests in MUD stage (%)",
                   xlim=(0, 100), yticks=range(len(STAGES)))
            ax.set_yticklabels([f"{stage}  ({count:,})" for stage, count in zip(STAGES, totals)])
            ax.invert_yaxis()
    grid[0][0].legend(ncol=5, bbox_to_anchor=(0, 1.30), loc="upper left", frameon=False)
    fig.savefig(out/"mud-budget-distribution.png", dpi=170)
    plt.close(fig)


def plot_row_sweep(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = sorted({r["n"] for r in data["ours"]})
    benchmarks = {r["n_target"]: r for r in data["optimus"]}
    fig, axes = plt.subplots(len(counts), 2, squeeze=False, figsize=(10.2, 3.45*len(counts)),
                             layout="constrained")
    batch_labels = data.get("batch_labels", {})
    for n, panels in zip(counts, axes, strict=True):
        runs = [r for r in data["ours"] if r["n"] == n]
        sweep = sorted((r for r in runs if r["row_target"] is not None), key=lambda r: r["actual_Q"])
        reference = benchmarks[n]
        for ax, key, label in zip(panels, ("tpf", "committed_tps"),
                                  ("TPF (MASK → token / forward)", "Delivered throughput (token/s)"), strict=True):
            def point(row):
                return row["actual_Q"]/row["decoder_F"], row[key]

            x, y = zip(*(point(r) for r in sweep), strict=True)
            ax.plot(x, y, marker="o", color="#076d70",
                    label="SGLang dynamic, Q targets")
            for r in runs:
                if r["row_target"] is None:
                    ax.scatter(*point(r), marker="D", s=38, c="#9a5120",
                               label="SGLang uncapped" if r["position"] == 1 else None, zorder=3)
            ax.scatter(reference["actual_q"]/reference["physical_decoder_F"], reference[key], marker="s",
                       s=55, color="#5a547f", label=data.get("reference_label", "Optimus IBS + T2T"), zorder=4)
            ax.set(xlabel="Actual total Q rows / forward", ylabel=label,
                   title=batch_labels.get(str(n), f"Batch {n}"), ylim=(0, None))
            ax.grid(True, alpha=.19)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(out, dpi=175)
    plt.close(fig)


def plot_steady_row_targets(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batches = sorted(data["batches"], key=lambda b: b["n"])
    fig, grid = plt.subplots(len(batches), 3, squeeze=False,
                             figsize=(12.5, 3.15 * len(batches)), layout="constrained")
    for batch, axes in zip(batches, grid, strict=True):
        grouped = defaultdict(list)
        for run in batch["sglang"]:
            grouped[run["target_Q"]].append(run)
        baseline = batch.get("optimus")
        for ax, measure, label in zip(
            axes,
            (lambda r: r["wall_ms"] / r["decoder_F"], lambda r: r["tpf"], lambda r: r["committed_tps"]),
            ("Wall (ms / wave)", "TPF (M2T / wave)", "Delivered token/s"),
            strict=True,
        ):
            points = []
            for target, runs in sorted(grouped.items()):
                x = [r["actual_Q"] / r["decoder_F"] for r in runs]
                y = [measure(r) for r in runs]
                point = median(x), median(y)
                points.append(point)
                ax.scatter(x, y, facecolors="white", edgecolors="#067875", zorder=3)
                ax.annotate(f"cap {target:,}", point, xytext=(0, 8),
                            textcoords="offset points", ha="center", fontsize=7)
            ax.plot(*zip(*points), color="#067875", linewidth=1.2, label="SGLang target medians")
            if baseline is not None:
                ax.axhline(measure(baseline), color="#a44a18", linestyle="--", linewidth=1,
                           label="Optimus IBS + T2T")
                ax.scatter(baseline["actual_Q"] / baseline["decoder_F"], measure(baseline),
                           color="#a44a18", marker="D", s=23, zorder=3)
            ax.set(title=f"Batch {batch['n']}", xlabel="Actual Q / decoder wave", ylabel=label)
            ax.grid(alpha=.18)
            ax.margins(x=.13, y=.22)
    handles, labels = grid[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncols=2)
    fig.savefig(out, dpi=165)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("summarize")
    extract.add_argument("pairs", type=Path, nargs="+")
    extract.add_argument("--native", type=Path, nargs="*", default=())
    boundary = commands.add_parser("pilot")
    boundary.add_argument("windows", type=Path, nargs="+")
    boundary.add_argument("--native", type=Path, nargs="*", default=())
    optimus = commands.add_parser("optimus")
    optimus.add_argument("windows", type=Path, nargs="+")
    optimus_recheck = commands.add_parser("optimus-recheck")
    optimus_recheck.add_argument("lanes", type=Path, nargs="+")
    optimus_recheck.add_argument("--abba-summary", type=Path, required=True)
    near = commands.add_parser("near-optimus")
    near.add_argument("window", type=Path)
    near.add_argument("optimus_lane", type=Path)
    near.add_argument("--corpus", type=Path, required=True)
    near.add_argument("--checkpoint", type=Path, required=True)
    equal = commands.add_parser("equal-q-optimus")
    equal.add_argument("root", type=Path)
    equal.add_argument("run_id")
    equal.add_argument("--corpus", type=Path, required=True)
    equal.add_argument("--checkpoint", type=Path, required=True)
    async_prefill = commands.add_parser("async-prefill")
    async_prefill.add_argument("lanes", type=Path, nargs=2)
    async_prefill.add_argument("--corpus", type=Path, required=True)
    async_prefill.add_argument("--checkpoint", type=Path, required=True)
    runtime_switch = commands.add_parser("runtime-switch")
    runtime_switch.add_argument("lanes", type=Path, nargs=2)
    runtime_switch.add_argument("--switch", required=True,
                                choices=("host_fa2_metadata", "packed_decoder_readback", "host_kv_leases"))
    runtime_switch.add_argument("--corpus", type=Path, required=True)
    runtime_switch.add_argument("--checkpoint", type=Path, required=True)
    reclaim = commands.add_parser("reclaim-probe")
    reclaim.add_argument("windows", type=Path, nargs=2)
    reclaim.add_argument("--control", type=Path, required=True)
    reclaim.add_argument("--corpus", type=Path, required=True)
    reclaim.add_argument("--checkpoint", type=Path, required=True)
    stages = commands.add_parser("stage-bias")
    stages.add_argument("lanes", type=Path, nargs=2)
    stage_design = stages.add_mutually_exclusive_group()
    stage_design.add_argument("--tight", action="store_true", help="score the registered two-arm 3,072-row test")
    stage_design.add_argument("--factorial", action="store_true", help="score the four-arm strict 3,072-row test")
    stages.add_argument("--corpus", type=Path, required=True)
    stages.add_argument("--checkpoint", type=Path, required=True)
    solvers = commands.add_parser("solver-comparison")
    solvers.add_argument("lanes", type=Path, nargs=2)
    solvers.add_argument("--corpus", type=Path, required=True)
    solvers.add_argument("--checkpoint", type=Path, required=True)
    shadow = commands.add_parser("solver-shadow")
    shadow.add_argument("lanes", type=Path, nargs=2)
    shadow.add_argument("--reference", type=Path, required=True)
    shadow.add_argument("--corpus", type=Path, required=True)
    shadow.add_argument("--checkpoint", type=Path, required=True)
    sweep = commands.add_parser("row-sweep")
    sweep.add_argument("windows", type=Path, nargs="+")
    row_targets = commands.add_parser("row-targets")
    row_targets.add_argument("windows", type=Path, nargs="+")
    comparison = row_targets.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--optimus", type=Path)
    comparison.add_argument("--abba", action="store_true")
    comparison.add_argument("--prefill-attention", action="store_true",
                            help="audit Triton, FA3 and FA2 KV-only prefill routes in that order")
    row_targets.add_argument("--corpus", type=Path, required=True)
    row_targets.add_argument("--checkpoint", type=Path, required=True)
    row_targets_plot = commands.add_parser("row-targets-plot")
    row_targets_plot.add_argument("summary", type=Path)
    row_targets_plot.add_argument("--out", type=Path, required=True)
    render = commands.add_parser("plot")
    render.add_argument("summary", type=Path)
    render.add_argument("--out", type=Path, required=True)
    q_render = commands.add_parser("row-sweep-plot")
    q_render.add_argument("summary", type=Path)
    q_render.add_argument("--out", type=Path, required=True)
    for comparison in ("prefill-quality", "row-cap-quality", "price-quality", "live-prefill-quality", "decoder-moe-quality"):
        quality = commands.add_parser(comparison)
        for name in ("current", "baseline", "corpus", "checkpoint"):
            quality.add_argument(name, type=Path)
    paid_quality = commands.add_parser("paid-head-quality")
    for name in ("control", "candidate", "corpus", "checkpoint"):
        paid_quality.add_argument(name, type=Path)
    audit_quality = commands.add_parser("compact-decoder-audit-quality")
    for name in ("control", "candidate", "corpus", "checkpoint"):
        audit_quality.add_argument(name, type=Path)
    prompt_quality = commands.add_parser("unique-prompt-ownership-quality")
    for name in ("control", "candidate", "corpus", "checkpoint"):
        prompt_quality.add_argument(name, type=Path)
    prompt_moe_quality = commands.add_parser("tuned-prefill-moe-quality")
    for name in ("control", "candidate", "corpus", "checkpoint"):
        prompt_moe_quality.add_argument(name, type=Path)
    steady = commands.add_parser("steady-moe")
    steady.add_argument("current", type=Path)
    steady.add_argument("optimus", type=Path)
    steady_gc = commands.add_parser("steady-gc")
    steady_gc.add_argument("control", type=Path)
    steady_gc.add_argument("frozen", type=Path)
    steady_retention = commands.add_parser("steady-retention")
    for arm in ("full", "events", "packed"):
        steady_retention.add_argument(arm, type=Path)
    steady_quotes = commands.add_parser("steady-native-quotes")
    for arm in ("control", "candidate"):
        steady_quotes.add_argument(arm, type=Path)
    steady_numeric = commands.add_parser("steady-numeric-menus")
    for arm in ("control", "candidate"):
        steady_numeric.add_argument(arm, type=Path)
    steady_columns = commands.add_parser("steady-numeric-columns")
    for arm in ("control", "candidate"):
        steady_columns.add_argument(arm, type=Path)
    steady_joint = commands.add_parser("steady-numeric-joint")
    for arm in ("control", "candidate"):
        steady_joint.add_argument(arm, type=Path)
    steady_eos = commands.add_parser("steady-numeric-eos")
    for arm in ("control", "candidate"):
        steady_eos.add_argument(arm, type=Path)
    args = parser.parse_args()
    if args.command == "summarize":
        print(json.dumps(summarize(args.pairs, args.native), ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "pilot":
        print(json.dumps(summarize((), args.native, pilot_paths=args.windows),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "optimus":
        print(json.dumps(read_optimus(args.windows), ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "optimus-recheck":
        batches = load_json(args.abba_summary)["batches"]
        print(json.dumps({"batches": [read_optimus_recheck(lane, batch)
                                      for lane, batch in zip(args.lanes, batches, strict=True)]},
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "near-optimus":
        print(json.dumps(read_near_optimus(args.window, args.optimus_lane, args.corpus, args.checkpoint),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "equal-q-optimus":
        print(json.dumps(read_equal_q_optimus(args.root, args.run_id, args.corpus, args.checkpoint),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "async-prefill":
        print(json.dumps(read_async_prefill(args.lanes, args.corpus, args.checkpoint),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "runtime-switch":
        print(json.dumps(read_runtime_switch(args.lanes, args.corpus, args.checkpoint, args.switch),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "reclaim-probe":
        print(json.dumps(read_reclaim_probe(args.windows, args.control, args.corpus, args.checkpoint),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "stage-bias":
        print(json.dumps(read_stage_bias(args.lanes, args.corpus, args.checkpoint,
                                         tight=args.tight, factorial=args.factorial),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "solver-comparison":
        print(json.dumps(read_solver_comparison(args.lanes, args.corpus, args.checkpoint),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "solver-shadow":
        print(json.dumps(read_solver_shadow(args.lanes, args.reference, args.corpus, args.checkpoint),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "row-sweep":
        print(json.dumps(read_row_sweep(args.windows), ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "row-targets":
        rows = (read_prefill_attention_windows(args.windows, args.corpus, args.checkpoint)
                if args.prefill_attention else
                read_steady_row_targets(args.windows, args.optimus, args.corpus, args.checkpoint, abba=args.abba))
        print(json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "row-targets-plot":
        plot_steady_row_targets(load_json(args.summary), args.out)
    elif args.command == "row-sweep-plot":
        plot_row_sweep(load_json(args.summary), args.out)
    elif args.command == "steady-moe":
        print(json.dumps(read_steady_moe(args.current, args.optimus), ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "steady-gc":
        print(json.dumps(read_steady_gc(args.control, args.frozen), ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "steady-retention":
        print(json.dumps(read_steady_retention(args.full, args.events, args.packed),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "steady-native-quotes":
        print(json.dumps(read_steady_native_quotes(args.control, args.candidate),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "steady-numeric-menus":
        print(json.dumps(read_steady_numeric_menus(args.control, args.candidate),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "steady-numeric-columns":
        print(json.dumps(read_steady_numeric_columns(args.control, args.candidate),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "steady-numeric-joint":
        print(json.dumps(read_steady_numeric_joint(args.control, args.candidate),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command == "steady-numeric-eos":
        print(json.dumps(read_steady_numeric_eos(args.control, args.candidate),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command in ("prefill-quality", "row-cap-quality", "price-quality", "live-prefill-quality", "decoder-moe-quality"):
        print(json.dumps(score_registered_quality(args.current, args.baseline, args.corpus, args.checkpoint,
                                                  comparison=args.command.removesuffix("-quality")),
                         ensure_ascii=False, allow_nan=False, indent=2))
    elif args.command in ("paid-head-quality", "compact-decoder-audit-quality", "unique-prompt-ownership-quality",
                          "tuned-prefill-moe-quality"):
        option = ("packed_paid_head" if args.command == "paid-head-quality"
                  else args.command.removesuffix("-quality").replace("-", "_"))
        print(json.dumps(score_isolated_paid_head_quality(args.control, args.candidate, args.corpus, args.checkpoint,
                                                          option=option),
                         ensure_ascii=False, allow_nan=False, indent=2))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        plot(load_json(args.summary), args.out)


def read_optimus_recheck(lane, abba_batch):
    from tools.mixedq_decoder_grid import optimus_forward_profiles

    if (lane/"exit").read_text().strip() != "0":
        raise ValueError("Optimus recheck did not exit successfully")
    n, gpu = abba_batch["n"], abba_batch["gpu_uuid"]
    paths = {label: lane/label/"elastic" for label in ("reference", "diagnostic")}
    online = {}
    for label, expected in (("reference", 2), ("diagnostic", 4)):
        native, card, stats = _read_steady_optimus(paths[label], expected, n)
        profile = native.get("forward_profile")
        if (card != gpu or stats["underfilled"] or native["cap"] != CAP
                or any(native[k] != abba_batch[k] for k in ("seed", "cohort", "queue_sha256"))
                or bool(profile) != (label == "diagnostic")):
            raise ValueError(f"{label}: mismatched workload or timing mode")
        stats["prefill_batches"] = native["prefill_batches"]
        stats["chunks"] = native["chunks"]
        if profile:
            waves = [json.loads(line) for line in (paths[label]/"rounds.jsonl").read_text().splitlines()]
            if (not isclose(profile["decoder_ms"], sum(w["forward_profile_ms"] for w in waves))
                    or profile["prefill_count"] != native["prefill_batches"]):
                raise ValueError("diagnostic forward timers differ from the physical ledger")
            stats.update(forward_profile=profile, forward_wave_ms=quantile_ms([w["forward_profile_ms"] for w in waves]),
                         planner_ms={key: quantile_ms([w["planner"][key] for w in waves])
                                     for key in ("chunk_selection_ms", "physical_rows_ms", "model_inputs_wall_ms")})
        online[label] = stats

    profiles, source = optimus_forward_profiles(paths["diagnostic"]/"forward-shapes.json")
    if [x["round"] for x in source["references"]] != list(range(4, 33, 4)):
        raise ValueError("missing registered replay waves")
    frames = []
    for profile, reference in zip(profiles, source["references"], strict=True):
        if len(profile) != n:
            raise ValueError("shape source does not have the registered occupancy")
        visible = [r["k"][0] for r in profile]
        frames.append(dict(**reference, k_range=[min(visible), max(visible)], shape_sha256=fingerprint(profile),
                           qk_per_head=sum(r["k"][0]*r["q"][0] for r in profile)))

    replay = lane/"replay"/"llada21.jsonl"
    if (lane/"replay-exit").exists():
        if (lane/"replay-exit").read_text().strip() != "0":
            raise ValueError("same-shape replay did not exit successfully")
        raw = replay.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        for row, profile, frame in zip(rows, profiles, frames, strict=True):
            routes = ("flashinfer_fa2", "sgl_fa3")
            if (row["status"] != "measured" or row["source"] != source
                    or row["source_states"] != json.loads(json.dumps(profile))
                    or row["source_turn"] != frame["round"] or row["n"] != n
                    or row["gpu_uuid"].removeprefix("GPU-") != gpu
                    or row["S"] != frame["q"] or row["actual_q"] != [r["q"][0] for r in profile]
                    or row["work"]["decoder"]["qk_pairs_per_head"] != frame["qk_per_head"]
                    or set(row["samples"]) != set(routes)
                    or any(len(row["samples"][route]) != 12 for route in routes)):
                raise ValueError("SGLang replay does not match the registered Optimus shape and GPU")
            frame["routes"] = {
                route: {key: quantile_ms([sample[key] for sample in row["samples"][route]]) for key in
                        ("forward_cuda_ms", "synchronized_forward_wall_ms", "iteration_wall_ms")}
                for route in routes
            }
    return dict(n=n, gpu_uuid=gpu, seed=abba_batch["seed"], queue_sha256=abba_batch["queue_sha256"],
                optimus=online, shape_file_sha256=source["shape_sha256"], frames=frames)


def _summarize_near_host(waves):
    parts = defaultdict(list)
    tail = []
    for w in waves:
        decoder = w["phase_wall_ms"]
        wall = w["wall_ms"]
        thread = w["thread_wall_components"]
        if (not isclose(sum(decoder.values()), w["iteration_wall_ms"])
                or wall + .001 < w["prefill_ms"] + w["iteration_wall_ms"]
                or any(value < 0 for value in decoder.values())):
            raise ValueError("SGLang per-wave wall ledger does not reconcile")
        # The outer thread timer is read just after the outer wall timestamp.
        # GPU events and GC observations are diagnostic views, not extra wall.
        pairs = {
            "wave": (wall, thread["wave_thread_ms"]),
            "prefill": (w["prefill_ms"], thread["prefill_thread_ms"]),
            **{name: (decoder[name], cpu) for name, cpu in w["phase_thread_ms"].items()},
        }
        disjoint = dict(prefill=w["prefill_ms"], decoder=w["iteration_wall_ms"],
                        outside=wall-w["prefill_ms"]-w["iteration_wall_ms"])
        for key, value in {**{f"outer_{k}": v for k, v in disjoint.items()},
                           **{f"decoder_{k}": v for k, v in decoder.items()},
                           "decoder_cuda": w["forward_cuda_ms"],
                           "inline_gc": sum(event[2] for event in w["gc_events_ms"])}.items():
            parts[key].append(value)
        for name, (elapsed, cpu) in pairs.items():
            if cpu < 0 or cpu > elapsed + .1:
                raise ValueError(f"bad thread/wall observation for {name}")
            parts[f"thread_{name}"].append(cpu)
            parts[f"non_thread_{name}"].append(max(0, elapsed-cpu))
        settlement = w["settlement_profile"]
        timings = {key: settlement[key] for key in ("scores_ms", "controller_ms", "ledger_audit_ms", "bookkeeping_ms")}
        elapsed, cpu = pairs["sample_and_commit"]
        if any(ms < 0 for ms in timings.values()) or sum(timings.values()) > elapsed + .001:
            raise ValueError("settlement spans exceed the sample/commit wall interval")
        tail.append(dict(round=w["round"], actual_Q=w["actual_Q"], completed=w["completed"],
                         wall_ms=elapsed, thread_ms=cpu, **timings))
        if "reclaim" in settlement:
            reclaim = settlement["reclaim"]
            if (not 0 <= reclaim["thread_ms"] <= reclaim["wall_ms"] + .1
                    or not isclose(reclaim["wall_ms"]+reclaim["other_bookkeeping_ms"], timings["bookkeeping_ms"],
                                   abs_tol=.001)
                    or not 0 <= reclaim["calls"] <= w["completed"]
                    or reclaim["kv_rows"] < w["completed"]
                    or bool(reclaim["kv_rows"]) != bool(w["completed"])
                    or bool(reclaim["calls"]) != bool(w["completed"])):
                raise ValueError("reclaim timing and settlement work do not reconcile")
            tail[-1]["reclaim"] = reclaim
            for field in ("wall_ms", "thread_ms", "other_bookkeeping_ms"):
                parts[f"reclaim_{field}"].append(reclaim[field])
    return dict(waves=len(waves), ms={key: dict(mean=sum(t)/len(t), **quantile_ms(t)) for key, t in parts.items()},
                longest_bookkeeping=sorted(tail, key=lambda entry: entry["bookkeeping_ms"], reverse=True)[:5])


def read_near_optimus(window, lane, corpus, checkpoint):
    if any((run/"exit").read_text().strip() != "0" for run in (window.parent.parent, lane)):
        raise ValueError("required near-Q runs did not exit successfully")
    reference, diagnostic = (lane/arm/"elastic" for arm in ("reference", "diagnostic"))
    pair = read_steady_row_targets([window], reference, corpus, checkpoint)
    native, card, stats = _read_steady_optimus(diagnostic, 4, pair["n"])
    if (card != pair["gpu_uuid"] or stats["underfilled"]
            or any(native[k] != pair[k] for k in ("cohort", "seed", "queue_sha256"))):
        raise ValueError("Optimus diagnostic does not match the online roster configuration")
    admission = read_optimus_admission(diagnostic/"admission.jsonl", pair["n"], stats["decoder_F"])
    profile = native["forward_profile"]
    if profile["prefill_count"] != native["prefill_batches"]:
        raise ValueError("Optimus prefill profile misses physical forwards")
    raw = (window/"1-tuned_decoder_moe"/"rounds.jsonl").read_bytes()
    waves = [json.loads(line) for line in raw.splitlines()]
    if len(waves) != MEASURED or any(w["n_actual"] != pair["n"] for w in waves):
        raise ValueError("near-Q audit needs the detailed full-occupancy first window")
    ours = pair["sglang"][0]
    if ours["underfilled"] or ours["fallback_rounds"] or pair["optimus"]["underfilled"]:
        raise ValueError("near-Q interval underfilled or fell back")
    host_profiled = ["thread_wall_components" in w for w in waves]
    if any(host_profiled) != all(host_profiled):
        raise ValueError("partial host timing inside the first window")
    ours["first_window_host"] = _summarize_near_host(waves) if all(host_profiled) else None
    pair["opt_diagnostic"] = dict(decoder_F=stats["decoder_F"], admission=admission, profile=profile)
    return pair


def equal_q_metrics(mixed, control, *, reference="optimus"):
    def per_wave(run):
        n = run["decoder_F"]
        return dict(q=run["actual_Q"]/n, tpf=run["M2T"]/n, delivered=run["committed"]/n,
                    wall_ms=run["wall_ms"]/n, delivered_tps=1000*run["committed"]/run["wall_ms"])

    a, b = per_wave(mixed), per_wave(control)
    q_delta = (mixed["actual_Q"] - control["actual_Q"]) / control["actual_Q"]
    reduction = 1 - a["wall_ms"]/b["wall_ms"]
    matched = abs(q_delta) <= 0.005
    return dict(mixedq=a, **{reference: b}, decoder_q_delta_pct=100*q_delta, q_matched=matched,
                wall_reduction_pct=100*reduction, beats_wall=matched and reduction > 0,
                meets_latency_goal=matched and a["wall_ms"] <= 0.8*b["wall_ms"],
                beats_tpf=matched and a["tpf"] > b["tpf"],
                beats_delivered_tps=matched and a["delivered_tps"] > b["delivered_tps"])


def read_equal_q_optimus(root, run_id, corpus, checkpoint):
    pairs = []
    for gpu in (0, 4):
        mixed_lane, opt_lane = (root/f"{run_id}-{s}-h{gpu}" for s in ("sglang", "optimus"))
        if any((lane/"exit").read_text().strip() != "0" for lane in (mixed_lane, opt_lane)):
            raise ValueError(f"GPU {gpu}: both contemporaneous arms must exit successfully")
        opt_path = opt_lane/"reference"/"elastic"
        pair = read_steady_row_targets([mixed_lane/"1-q2320"/"n256"], opt_path, corpus, checkpoint)
        opt_meta = load_json(opt_path/"summary.json")
        mixed, = pair["sglang"]
        opt = pair["optimus"]
        if (pair["n"] != 256 or pair["seed"] != 20261206 or mixed["decoder_F"] != 2*MEASURED
                or mixed["underfilled"] or opt["underfilled"] or mixed["fallback_rounds"]
                or sum(b["numeric_fallback_rounds"] for b in mixed["blocks"])
                or mixed["first_window"]["row_target_overruns"]
                or opt_meta["fifo_backlog"] != 256 or opt_meta["prefill_row_limit"] != 8192
                or opt_meta["admission_trace"] or opt_meta.get("forward_profile")):
            raise ValueError(f"GPU {gpu}: execution diverged from the registered online protocol")
        pairs.append(dict(gpu=gpu, pair=pair, pooled=equal_q_metrics(mixed, opt),
                          windows=[equal_q_metrics(a, b)
                                   for a, b in zip(mixed["blocks"], opt["blocks"], strict=True)],
                          optimus_prefill_batches_reported=opt_meta["prefill_batches"]))
    if len({row["pair"]["gpu_uuid"] for row in pairs}) != 2:
        raise ValueError("expected two independent physical GPUs")
    return dict(run_id=run_id, q_tolerance_pct=0.5, wall_reduction_goal_pct=20, batches=pairs,
                beats_wall=all(row["pooled"]["beats_wall"] for row in pairs),
                meets_latency_goal=all(row["pooled"]["meets_latency_goal"] for row in pairs),
                beats_delivered_tps=all(row["pooled"]["beats_delivered_tps"] for row in pairs),
                beats_tpf=all(row["pooled"]["beats_tpf"] for row in pairs))


def read_async_prefill(lanes, corpus, checkpoint):
    return read_runtime_switch(lanes, corpus, checkpoint, "defer_last_prompt_check")


def read_runtime_switch(lanes, corpus, checkpoint, mode):
    """Verify a single opt-in runtime switch without accepting a workload change."""
    n, seed, target = (128, 20261204, 1160) if mode == "host_kv_leases" else (256, 20261206, 2320)
    batches = []
    for gpu, lane in zip((0, 4), lanes, strict=True):
        if (lane/"exit").read_text().strip() != "0":
            raise ValueError(f"{lane}: {mode} test did not finish")
        roots = [lane/f"{i}-q{target}"/f"n{n}" for i in (1, 2)]
        envs = [load_json(root/"1-tuned_decoder_moe"/"environment.json") for root in roots]
        order = tuple(bool(env.get(mode)) for env in envs)
        expected = (False, True) if gpu == 0 else (True, False)
        if order != expected or any(env.get("profile_prefill") for env in envs):
            raise ValueError(f"{lane}: unexpected switched arm or synchronizing profiling")
        if mode != "defer_last_prompt_check" and not all(env.get("defer_last_prompt_check") for env in envs):
            raise ValueError(f"{lane}: both arms must defer the last prompt check")
        pair = read_steady_row_targets(roots if not gpu else roots[::-1], None, corpus, checkpoint,
                                       timing_variant=mode)
        control, candidate = pair["sglang"]
        exact = ("transition_sha256", "decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256")
        counts = ("actual_Q", "M2T", "committed", "prefill_Q", "prefill_F", "request_rounds", "completed")
        if (pair["n"] != n or pair["seed"] != seed
                or any(a["underfilled"] or a["fallback_rounds"] or any(
                    b["numeric_fallback_rounds"] for b in a["blocks"]) for a in (control, candidate))
                or any(control[k] != candidate[k] for k in ("cases_sha256", "quality_total_Q", "quality_total_F"))
                or any(not control["first_window"][k] or control["first_window"][k] != candidate["first_window"][k]
                       for k in exact)
                or any(a[k] != b[k] for a, b in zip(control["blocks"], candidate["blocks"], strict=True)
                       for k in counts)):
            raise ValueError(f"{lane}: {mode} changed the verified decode or physical counts")
        reference = "synchronous" if mode == "defer_last_prompt_check" else "switch_off"
        batches.append(dict(gpu=gpu, order=order, pair=pair,
                            pooled=equal_q_metrics(candidate, control, reference=reference),
                            windows=[equal_q_metrics(a, b, reference=reference) for a, b in
                                     zip(candidate["blocks"], control["blocks"], strict=True)]))
    if len({row["pair"]["gpu_uuid"] for row in batches}) != 2:
        raise ValueError("expected two independent physical GPUs")
    if mode == "defer_last_prompt_check":
        return dict(batches=batches, reference_for_each_pair="synchronous Mixed-Q (not Optimus)")
    return dict(batches=batches, switch=mode, reference_for_each_pair="Mixed-Q with the switch off (not Optimus)")


def read_reclaim_probe(windows, control, corpus, checkpoint):
    old = next(batch for batch in load_json(control)["batches"] if batch["n"] == 128)
    reference, = old["sglang"]
    out = []
    for window in windows:
        if (window.parent.parent/"exit").read_text().strip() != "0":
            raise ValueError("settlement probe did not exit successfully")
        pair = read_steady_row_targets([window], None, corpus, checkpoint)
        run, = pair["sglang"]
        if (any(pair[k] != old[k] for k in ("n", "seed", "cohort", "corpus_sha256", "queue_sha256"))
                or run["target_Q"] != reference["target_Q"] or run["underfilled"] or run["fallback_rounds"]):
            raise ValueError("settlement probe changed the workload or underfilled")
        path = window/"1-tuned_decoder_moe"/"rounds.jsonl"
        waves = [json.loads(line) for line in path.read_text().splitlines()]
        if any("reclaim" not in w["settlement_profile"] for w in waves):
            raise ValueError("missing reclaim instrumentation")
        run["first_window_host"] = _summarize_near_host(waves)
        run["same_as_prior_h4"] = {
            "same_device": pair["gpu_uuid"] == old["gpu_uuid"],
            "same_cases": run["cases_sha256"] == reference["cases_sha256"],
            **{key: run["first_window"][key] == reference["first_window"][key]
               for key in ("transition_sha256", "decoder_metadata_sha256", "sample_steps_sha256")},
        }
        out.append(pair)
    if len({b["gpu_uuid"] for b in out}) != 2:
        raise ValueError("expected observations from two H800s")
    return {"batches": out}


def read_stage_bias(lanes, corpus, checkpoint, *, tight=False, factorial=False):
    from bdlm_serving.runtime.mixedq_stage_bias import STAGE_FACTORIAL

    batches = []
    label = "1-tuned_decoder_moe"
    registered = (STAGE_FACTORIAL if factorial else ("off", "open1-close") if tight
                  else ("off", "open1", "open2", "open1-close"))
    cap = 3072 if tight or factorial else 3963
    for lane in lanes:
        if (lane/"exit").read_text().strip() != "0":
            raise ValueError(f"{lane}: lane did not finish")
        windows = sorted(lane.glob("[1-4]-q*-*/n256"))
        arms = {load_json(root/label/"environment.json")["stage_bias"]: root for root in windows}
        order = tuple(arms)
        if len(windows) != len(registered) or order not in (registered, registered[::-1]):
            raise ValueError(f"{lane}: incomplete or unexpected stage order {order}")
        batch = read_steady_row_targets([arms[a] for a in registered], None, corpus, checkpoint, stage_bias=True)
        batch["order"] = order
        targets, warmup = set(), set()
        for arm, run in zip(registered, batch["sglang"], strict=True):
            run["stage_bias"] = arm
            targets.add(run["target_Q"])
            warmup.add(run["first_window"]["warmup_sample_steps_sha256"])
            if run["underfilled"] or run["fallback_rounds"] or run["decoder_F"] != 64:
                raise ValueError(f"{lane}: unqualified continuous window")
            if factorial and (
                load_json(arms[arm]/label/"environment.json").get("strict_decoder_q_cap") is not True
                or any(block["cap_excess_waves"] or block["cap_excess_Q"] or block["max_decoder_Q"] > cap
                       for block in run["blocks"])
            ):
                raise ValueError(f"{lane}: missing or exceeded strict decoder Q cap")
            waves = [json.loads(s) for s in (arms[arm]/label/"rounds.jsonl").read_text().splitlines()]
            slices = defaultdict(Counter)
            for wave in waves:
                limit = cap if factorial else max(run["target_Q"], wave["legal_row_floor"])
                if wave["actual_Q"] > limit:
                    raise ValueError("a measured physical wave exceeded the registered envelope")
                for row in wave["requests"]:
                    if row["request_stage"] == "mandatory":
                        stage = "mandatory"
                    elif row["successor_offer"] in ("spawn", "resident") and row["M"] <= B//4:
                        stage = "close_legal"
                    elif row["M"] and row["block_rounds"] < 2:
                        stage = f"block_round_{row['block_rounds']}"
                    else:
                        stage = "middle"
                    slices[stage].update(requests=1, Q=row["actual_rows"], M2T=row["m2t"],
                                         chose_B=int(row["offer"] == B), chose_2B=int(row["offer"] == 2*B))
            run["first_window"]["actual_Q_p95"] = quantile_ms([w["actual_Q"] for w in waves])["p95"]
            run["first_window"]["shared_stage_slices"] = dict(slices)
            for block in run["blocks"]:
                phases = ("opening", "middle", "closing", "mandatory")
                if sum(block.get(f"stage_{p}_Q", 0) for p in phases) != block["actual_Q"]:
                    raise ValueError("incomplete physical phase row ledger")
        if targets != {cap} or len(warmup) != 1 or None in warmup:
            raise ValueError("stage arms must share the same cap and capped neutral warmup")
        batches.append(batch)
    if len({b["gpu_uuid"] for b in batches}) != 2 or batches[0]["order"] != batches[1]["order"][::-1]:
        raise ValueError("expected a counterbalanced two-card run")
    return {"batches": batches}


def read_solver_comparison(lanes, corpus, checkpoint):
    registered = ("price", "greedy", "dp")
    label = "1-tuned_decoder_moe"
    cap = 3072
    batches = []
    for lane in lanes:
        if (lane/"exit").read_text().strip() != "0":
            raise ValueError(f"{lane}: lane did not finish")
        windows = sorted(lane.glob("[1-3]-q*-*/n256"))
        arms = {load_json(root/label/"environment.json")["budget_solver"]: root for root in windows}
        order = tuple(arms)
        if len(windows) != len(registered) or order not in (registered, registered[::-1]):
            raise ValueError(f"{lane}: incomplete or unexpected solver order {order}")
        batch = read_steady_row_targets([arms[a] for a in registered], None, corpus, checkpoint,
                                        solver_comparison=True)
        batch["order"] = order
        warmup = set()
        for arm, run in zip(registered, batch["sglang"], strict=True):
            run["solver"] = arm
            warmup.add(run["first_window"]["warmup_sample_steps_sha256"])
            if (run["target_Q"] != cap or run["underfilled"] or run["fallback_rounds"] or run["decoder_F"] != 64
                    or any(b["solver_mode_mismatches"] or b["cap_excess_waves"] or b["max_decoder_Q"] > cap
                           for b in run["blocks"])):
                raise ValueError(f"{lane}: unqualified solver comparison")
            waves = [json.loads(s) for s in (arms[arm]/label/"rounds.jsonl").read_text().splitlines()]
            if any(w["solver"] != arm or w["actual_Q"] > cap or w["numeric_wave_fallback"] for w in waves):
                raise ValueError(f"{lane}: detailed ledger disagrees with solver or cap")
            for key in ("solver_ms", "planner_ms", "actual_Q"):
                run["first_window"][key] = quantile_ms([w[key] for w in waves])
            run["predicted_m2t_per_ms"] = (sum(b["predicted_M2T"] for b in run["blocks"]) /
                                           sum(b["predicted_iter_ms"] for b in run["blocks"]))
        if len(warmup) != 1 or None in warmup:
            raise ValueError("solver arms must share a capped price warmup")
        batches.append(batch)
    if len({b["gpu_uuid"] for b in batches}) != 2 or batches[0]["order"] != batches[1]["order"][::-1]:
        raise ValueError("expected a reversed two-card run")
    return {"batches": batches}


def summarize_solver_shadow(waves):
    if [w["round"] for w in waves] != list(range(MEASURED)):
        raise ValueError("expected 32 audited waves")
    audited = []
    for wave in waves:
        audit = wave["same_state"]
        if (wave["solver"] != "price" or wave["numeric_wave_fallback"] or wave["n_actual"] != 256
                or audit["row_limit"] != 3072 or not 0 <= wave["actual_Q"] <= 3072
                or not 0 <= audit["dp_rows"] <= 3072 or audit["greedy_rows"] is None
                or not 0 <= audit["greedy_rows"] <= 3072 or audit["dp_score"] <= 0):
            raise ValueError("invalid same-state probe ledger")
        predicted = sum(r["predicted_m2t"] for r in wave["requests"])
        if not isclose(audit["price_score"], predicted/wave["predicted_iter"]["time_ms"], rel_tol=1e-9):
            raise ValueError("price score does not match paid selection")
        for name in ("price", "greedy"):
            if not 0 <= audit[f"{name}_score"] <= audit["dp_score"]+1e-9*max(1., audit["dp_score"]):
                raise ValueError("heuristic exceeded exact objective")
        audited.append(dict(round=wave["round"], actual_Q=wave["actual_Q"], predicted_M2T=predicted,
                            measured_M2T=wave["M2T"], **audit))
    return dict(
        gain_gap_pct={name: quantile_ms([100*(1-w[f"{name}_score"]/w["dp_score"]) for w in audited])
                      for name in ("price", "greedy")},
        max_price_gap_pct=max(100*(1-w["price_score"]/w["dp_score"]) for w in audited),
        dp_beats_price=sum(w["dp_score"]-w["price_score"] > 1e-9 for w in audited),
        predicted_M2T=sum(w["predicted_M2T"] for w in audited),
        measured_M2T=sum(w["measured_M2T"] for w in audited),
        absolute_M2T_error=quantile_ms([abs(w["predicted_M2T"]-w["measured_M2T"]) for w in audited]),
        waves=audited)


def summarize_solver_replay(waves, expected):
    pairs = []
    for wave in waves:
        audit = wave["same_state"]
        if "executed" not in audit:
            continue
        arms = audit["executed"]
        if audit.get("price_verified") is not True or set(arms) != {"price", "dp"}:
            raise ValueError("unverified same-state decoder replay")
        price, dp = arms["price"], arms["dp"]
        if (any(price[k] != wave[k] for k in ("actual_Q", "M2T", "committed"))
                or dp["actual_Q"] != audit["dp_rows"]
                or any(arm["actual_Q"] > 3072 or arm["M2T"] < 0 or arm["committed"] < 0
                       or not 0 < arm["forward_cuda_ms"] <= arm["iteration_wall_ms"] for arm in arms.values())):
            raise ValueError("same-state execution disagrees with the physical receipts")
        pairs.append(dict(round=wave["round"], price=price, dp=dp, changed_offers=audit["dp_changed"],
                          predicted_price_M2T=sum(r["predicted_m2t"] for r in wave["requests"]),
                          predicted_dp_M2T=audit["dp_gain"],
                          predicted_price_time_ms=wave["predicted_iter"]["time_ms"],
                          predicted_dp_time_ms=audit["dp_time_ms"],
                          predicted_price_M2T_per_ms=audit["price_score"],
                          predicted_dp_M2T_per_ms=audit["dp_score"]))
    if [pair["round"] for pair in pairs] != sorted(set(expected)):
        raise ValueError("incomplete same-state decoder replay coverage")
    return pairs


def read_solver_shadow(lanes, reference_path, corpus, checkpoint):
    reference = {r["gpu_uuid"]: r for r in load_json(reference_path)["batches"]}
    records = []
    for lane in lanes:
        root = lane/"1-q3072-price"/"n256"
        path = root/"1-tuned_decoder_moe"
        env = load_json(path/"environment.json")
        if (lane/"exit").read_text().strip() != "0" or not env["same_state_probe"]:
            raise ValueError("expected completed same-state probe")
        pair = read_steady_row_targets([root], None, corpus, checkpoint)
        prior = reference[pair["gpu_uuid"]]
        probe, = pair["sglang"]
        base = prior["sglang"][0]
        if (base["solver"] != "price" or pair["queue_sha256"] != prior["queue_sha256"]
                or probe["underfilled"] or probe["fallback_rounds"] or probe["target_Q"] != 3072
                or probe["cases_sha256"] != base["cases_sha256"] or any(
                    probe["first_window"][key] is None or probe["first_window"][key] != base["first_window"][key]
                    for key in ("transition_sha256", "decoder_metadata_sha256", "sample_steps_sha256",
                                "warmup_sample_steps_sha256"))):
            raise ValueError("diagnostic run changed historical price trajectory")
        waves = [json.loads(line) for line in (path/"rounds.jsonl").read_text().splitlines()]
        record = dict(gpu_uuid=pair["gpu_uuid"], seed=pair["seed"], trajectory_matches_price=True)
        if expected := env.get("same_state_replay_rounds"):
            record["executed_pairs"] = summarize_solver_replay(waves, expected)
        else:
            record.update(summarize_solver_shadow(waves))
        records.append(record)
    if len({r["gpu_uuid"] for r in records}) != 2:
        raise ValueError("expected probes from two GPUs")
    return {"batches": records}


if __name__ == "__main__":
    main()
