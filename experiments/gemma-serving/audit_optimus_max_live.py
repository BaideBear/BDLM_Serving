"""CPU-only independent audit of a completed Optimus max-live FIFO ledger.

This does not change the native acceptance path or reinterpret a failed guard.
The release's frozen input contract is reconstructed from local tokenizer files.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_phase(phase, contract_rows, name, bs, special_ids, stops):
    rows = phase["requests"]
    waves = phase["waves"]
    expected = [r.rid for r in contract_rows]
    require(len(expected) == len(rows) == len(phase["planned"]), f"{name}: count")
    require(phase["phase"] == name and phase["batch_size"] == bs, f"{name}: identity")
    require(phase["planned"] == expected and phase["admitted"] == expected,
            f"{name}: order/admission")
    require(set(phase["finished"]) == set(expected) and
            len(phase["finished"]) == len(expected), f"{name}: finishes")
    receipt = phase["receipt"]
    require(receipt["status"] == "complete" and receipt["separate"] is True and
            receipt["phase"] == name and receipt["rids"] == expected and
            receipt["requests"] == len(expected) and not receipt["oom"],
            f"{name}: separate receipt")
    require(phase["reconciliation"] == {"ok": True, "problems": []} and
            phase["fifo_admission_ok"] is True and not phase["runner_errors"] and
            phase["m2t_complete"] is True and phase["gpu_started"] is True,
            f"{name}: incomplete execution")
    require(phase["hooks"]["forward_tap_errors"] == [] and
            phase["hooks"]["batch_tap_errors"] == [] and
            phase["hooks"]["unmask_errors"] == [] and
            phase["hooks"]["admission_errors"] == [], f"{name}: tap errors")
    if "identity" in phase["hooks"]:
        require(phase["hooks"]["identity"]["mismatches"] == [],
                f"{name}: model identity mismatch")
    if "lifecycle_glue" in phase:
        require(phase["lifecycle_glue"]["status"] == "bound" and
                phase["lifecycle_glue"]["prefill_events"] == len(expected) and
                phase["prefill_geometry"] == "supplied",
                f"{name}: missing native prefill")
    require(phase["special_ids"] == special_ids, f"{name}: special IDs")
    window = phase["window"]
    start, end = window["started_ns"], window["ended_ns"]
    beginnings = phase["phase_windows"]
    require(len(beginnings) == 1 and beginnings[0]["phase"] == name and
            beginnings[0]["started_ns"] == start and
            beginnings[0]["ended_ns"] is None and
            start < end and window["phase"] == name and
            abs(window["wall_seconds"] - (end - start) / 1e9) < 1e-8,
            f"{name}: phase clock")
    require(window["seeds"] == {r.rid: r.seed for r in contract_rows} and
            phase["seeds"] == window["seeds"], f"{name}: frozen seeds")

    live, cursor, peak, full_dispatches = set(), 0, 0, 0
    for dispatch in phase["client_dispatches"]:
        take = min(bs - len(live), len(expected) - cursor)
        added = dispatch["admitted"]
        require(added == expected[cursor:cursor + take], f"{name}: non-FIFO refill")
        cursor += take
        live.update(added)
        active = dispatch["active_before_wait"]
        require(active == len(live) and active <= bs and
                dispatch["pending"] == len(expected) - cursor, f"{name}: live cap")
        peak = max(peak, active)
        full_dispatches += active == bs
        completed = dispatch["completed"]
        require(completed and len(completed) == len(set(completed)) and
                set(completed) <= live, f"{name}: completion ownership")
        live.difference_update(completed)
    require(cursor == len(expected) and not live and peak == bs,
            f"{name}: missing max-live evidence or unfinished clients")

    by_rid = {r["rid"]: r for r in rows}
    require(len(by_rid) == len(expected) and set(by_rid) == set(expected),
            f"{name}: request ledger identity")
    q, m2t, forwards, enc_q, enc_calls = Counter(), Counter(), Counter(), Counter(), Counter()
    physical_q = physical_m2t = physical_encoder_q = physical_encoder_calls = 0
    active_hist = Counter()
    for index, wave in enumerate(waves):
        groups = wave["groups"]
        require(groups and wave["rows_agree"] is True and
                wave["physical_forward"] == 1 and
                wave["active"] == len(groups) <= bs and
                len({g["rid"] for g in groups}) == len(groups) and
                wave["q"] == wave["decoder_q"] == sum(g["q"] for g in groups) and
                wave["m2t"] == sum(g["m2t"] for g in groups) and
                wave["padded_q"] == sum(g["padded_q"] for g in groups),
                f"{name}: wave {index} geometry")
        active_hist[len(groups)] += 1
        physical_q += wave["decoder_q"]
        physical_m2t += wave["m2t"]
        physical_encoder_q += wave["encoder_q"]
        physical_encoder_calls += wave["encoder_calls"]
        for group in groups:
            rid = group["rid"]
            require(rid in by_rid and group["q_source"] in
                    ("decoder_ownership", "single_request_wave") and
                    (group["q_source"] != "single_request_wave" or len(groups) == 1) and
                    all(type(group[k]) is int and group[k] >= 0
                        for k in ("q", "m2t", "padded_q")),
                    f"{name}: wave {index} owner/Q")
            forwards[rid] += 1
            q[rid] += group["q"]
            m2t[rid] += group["m2t"]
        # Encoder ownership is stored separately on each request; the wave
        # carries the authoritative physical sum.
    eos = cap = delivered = 0
    events = Counter()
    for request in contract_rows:
        rid = request.rid
        row = by_rid[rid]
        raw, output = row["raw_output_ids"], row["output_ids"]
        first_stop = next((i for i, token in enumerate(raw) if token in stops), None)
        require(row["phase"] == name and row["error"] is None and
                row["cap_exact"] is True and row["stream_semantics"] == "incremental" and
                row["raw_output_tokens"] == len(raw) <= request.max_new_tokens and
                row["output_tokens"] == len(output) and
                output == [t for t in raw if t not in special_ids] and
                row["delivery_audit"]["delivered_matches_filter"] is True and
                row["delivery_audit"]["raw_count_matches_ids"] is True and
                row["delivery_audit"]["delivered_recomputed"] == output and
                row["decoder_forwards"] == forwards[rid] and
                row["decoder_q"] == q[rid] and row["m2t"] == m2t[rid] and
                row["cap_hit"] == (len(raw) == request.max_new_tokens) and
                start <= row["arrival_ns"] <= row["finish_ns"] <= end,
                f"{name}: request {rid} ledger/output")
        if row["finish_reason"] == "eos":
            require(first_stop == len(raw) - 1, f"{name}: {rid} EOS position")
            eos += 1
        else:
            require(row["finish_reason"] == "length" and first_stop is None and
                    len(raw) == request.max_new_tokens,
                    f"{name}: {rid} length stop")
            cap += 1
        events[row["arrival_ns"]] += 1
        events[row["finish_ns"]] -= 1
        enc_q[rid] = row["encoder_q"]
        enc_calls[rid] = row["encoder_calls"]
        delivered += len(output)
    active = max_timed = full_ns = 0
    previous = start
    for timestamp, delta in sorted(events.items()):
        full_ns += timestamp - previous if active == bs else 0
        active += delta
        require(0 <= active <= bs, f"{name}: timestamp overlap exceeds max live")
        max_timed = max(max_timed, active)
        previous = timestamp
    require(active == 0 and max_timed == bs, f"{name}: incomplete client clock")
    stop_audit = phase["generation_stop_audit"]
    require(set(stop_audit["stop_token_ids"]) == stops and
            stop_audit["streams_ending_in_eos"] == eos and
            phase["physical_forwards"] == phase["model_calls"] ==
            window["decoder_forwards"] == len(waves) and
            phase["physical_q_total"] == window["decoder_rows"] == physical_q and
            window["m2t_total"] == physical_m2t and
            window["encoder_rows"] == physical_encoder_q and
            window["encoder_forwards"] == physical_encoder_calls and
            sum(enc_q.values()) == physical_encoder_q and
            sum(enc_calls.values()) == physical_encoder_calls,
            f"{name}: phase totals")
    return {
        "requests": len(rows), "dispatches": len(phase["client_dispatches"]),
        "max_live_dispatch": peak, "full_client_dispatches": full_dispatches,
        "max_live_timed": max_timed, "client_full_wall_fraction": full_ns / (end - start),
        "decoder_forwards": len(waves), "physical_wave_peak": max(active_hist),
        "physical_wave_histogram": dict(sorted(active_hist.items())),
        "physical_q": physical_q, "m2t": physical_m2t,
        "delivered_tokens": delivered, "eos": eos, "length_cap": cap,
        "wall_seconds": window["wall_seconds"],
        "start_ns": start, "end_ns": end,
    }


def audit(result_path, release_path):
    import importlib

    release = json.loads((release_path / "release.json").read_bytes())
    repo = release_path / "repo"
    sys.path.insert(0, str(repo / "experiments/gemma-serving"))
    sys.path.insert(1, str(repo))
    frozen = importlib.import_module("qualify_inputs")
    source_contract = importlib.import_module("fifo_contract")
    runtime = release["runtime"]
    contract = frozen.load_frozen_contract(runtime["corpus"], runtime["checkpoint"], 32)
    result = json.loads(result_path.read_bytes())
    require(result["schema"] == "optimus-lmdeploy-cli-v1" and
            result["status"] == "complete" and result["formal_result"] is True and
            result["batch_size"] == contract.batch_size == 32,
            "not a completed BS32 native ledger")
    require(result["summary"] is None and result["summary_error"] ==
            "ResultRejected: decoder never reached target width or exceeded it",
            "not the known physical-width rejection")
    require(result["controller_check"]["pre_engine"]["status"] == "ok" and
            result["controller_check"]["first_decoder"]["status"] == "ok" and
            result["warmup"]["native_commit"] ==
            result["measurement"]["native_commit"] == release["source_commit"],
            "native controller or commit identity mismatch")
    require(contract.measurement_input_sha256 ==
            "4025003d89f6c011ec7fdf45ae1465e392ef2bda923d507cc1fd7eacdaa4fdcf",
            "measurement fixture differs from registered shared FIFO")
    from transformers import AutoProcessor
    tokenizer = AutoProcessor.from_pretrained(runtime["checkpoint"], local_files_only=True).tokenizer
    specials = set(int(i) for i in tokenizer.all_special_ids)
    require(specials and specials == set(result["special_ids"]["ids"]),
            "installed tokenizer special IDs mismatch")
    stops = {1, 106, 50}
    warm = audit_phase(result["warmup"], contract.warmup_requests, "warmup",
                       32, result["special_ids"]["ids"], stops)
    measurement = audit_phase(result["measurement"], contract.measurement_requests,
                              "measurement", 32, result["special_ids"]["ids"], stops)
    require(warm["requests"] == 256 and measurement["requests"] == 2048 and
            warm["end_ns"] < measurement["start_ns"] and
            not set(result["warmup"]["planned"]) & set(result["measurement"]["planned"]),
            "phase size, order or separation")
    run_dir = result_path.parent
    guard = json.loads((run_dir / "formal-guard-receipt.json").read_bytes())
    outcome = json.loads((run_dir / "formal-outcome.json").read_bytes())
    handoff = json.loads((run_dir / "handoff.json").read_bytes())
    for name in ("warmup", "measurement"):
        receipt_path = run_dir / f"{name}-receipt.json"
        saved = json.loads(receipt_path.read_bytes())
        require(guard["files"][receipt_path.name] == sha(receipt_path) and
                saved["snapshot"] == result[name] and
                saved["phase"] == name and saved["status"] == "returned" and
                saved["observed_start_ns"] <= result[name]["window"]["started_ns"] <
                result[name]["window"]["ended_ns"] <= saved["observed_end_ns"],
                f"{name}: independently saved phase snapshot differs")
    require(guard["files"]["result.json"] == sha(result_path) and
            guard["files"]["handoff.json"] == sha(run_dir / "handoff.json") and
            guard["files"]["formal-outcome.json"] == sha(run_dir / "formal-outcome.json") and
            guard["holder_restored"] is True and
            handoff["holder_restored"] is True and
            guard["status"] == "failed" and outcome["status"] == "error" and
            outcome["stage"] == "finalization" and
            outcome["cli_exit_code"] == handoff["formal_exit_code"] == 1,
            "guard binding or recorded outcome changed")
    release_sha = sha(release_path / "release.json")
    require(guard["release_sha256"] == handoff["release_sha256"] == release_sha,
            "release identity mismatch")
    metrics = measurement
    return {
        "schema": "optimus-bs32-max-live-independent-audit-v1",
        "verdict": "data_accepted_guard_failed",
        "scope": "one n164 BS32 native Optimus result, CPU-only audit",
        "original_guard_status": guard["status"],
        "original_summary_error": result["summary_error"],
        "result_sha256": sha(result_path),
        "release_json_sha256": release_sha,
        "warmup_receipt_sha256": sha(run_dir / "warmup-receipt.json"),
        "measurement_receipt_sha256": sha(run_dir / "measurement-receipt.json"),
        "contract_sha256": contract.contract_sha256,
        "warmup_input_sha256": contract.warmup_input_sha256,
        "measurement_input_sha256": contract.measurement_input_sha256,
        "warmup": warm, "measurement": measurement,
        "tpf_m2t_per_forward": metrics["m2t"] / metrics["decoder_forwards"],
        "physical_q_per_participation": metrics["physical_q"] /
        sum(k * v for k, v in metrics["physical_wave_histogram"].items()),
        "delivered_tokens_per_second": metrics["delivered_tokens"] / metrics["wall_seconds"],
        "limitations": [
            "The original guard and formal CLI remain failed; this sidecar does not overwrite them.",
            "The result does not retain per-request prompt IDs; input equivalence is bound "
            "by the verified release, reconstructed frozen contract and request seed ledger.",
            "Max live client occupancy does not imply a 32-wide physical decoder forward.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("release", type=Path)
    args = parser.parse_args()
    # No CUDA initialization is needed for tokenizer/JSON inspection.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(json.dumps(audit(args.result, args.release), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
