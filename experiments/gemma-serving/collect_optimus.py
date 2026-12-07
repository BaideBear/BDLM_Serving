"""Export a measured native Optimus cell or a verified CUDA OOM, without token logs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys


def refill_diagnostic(phase):
    """Native physical occupancy vs. time with BS clients in flight; not a speed result."""
    check_rows(phase)
    bs = phase["batch_size"]
    pending, drain = Counter(), Counter()
    for w in phase["waves"]:
        hist = pending if w["work_remaining_after"] > 0 else drain
        hist[w["active"]] += 1
    events = Counter()
    start, stop = (phase["window"][k] for k in ("started_ns", "ended_ns"))
    for r in phase["requests"]:
        a, f = r["arrival_ns"], r["finish_ns"]
        if not start <= a <= f <= stop:
            raise ValueError("client lifetime outside measurement window")
        events[a] += 1
        events[f] -= 1
    active, last, full_ns = 0, start, 0
    for t, delta in sorted(events.items()):
        full_ns += (t - last) if active == bs else 0
        active += delta
        if not 0 <= active <= bs:
            raise ValueError("client concurrency outside declared range")
        last = t
    if active or stop <= start:
        raise ValueError("incomplete client timing")
    return dict(batch_size=bs, requests=len(phase["requests"]),
                client_full_wall_fraction=full_ns/(stop-start),
                queued_forward_hist=dict(sorted(pending.items())),
                no_queue_forward_hist=dict(sorted(drain.items())),
                partial_while_queued=sum(n for k, n in pending.items() if k < bs))


def verified_oom(run, expected, journal, read, sha):
    terminal = read(run / "formal-guard-receipt.json")
    outcome = read(run / "formal-outcome.json")
    if any(obj.get(k) != v for obj in (terminal, outcome, journal) for k, v in expected.items()):
        raise ValueError("OOM evidence belongs to a different batch or release")
    if not (journal.get("ok") is False and journal.get("holder_restored") is True
            and journal.get("restoration_required") is False and journal.get("gpu_started") is True
            and type(journal.get("formal_exit_code")) is int and journal["formal_exit_code"] > 0
            and terminal.get("status") == "failed" and terminal.get("holder_restored") is True
            and terminal.get("backend_launched") is True and terminal.get("formal_result") is False
            and outcome.get("status") == "oom" and outcome.get("oom_witnessed") is True
            and outcome.get("exception_type") in ("torch.OutOfMemoryError", "torch.cuda.OutOfMemoryError")
            and outcome.get("formal_result") is False and outcome.get("packed_observer") is False):
        raise ValueError("not a witnessed native formal CUDA OOM with verified restoration")
    stage = outcome["stage"]
    names = ["handoff.json", "formal-outcome.json"]
    if stage in ("warmup", "measurement"):
        name = f"{stage}-receipt.json"
        phase = read(run / name)
        if (any(phase.get(k) != v for k, v in expected.items()) or phase.get("phase") != stage
                or any(phase.get(k) != outcome[k] for k in ("status", "oom_witnessed", "exception_type"))
                or terminal["phases"][stage]["terminal_status"] != "oom"):
            raise ValueError("phase does not corroborate OOM")
        names.append(name)
    elif stage not in ("device_initialization", "setup"):
        raise ValueError("unexpected OOM stage")
    if any(terminal["files"].get(name) != sha(run / name) for name in names):
        raise ValueError("formal OOM evidence changed")
    return dict(schema="gemma-serving-audit-v1", method="optimus", status="oom",
                batch_size=expected["batch_size"], stage=stage, run=run.name,
                release_sha256=expected["release_sha256"], failure_sha256=sha(run / "formal-outcome.json"))


def check_rows(phase):
    waves = phase["waves"]
    if not (waves and phase["physical_forwards"] == len(waves)
            and phase["physical_q_total"] == sum(w["decoder_q"] for w in waves)
            and phase["m2t_complete"] and phase["reconciliation"]["ok"]):
        raise ValueError("incomplete physical decoder ledger")
    for w in waves:
        groups = w["groups"]
        if (not groups or not w["rows_agree"] or w["physical_forward"] != 1
                or len(groups) != w["active"] or len({g["rid"] for g in groups}) != len(groups)
                or sum(g["q"] for g in groups) != w["decoder_q"]
                or any(g["q_source"] != "decoder_ownership" and
                       not (len(groups) == 1 and g["q_source"] == "single_request_wave")
                       for g in groups)):
            raise ValueError("missing or inconsistent per-request native decoder row ownership")


def collect(release, run):
    # Import the validators from the exact release that produced this result.
    sys.path.insert(0, str(release / "repo/experiments/gemma-serving"))
    from optimus_gemma_smoke_bootstrap import read_release
    from optimus_gemma_formal_matrix import verify_guard
    from optimus_gemma_formal import binding, read, sha, verify_smoke
    runtime = read_release(release)["runtime"]
    journal = read(run / "handoff.json")
    if journal["mode"] != "formal":
        raise ValueError("only formal FIFO runs have speed metrics")
    if verify_smoke(release, journal["smoke_gate"]["path"]) != journal["smoke_gate"]:
        raise ValueError("smoke receipt mismatch")
    bs = journal["batch_size"]
    if journal.get("ok") is False:
        return verified_oom(run, binding(release, bs, "formal"), journal, read, sha)
    outcome = verify_guard(run, release, bs, journal["gpu"], journal["uuid"])
    payload = read(run / "result.json")
    warm, measured = payload["warmup"], payload["measurement"]
    from optimus_lmdeploy_cli import audit_gemma_stops, gemma_stop_ids
    stops = gemma_stop_ids(Path(runtime["checkpoint"]))
    for phase in (warm, measured):
        check_rows(phase)
        expected_stop_audit = audit_gemma_stops(phase["requests"], stops)
        if any(phase["generation_stop_audit"].get(k) != v for k, v in expected_stop_audit.items()):
            raise ValueError("raw EOS evidence disagrees with phase audit")
    sys.path.insert(1, str(release / "repo"))
    from fifo_contract import summarize_fifo_result
    from qualify_inputs import load_frozen_contract
    from transformers import AutoProcessor

    contract = load_frozen_contract(Path(runtime["corpus"]), runtime["checkpoint"], bs)
    if (contract.warmup_count, contract.measurement_count) != (256, 2048):
        raise ValueError("not the frozen serving workload")
    if contract.measurement_input_sha256 != "4025003d89f6c011ec7fdf45ae1465e392ef2bda923d507cc1fd7eacdaa4fdcf":
        raise ValueError("measurement input mismatch")
    tokenizer = AutoProcessor.from_pretrained(runtime["checkpoint"], local_files_only=True).tokenizer
    if set(payload["special_ids"]["ids"]) != set(tokenizer.all_special_ids):
        raise ValueError("recorded tokenizer special IDs differ")
    summary = summarize_fifo_result(contract, {
        "status": "complete", "batch_size": bs, "contract_sha256": contract.contract_sha256,
        "started_monotonic_ns": measured["window"]["started_ns"],
        "finished_monotonic_ns": measured["window"]["ended_ns"],
        "warmup": warm["receipt"], "waves": measured["waves"], "requests": measured["requests"],
        "client_dispatches": measured["client_dispatches"],
    }, tokenizer=tokenizer, occupancy_basis="max_live_requests")
    # JSON converts integer histogram keys into strings on disk.
    if json.loads(json.dumps(summary)) != outcome["summary"] or summary["occupancy"]["full_waves"] < 1:
        raise ValueError("reconstructed FIFO summary differs or target occupancy never reached")
    return dict(schema="gemma-serving-audit-v1", method="optimus", status="measured",
                run=run.name, batch_size=bs, measurement_input_sha256=contract.measurement_input_sha256,
                requests=contract.measurement_count, full_waves=summary["occupancy"]["full_waves"],
                decoder_F=summary["decoder_forward_count"], physical_Q=summary["physical_decoder_q"]["total"],
                participations=summary["active_participations"], m2t=summary["m2t_ledger"]["total"],
                delivered_tokens=summary["output_ledger"]["committed_tokens"], seconds=summary["wall_seconds"],
                occupancy=summary["occupancy"], refill=refill_diagnostic(measured),
                tpf=summary["m2t_ledger"]["per_decoder_forward"], mean_q=summary["physical_decoder_q"]["q_per_active"],
                tokens_per_second=summary["output_ledger"]["committed_tokens_per_second"],
                native_batch_rows_verified=True, result_sha256=outcome["result_sha256"],
                warmup_sha256=sha(run / "warmup-receipt.json"), release_sha256=sha(release / "release.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    print(json.dumps(collect(args.release.resolve(strict=True), args.run.resolve(strict=True))))
