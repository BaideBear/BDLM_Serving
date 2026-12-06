"""Export one measured native Optimus cell on n164, never raw output tokens."""
import argparse
import json
from pathlib import Path
import sys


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
    from optimus_gemma_formal import read, sha, verify_smoke
    runtime = read_release(release)["runtime"]
    journal = read(run / "handoff.json")
    if journal["mode"] != "formal":
        raise ValueError("only formal FIFO runs have speed metrics")
    if verify_smoke(release, journal["smoke_gate"]["path"]) != journal["smoke_gate"]:
        raise ValueError("smoke receipt mismatch")
    bs = journal["batch_size"]
    outcome = verify_guard(run, release, bs, journal["gpu"], journal["uuid"])
    payload = read(run / "result.json")
    warm, measured = payload["warmup"], payload["measurement"]
    for phase in (warm, measured):
        check_rows(phase)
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
    }, tokenizer=tokenizer)
    # JSON converts integer histogram keys into strings on disk.
    if json.loads(json.dumps(summary)) != outcome["summary"] or summary["occupancy"]["full_waves"] < 1:
        raise ValueError("reconstructed FIFO summary differs or target occupancy never reached")
    return dict(schema="gemma-serving-audit-v1", method="optimus", status="measured",
                run=run.name, batch_size=bs, measurement_input_sha256=contract.measurement_input_sha256,
                requests=contract.measurement_count, full_waves=summary["occupancy"]["full_waves"],
                decoder_F=summary["decoder_forward_count"], physical_Q=summary["physical_decoder_q"]["total"],
                participations=summary["active_participations"], m2t=summary["m2t_ledger"]["total"],
                delivered_tokens=summary["output_ledger"]["committed_tokens"], seconds=summary["wall_seconds"],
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
