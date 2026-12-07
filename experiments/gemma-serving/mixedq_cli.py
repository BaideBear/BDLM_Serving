"""Packed Gemma Mixed-Q serving; the single-request response surface is read-only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import traceback

from .fifo_contract import GEMMA_IDS_SHA, build_fifo_contract, load_extension90_snapshot
from .native_fifo import NativeRequest, run_fifo
from .timing_inputs import checked

ATLAS_SHA = "a20e081d2e6b186b4e75b5e51cca683bd57e21efbadac57efa72d83da9ed46db"
INDEX_SHA = "a90ddb595f59dd41273b7bf6e970a576257b587fba385596f29d150c4b5dcb65"
TIME_SHA = "c3c1016e7abd43877606b583b85c45aa72ea4148a30ed93dac03ca3c301b3515"


def save(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    tmp.replace(path)


def margin_policy(db, batch, percent):
    from .mixedq_policy import EdgeR2Policy
    if percent not in (0, 10, 20, 30):
        raise ValueError(f"unsupported headroom percentage: {percent}")
    return EdgeR2Policy(db, batch, arm="control" if percent == 0 else "include_zero",
                        latency_margin=percent / 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=int, choices=(2, 4, 8, 16, 32, 64))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--headroom-percent", type=int, choices=(0, 10, 20, 30),
                        default=os.environ.get("GEMMA_HEADROOM_PERCENT", "10"))
    args = parser.parse_args()
    pilot = os.environ.get("GEMMA_FIFO_PILOT") == "1"
    first_block_full = os.environ.get("GEMMA_FIRST_BLOCK_FULL", "0") == "1"
    inputs = Path(os.environ["GEMMA_SERVING_INPUTS"])
    from bdlm_serving.methods.t2t.mud_response import MUDResponse
    from .mixedq_policy import StaticTimeDB
    from .mixedq_fifo import MixedQBackend
    from integrations.sglang.gemma_runner import open_gemma_runner
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
    from transformers import AutoProcessor
    import torch

    stage = "setup"
    try:
        atlas = MUDResponse(json.loads(checked(inputs / "response-gemma.json", ATLAS_SHA)),
                            model="gemma", index_sha256=INDEX_SHA)
        time_input = json.loads(checked(inputs / "timing-gemma.json", TIME_SHA))
        from tools.mixedq_timedb_profile import ROW_LIMIT
        db = StaticTimeDB(time_input["samples"], runtime_row_limit=ROW_LIMIT,
                          blocked=time_input["blocked"])
        tasks, source_sha = load_extension90_snapshot(os.environ["WORKLOAD_CORPUS"])
        ckpt = Path(os.environ["CHECKPOINT"])
        tok = AutoProcessor.from_pretrained(ckpt, local_files_only=True).tokenizer
        contract = build_fifo_contract(tasks, tok, batch_size=args.batch, corpus_manifest_sha256=source_sha)
        sequence = [r.input_ids for r in contract.measurement_requests[:90]]
        if sha256(json.dumps(sequence, separators=(",", ":")).encode()).hexdigest() != GEMMA_IDS_SHA:
            raise ValueError("input IDs differ from the qualified Gemma text fixture")
        span = max(len(r.input_ids) + r.max_new_tokens for r in contract.measurement_requests)
        stage = "model_load"
        from integrations.sglang.gemma_runner_probe import check_environment
        check_environment(ckpt, Path(os.environ["SGLANG_CHECKOUT"]))
        with open_gemma_runner(ckpt, route=GemmaAttentionRoute("flashinfer_fa2", "sglang_triton")) as runner:
            bank = runner.model._packed_decoder
            bank.logit_storage, bank.conditioning_chunk_rows = "shared", 256
            bank.reuse_canonical_plan = bank.share_encoder_requirements = True
            backend = MixedQBackend(runner, max_active=args.batch, span=span,
                                    special_ids=tok.all_special_ids, atlas=atlas, first_block_full=first_block_full,
                                    policy=margin_policy(db, args.batch, args.headroom_percent))
            try:
                for stage, rows in [("warmup", contract.warmup_requests),
                                    ("measurement", contract.measurement_requests)]:
                    if pilot:
                        rows = rows[:2 if stage == "warmup" else args.batch + 1]
                    backend.policy = margin_policy(db, args.batch, args.headroom_percent)
                    backend.offers.clear()
                    backend.planning.clear()
                    queue = [NativeRequest(r.rid, r.input_ids, r.seed, r.max_new_tokens) for r in rows]
                    print(f"{stage}: {len(queue)} requests; BS{args.batch}", flush=True)
                    with torch.inference_mode():
                        result = run_fifo(queue, backend, max_active=args.batch)
                    ledger = backend.planning
                    if first_block_full and (ledger["request_first_blocks"] != len(queue)
                                             or ledger["first_rows"] != 256 * ledger["first_blocks"]):
                        raise RuntimeError("incomplete first-block accounting")
                    if (ledger["waves"] != result["decoder_forwards"] or
                            ledger["base_rows"] + ledger["additional_rows"] != result["decoder_query_rows"]):
                        raise RuntimeError("planner rows or wave count differ from the physical decoder ledger")
                    result.update(status="pilot_complete" if pilot else "complete", phase=stage,
                                  formal_finite_fifo=not pilot, offers=dict(backend.offers),
                                  planning=dict(backend.planning), policy_arm=backend.policy.arm,
                                  latency_margin=backend.policy.latency_margin,
                                  time_sha256=TIME_SHA, response_sha256=ATLAS_SHA,
                                  contract_sha256=contract.contract_sha256,
                                  measurement_input_sha256=contract.measurement_input_sha256)
                    save(args.out.with_name(f"{args.batch}-{stage}.json"), result)
            finally:
                backend.close()
        save(args.out, dict(status=result["status"], measured_requests=len(queue),
                            wall_seconds=result["wall_seconds"]))
    except Exception as e:
        oom = isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()
        save(args.out, dict(status="oom_excluded" if oom else "failed", stage=stage,
                            error=repr(e), traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
