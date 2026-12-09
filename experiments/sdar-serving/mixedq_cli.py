"""Run the registered SDAR SGLang Mixed-Q finite FIFO on a guarded H800."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

from . import budget_wave, mixedq_fifo, policy_timing, qualify_inputs
from .check_fifo_replay import PHASE_SHA


BATCHES = (16, 32, 64, 128, 256)


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def load_inputs(a):
    from bdlm_serving.runtime.mixedq_gain_table import GainTable

    if digest(a.gains) != a.gains_sha256:
        raise ValueError("SDAR gain table digest mismatch")
    gains = GainTable(a.gains, atlas_sha256=a.atlas_sha256, block_size=32,
                      offers=policy_timing.OFFERS, model="sdar")
    if any(gains.get(32, 32, 0, q) is None for q in policy_timing.OFFERS):
        raise ValueError("SDAR gain table lacks a budget, including conditional Q64")
    db = policy_timing.load_policy_time(a.timing, a.timing_sha256)
    timing = json.loads(a.timing.read_bytes())
    if a.batch not in timing["required_batches"] or not db.slice_for(a.batch).points:
        raise ValueError("requested concurrency lacks a qualified SDAR timing slice")
    frozen, inputs = qualify_inputs._qualify(a.corpus, a.checkpoint, a.reference)
    cfg = json.loads((a.checkpoint/"config.json").read_bytes())
    if policy_timing.fingerprint(cfg) != timing["runtime"]["checkpoint_config"]:
        raise ValueError("timing table and serving checkpoint differ")
    return gains, db, frozen, inputs, cfg


def metrics(result):
    forwards = result["decoder_forwards"]
    rows = result["decoder_query_rows"]
    m2t = result["decoder_m2t"]
    count = result["decoder_request_participations"]
    delivered = result["committed_non_special_tokens"]
    wall = result["wall_seconds"]
    if (min(forwards, rows, count, wall) <= 0 or not 0 <= m2t <= rows
            or sum(r["decoder_m2t"] for r in result["results"]) != m2t
            or sum(r["decoder_q"] for r in result["results"]) != rows
            or sum(r["decoder_forwards"] for r in result["results"]) != count
            or sum(result["decoder_occupancy_histogram"].values()) != forwards
            or sum(int(n)*v for n, v in result["decoder_occupancy_histogram"].items()) != count
            or sum(r["committed_tokens"] for r in result["results"]) != delivered):
        raise ValueError("inconsistent SDAR throughput ledger")
    return dict(completed=result["completed_requests"], decoder_forwards=forwards,
                decoder_q=rows, decoder_m2t=m2t, decoder_request_participations=count,
                delivered_non_special=delivered, wall_seconds=wall,
                tpf=m2t/forwards, delivered_tokens_per_second=delivered/wall,
                actual_q_per_participation=rows/count,
                input_manifest_sha256=result["input_manifest_sha256"],
                occupancy=result["decoder_occupancy_histogram"], truncations=result["truncations"])


def check_replay(frozen):
    from .native_fifo import canonical_sha256
    out = {}
    for phase, count in (("warmup", 256), ("measurement", 2048)):
        rows = [[r.rid, r.input_ids, r.seed, r.max_new_tokens]
                for r in mixedq_fifo.phase_plan(frozen, phase)]
        fingerprint = canonical_sha256(rows)
        if len(rows) != count or fingerprint != PHASE_SHA[phase]:
            raise ValueError(f"SDAR {phase} FIFO differs from the frozen replay")
        out[phase] = dict(count=count, sha256=fingerprint)
    return out


def store(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")
    tmp.replace(path)


def run(a):
    from tools import mixedq_llada_runner as srt

    gains, db, frozen, inputs, cfg = load_inputs(a)
    checkout = srt.check_checkout(a.checkout, require_transport=True)
    def factory():
        return budget_wave.make_policy(db, a.batch, margin_percent=a.headroom_percent)
    report = dict(schema="sdar-sglang-mixedq-ledger-v1", status="checked", gpu_executed=False,
                  batch_size=a.batch, headroom_percent=a.headroom_percent, decoder_attention="flashinfer_fa2",
                  inputs=inputs, replay=check_replay(frozen), gains_sha256=a.gains_sha256, atlas_sha256=a.atlas_sha256,
                  timing_sha256=a.timing_sha256, soft_target_q=factory().row_target)
    if a.mode == "check":
        return report
    if (not a.allow_gpu or os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != "mixedq_sdar_models"):
        raise ValueError("expected a guarded SDAR FIFO and its SGLang model plugin")
    import torch
    from .gpu_handoff import verify_device
    report["gpu"] = verify_device(int(os.environ.get("SDAR_PHYSICAL_GPU", "-1")))
    a.output.mkdir(exist_ok=False, parents=True)
    stage = "model_load"
    try:
        from transformers import AutoTokenizer
        from bdlm_serving.runtime.mixedq_request_srt import _Driver

        tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True, trust_remote_code=True)
        report["output_special_ids"] = sorted(set(tokenizer.all_special_ids) |
                                              set(frozen.generation_eos_ids) | {frozen.mask_id})
        def save_phase(phase, result):
            nonlocal stage
            summary = metrics(result)
            # Full physical and per-request ledgers stay on the cluster, outside timing.
            with gzip.open(a.output / (phase+".json.gz"), "xt", encoding="utf8", compresslevel=1) as f:
                json.dump(result, f, separators=(",", ":"), allow_nan=False)
            store(a.output / (phase+"-summary.json"), summary)
            stage = "measurement" if phase == "warmup" else "drain_complete"
            return summary

        def exercise(runner, config, runner_report, bind):
            nonlocal stage
            driver = _Driver(runner, config, bind, {}, schedule_transport=True, frozen=True, audit_kv=False,
                             single_schedule_plan=True, backend="flashinfer_fa2", prefill_backend="sglang_triton",
                             prefill_max_requests=16,
                             reuse_slot_entries=os.environ.get("SDAR_REUSE_SLOT_ENTRIES") == "1")
            backend = mixedq_fifo.MixedQBackend(driver, factory(), gains, device=runner.device,
                                                special_ids=tokenizer.all_special_ids,
                                                synchronize=lambda: torch.cuda.synchronize(runner.device))
            stage = "warmup"
            report["gpu_executed"] = True
            report["fifo"] = backend.run(frozen, policy_factory=factory, finish_phase=save_phase)

        a.benchmark = False
        runner_report = {}
        # Same request-count pool rule as the LLaDA FIFO; slots are leased as needed.
        srt.run(a, cfg, runner_report, checkout, exercise_loaded=exercise,
                max_requests=a.batch, max_tokens=a.batch*(frozen.longest+frozen.output_cap)+32,
                model_identity=("SDARForCausalLM", "mixedq_sdar_models.sdar"))
        report.update(status="complete", runner=runner_report)
    except Exception as exc:
        report.update(status="oom" if isinstance(exc, torch.OutOfMemoryError) else "failed",
                      stage=stage, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        store(a.output/"receipt.json", report)
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("timing", "gains", "checkpoint", "checkout", "corpus", "reference", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("timing", "gains", "atlas"):
        p.add_argument("--"+name+"-sha256", required=True)
    p.add_argument("--batch", type=int, choices=BATCHES, required=True)
    p.add_argument("--headroom-percent", type=int, choices=(0, 10, 20, 30), default=10)
    p.add_argument("--mode", choices=("check", "run"), default="check")
    p.add_argument("--device", choices=("cuda:0",), default="cuda:0")
    p.add_argument("--allow-gpu", action="store_true")
    return p.parse_args(argv)


def main():
    print(json.dumps(run(parse_args()), allow_nan=False))


if __name__ == "__main__":
    main()
