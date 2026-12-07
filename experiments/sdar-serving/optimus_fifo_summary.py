"""Audit completed SDAR Optimus FIFO measurements independently of the runner."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .gpu_handoff import UUID
from .native_contract import GENERATION_EOS_IDS
from .native_fifo_summary import require
from .qualify_inputs import FROZEN_IDS_SHA256


def summarize(run, bs):
    h = json.loads((run / "handoff.json").read_bytes())
    raw = (run / "optimus.json").read_bytes()
    p = json.loads(raw)
    require(h["kind"] == "optimus-fifo" and h["ok"] and h["gpu_started"]
            and h["holder_restored"] and not h["restoration_required"]
            and h["exit_code"] == 0 and UUID[h["gpu"]] == h["uuid"] == p["device_uuid"],
            "incomplete formal GPU handoff")
    require(p["status"] == "run" and p["batch_size"] == bs, "wrong run mode or concurrency")
    frozen = p["frozen_inputs"]
    require((frozen["ordered_ids_sha256"], frozen["output_cap"], frozen["seed"], frozen["count"])
            == (FROZEN_IDS_SHA256, 512, 20261206, 90), "different frozen workload")
    a = p["phase"]
    engine_limit, client_limit = p.get("engine_limit", bs), p.get("client_limit", bs)
    require(engine_limit == bs and bs <= client_limit <= 2 * bs and a["batch_size"] == client_limit,
            "unexpected engine/client concurrency")
    require(a["phase"] == "measurement" and a["fifo_admission_ok"] and a["m2t_complete"]
            and not a["runner_errors"] and a["reconciliation"]["ok"], "invalid timed phase")
    roster = [f"sdar-fifo-measure-{i:05d}" for i in range(2048)]
    for phase, ids, receipt in (("measurement", roster, a["receipt"]),
                                ("warmup", [f"sdar-fifo-warm-{i:05d}" for i in range(256)],
                                 p["warmup_receipt"])):
        require(receipt["phase"] == phase and receipt["status"] == "complete"
                and receipt["separate"] and receipt["rids"] == ids and receipt["requests"] == len(ids),
                f"invalid {phase} FIFO receipt")
    require(a["planned"] == a["admitted"] == roster and sorted(a["finished"]) == roster,
            "timed request roster mismatch")
    paid, edits, parts = Counter(), Counter(), Counter()
    waves = a["waves"]
    for w in waves:
        groups = w["groups"]
        require(0 < len(groups) == w["active"] <= bs and len({g["rid"] for g in groups}) == len(groups)
                and all(g["q"] > 0 and g["m2t"] >= 0 for g in groups)
                and w["q"] == sum(g["q"] for g in groups)
                and w["m2t"] == sum(g["m2t"] for g in groups), "invalid physical forward")
        for g in groups:
            rid = g["rid"]
            paid[rid] += g["q"]
            edits[rid] += g["m2t"]
            parts[rid] += 1
    rows = a["requests"]
    require(set(parts) == set(roster) and sorted(r["rid"] for r in rows) == roster,
            "decoder or output request coverage differs from measured roster")
    eos_ids = set(frozen["generation_eos_ids"])
    require(eos_ids == set(GENERATION_EOS_IDS), "different generation EOS configuration")
    delivered = stream_tokens = suffix_requests = eos_seen = later_block_requests = 0
    for r in rows:
        rid = r["rid"]
        raw_ids = r["raw_output_ids"]
        audit = r["delivery_audit"]
        specials = set(audit["special_ids_applied"])
        require((paid[rid], edits[rid], parts[rid]) == (r["decoder_q"], r["m2t"], r["decoder_forwards"])
                and not r["error"] and len(raw_ids) <= 512 and r["cap_exact"]
                and r["finish_reason"] in ("eos", "length")
                and (r["finish_reason"] != "length" or len(raw_ids) == 512)
                and r["output_ids"] == [t for t in raw_ids if t not in specials]
                and r["output_tokens"] == len(r["output_ids"]), f"invalid request {rid}")
        require(eos_ids <= specials and r["stream_semantics"] == "incremental",
                f"invalid stream contract {rid}")
        stop = next((i for i, token in enumerate(raw_ids) if token in eos_ids), len(raw_ids))
        valid = sum(token not in specials for token in raw_ids[:stop])
        eos_seen += int(stop < len(raw_ids))
        stream_tokens += r["output_tokens"]
        suffix_requests += int(valid < r["output_tokens"])
        later_block_requests += int(any(token not in specials for token in raw_ids[stop+32:]))
        delivered += valid
    f, m, q, n = len(waves), sum(edits.values()), sum(paid.values()), sum(parts.values())
    w, packed = a["window"], a["packed_model_audit"]
    require((f, m, q) == (w["decoder_forwards"], w["m2t_total"], w["decoder_rows"])
            == (packed["decoder_forwards"], packed["m2t"], packed["decoder_rows"])
            and q + packed["prompt_rows"] == packed["packed_model_rows"], "model/phase mismatch")
    seconds = (w["ended_ns"] - w["started_ns"]) / 1e9
    require(seconds > 0 and math.isclose(seconds, w["wall_seconds"]), "invalid timed interval")
    return dict(method="optimus_ibs", batch=bs, measured_requests=len(rows), delivered=delivered,
                delivery_basis="non_special_before_first_generation_eos",
                stream_non_special_tokens=stream_tokens, requests_with_visible_eos=eos_seen,
                requests_with_post_eos_non_special=suffix_requests,
                requests_with_non_special_at_least_one_block_past_eos=later_block_requests,
                post_eos_non_special_tokens=stream_tokens-delivered,
                F=f, M2T=m, Q=q, request_participations=n, wall_seconds=seconds, TPF=m/f,
                tokens_per_second=delivered/seconds, mean_q=q/n, run=run.name,
                engine_limit=engine_limit, client_limit=client_limit, q_per_forward=q/f,
                mean_decoder_width=n/f, full_forwards=sum(w["active"] == bs for w in waves),
                ordered_prompt_ids_sha256=FROZEN_IDS_SHA256, result_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("batch", type=int, choices=(16, 32, 64, 128, 256))
    args = cli.parse_args()
    print(json.dumps(summarize(args.run, args.batch), sort_keys=True))
