"""Recompute SDAR Mixed-Q FIFO metrics and refill coverage from cluster ledgers."""
import argparse
from collections import Counter
import gzip
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path

from .check_fifo_replay import PHASE_SHA
from .gpu_handoff import UUID
from .native_fifo_summary import MEASURE_DIGEST, require
from .qualify_inputs import FROZEN_IDS_SHA256


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def phase_stats(p, bs, ids, specials):
    eos = {151645, 151643}
    require(eos | {151669} <= specials, "unexpected special tokens")
    require(p["request_order"] == ids == [r["rid"] for r in p["results"]]
            and p["completed_requests"] == len(ids) and p["max_active_limit"] == bs,
            "FIFO roster mismatch")
    live = {}
    next_id = delivered = 0
    parts, hist = Counter(), Counter()
    windows = {"pending": Counter(), "all_admitted": Counter()}
    for w in p["dispatches"]:
        added = w["admitted"]
        require(added == ids[next_id:next_id+len(added)], "admission order differs")
        next_id += len(added)
        live.update(dict.fromkeys(added))
        n, q, m = len(live), w["decoder_q"], w["decoder_m2t"]
        require(w["active"] == list(live) and w["decoder_forwards"] == 1
                and w["decoder_participations"] == n and 0 < n <= bs
                and n <= q <= n*64 and 0 <= m <= q, "inconsistent SDAR wave")
        win = windows["pending" if next_id < len(ids) else "all_admitted"]
        win.update(F=1, full=int(n == bs), Q=q, M2T=m, participations=n)
        hist[n] += 1
        parts.update(live.keys())
        for rid in w["completed"]:
            require(rid in live, "completion not in live roster")
            del live[rid]
    require(not live and next_id == len(ids), "did not drain entire FIFO")
    for r in p["results"]:
        tokens = r["output_ids"]
        ends = [i for i, t in enumerate(tokens) if t in eos]
        require(0 < len(tokens) <= 512 and
                ((r["stop"] == "eos" and ends == [len(tokens)-1]) or
                 (r["stop"] == "cap" and not ends and len(tokens) == 512)),
                "output differs from first EOS or cap")
        ordinary = sum(t not in specials for t in tokens)
        require(ordinary == r["committed_tokens"] and parts[r["rid"]] == r["decoder_forwards"],
                "per-request delivery or participation mismatch")
        delivered += ordinary
    total = windows["pending"] + windows["all_admitted"]
    f, q, m, n = (total[k] for k in ("F", "Q", "M2T", "participations"))
    require((f, q, m, n, delivered) ==
            (p["decoder_forwards"], p["decoder_query_rows"], p["decoder_m2t"],
             p["decoder_request_participations"], p["committed_non_special_tokens"])
            and (q, m) == tuple(sum(r[k] for r in p["results"]) for k in ("decoder_q", "decoder_m2t"))
            and hist == {int(k): v for k, v in p["decoder_occupancy_histogram"].items()},
            "wave/request/phase totals disagree")
    wall = p["wall_seconds"]
    require(isfinite(wall) and wall > 0, "invalid elapsed time")
    return dict(F=f, M2T=m, Q=q, request_participations=n, delivered=delivered,
                wall_seconds=wall, TPF=m/f, q_per_forward=q/f, tokens_per_second=delivered/wall,
                mean_decoder_width=n/f, full_forwards=hist[bs], windows=windows)


def summarize(run, bs, margin):
    folder = run / "mixedq-fifo"
    hand = json.loads((run / "handoff.json").read_bytes())
    rec = json.loads((folder / "receipt.json").read_bytes())
    require(hand["kind"] == "mixedq-fifo" and hand["ok"] and hand["gpu_started"]
            and hand["holder_restored"] and not hand["restoration_required"] and hand["exit_code"] == 0
            and UUID[hand["gpu"]] == hand["uuid"] == rec["gpu"], "incomplete GPU handoff")
    require(rec["status"] == "complete" and rec["gpu_executed"] and rec["batch_size"] == bs
            and rec["headroom_percent"] == margin and rec["inputs"]["ordered_ids_sha256"] == FROZEN_IDS_SHA256,
            "unexpected policy or inputs")
    hashes = {}
    for key, filename in (("timing", "time.json"), ("atlas", "atlas.json"), ("gains", "gains.npz")):
        hashes[key] = digest(run.parent / filename)
        require(hashes[key] == rec[key+"_sha256"], "changed policy input: "+key)
    for phase, prefix, count in (("warmup", "warm", 256), ("measurement", "measure", 2048)):
        require(rec["replay"][phase] == dict(count=count, sha256=PHASE_SHA[phase]), "wrong replay")
        archive = folder / (phase+".json.gz")
        with gzip.open(archive, "rt") as f:
            p = json.load(f)
        stats = phase_stats(p, bs, [f"sdar-fifo-{prefix}-{i:05d}" for i in range(count)],
                            set(rec["output_special_ids"]))
        if phase == "measurement":
            require(p["input_manifest_sha256"] == MEASURE_DIGEST, "unexpected measurement manifest")
    return dict(method="mixedq", batch=bs, engine_limit=bs, headroom_percent=margin,
                measured_requests=count, policy_sha256=hashes, raw_ledger_sha256=digest(archive),
                measurement_input_sha256=MEASURE_DIGEST, run=run.name, **stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("batch", type=int, choices=(16, 32, 64, 128, 256))
    cli.add_argument("--margin", type=int, default=10)
    args = cli.parse_args()
    print(json.dumps(summarize(args.run, args.batch, args.margin), sort_keys=True))
