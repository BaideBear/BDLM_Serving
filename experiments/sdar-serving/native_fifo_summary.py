"""Recompute a native SDAR baseline point from the frozen roster and raw GPU ledger."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .gpu_handoff import UUID

MEASURE_DIGEST = "9b8e99ac34f8206307da40f389c3a5a615f782d7c58d4fc7b5b58d81ca8b96b2"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def summarize(run, batch):
    handoff = json.loads((run / "handoff.json").read_bytes())
    data = json.loads((run / "native/result.json").read_bytes())
    rec = data["run"]
    engine_limit = rec.get("engine_limit", batch)
    client_limit = rec.get("client_limit", batch)
    require(engine_limit == batch and batch <= client_limit <= 2 * batch,
            "unexpected engine/client concurrency")
    require(handoff["kind"] == "native-fifo" and handoff["ok"] and handoff["gpu_started"]
            and handoff["holder_restored"] and not handoff["restoration_required"]
            and handoff["exit_code"] == 0 and UUID[handoff["gpu"]] == handoff["uuid"] == rec["gpu_uuid"],
            "incomplete GPU handoff")
    require(rec["mode"] == "fifo" and rec["formal"] and rec["status"] == "complete", "not formal")
    plan, phases = rec["plan"], ("warmup", "measurement")
    require((plan["algorithm"], plan["block_size"], plan["threshold"], plan["generation_cap"],
             plan["warmup_count"], plan["measurement_count"]) == ("LowConfidence", 32, .9, 512, 256, 2048),
            "native protocol changed")
    require(plan["measurement_input_sha256"] == MEASURE_DIGEST, "different timed FIFO inputs")
    specials = set(rec["output_special_ids"])
    group, paid, edits, parts, forwards = {}, Counter(), Counter(), Counter(), Counter()
    for phase, prefix, count in zip(phases, ("warm", "measure"), (256, 2048)):
        ids = [f"sdar-fifo-{prefix}-{i:05d}" for i in range(count)]
        p = data[phase]
        require(ids == plan[f"{phase}_request_ids"] == p["request_order"] == [r["rid"] for r in p["results"]]
                and p["completed_requests"] == count and p["max_active_limit"] == client_limit
                and p["input_manifest_sha256"] == plan[f"{phase}_input_sha256"], f"invalid {phase} roster")
        group.update(dict.fromkeys(ids, phase))
    digest = hashlib.sha256()
    with (run / "native/physical-ledger.jsonl").open("rb") as src:
        for line in src:
            digest.update(line)
            e = json.loads(line)
            kind = e["record"]
            require(e["unknown_pool_indices"] == 0, "unmapped requests")
            if kind == "prompt_forward":
                require(e["physical_q"] == 0 and not e["rows_by_seq"], "prompt decoder charge")
            elif kind == "physical_forward":
                q = e["rows_by_seq"]
                require(q and len(q) <= batch and len(q) == e["active_requests"] and
                        all(n == 32 for n in q.values()) and sum(q.values()) == e["physical_q"],
                        "native B32 physical accounting mismatch")
                owners = {group[rid] for rid in q}
                require(len(owners) == 1, "forward mixed the two measured phases")
                forwards[owners.pop()] += 1
                parts.update(q.keys())
                paid.update(q)
            elif kind == "dllm_scheduler_call":
                changes = e["m2t_by_seq"]
                require(changes.keys() <= group.keys() and sum(changes.values()) == e["mask_to_token"]
                        and all(0 <= n <= 32 for n in changes.values()), "invalid native M2T")
                edits.update(changes)
            else:
                raise ValueError(f"unknown ledger event {kind}")
    for phase in phases:
        p = data[phase]
        output = 0
        for r in p["results"]:
            rid = r["rid"]
            require((paid[rid], edits[rid], parts[rid]) ==
                    (r["decoder_q"], r["decoder_m2t"], r["decoder_forwards"]), "mismatched request")
            ids = r["output_ids"]
            n = sum(x not in specials for x in ids)
            require(n == r["committed_tokens"] and r["stop"] in ("eos", "cap")
                    and len(ids) <= 512 and (r["stop"] != "cap" or len(ids) == 512), "invalid delivery")
            output += n
        rows, m2t, part = (sum(c[rid] for rid in p["request_order"]) for c in (paid, edits, parts))
        f, sec = forwards[phase], p["wall_seconds"]
        require((f, rows, m2t, part, output) == (p["decoder_forwards"], p["decoder_query_rows"],
                p["decoder_m2t"], p["decoder_request_participations"], p["committed_non_special_tokens"])
                and math.isfinite(sec) and sec > 0 and f > 0 and part > 0, "phase metric mismatch")
    return dict(method="sglang_native", batch=batch, measured_requests=len(p["results"]),
                wall_seconds=sec, F=f, M2T=m2t, Q=rows, request_participations=part,
                delivered=output, TPF=m2t/f, tokens_per_second=output/sec, mean_q=rows/part,
                engine_limit=engine_limit, client_limit=client_limit, q_per_forward=rows/f,
                mean_decoder_width=part/f,
                full_forwards=p["decoder_occupancy_histogram"].get(str(batch), 0),
                measurement_input_sha256=MEASURE_DIGEST, raw_ledger_sha256=digest.hexdigest(),
                source_contract_sha256=rec["source_contract_sha256"], run=run.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("batch", type=int, choices=(16, 32, 64, 128, 256))
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.batch), sort_keys=True))
