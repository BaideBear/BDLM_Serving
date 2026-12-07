"""Accept a native two-request smoke only when delivery and Q/F/M2T reconcile."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .gpu_handoff import UUID


def audit(root):
    handoff = json.loads((root / "handoff.json").read_bytes())
    report = json.loads((root / "native/result.json").read_bytes())
    receipt = report["run"]
    if not (handoff["ok"] and handoff["gpu_started"] and handoff["holder_restored"]
            and not handoff["restoration_required"] and handoff["exit_code"] == 0
            and handoff["kind"] == "native-smoke"
            and handoff["uuid"] == UUID[handoff["gpu"]] == receipt["gpu_uuid"]
            and receipt["gpu_started"] and receipt["mode"] == "smoke"
            and receipt["status"] == "complete" and receipt["formal"] is False):
        raise ValueError("native smoke or GPU handoff is not qualified")
    smoke, ledger = report["smoke"], report["physical_ledger"]
    plan = receipt["plan"]
    if (plan["block_size"], plan["threshold"], plan["generation_cap"], plan["warmup_count"],
        plan["measurement_count"]) != (32, .90, 512, 256, 2048):
        raise ValueError("native SDAR protocol mismatch")
    ids = plan["measurement_request_ids"][:2]
    if (len(set(ids)) != 2 or smoke["completed_requests"] != 2 or len(smoke["results"]) != 2
            or smoke["request_order"] != ids or set(ids).intersection(plan["warmup_request_ids"])
            or {r["rid"] for r in smoke["results"]} != set(ids)):
        raise ValueError("native smoke roster mismatch")
    rows, edits, participation = Counter(), Counter(), Counter()
    physical = 0
    with (root / "native/physical-ledger.jsonl").open() as trace:
        for line in trace:
            event = json.loads(line)
            if event["unknown_pool_indices"] != 0:
                raise ValueError("unmapped native request")
            if event["record"] == "prompt_forward" and event["physical_q"] == 0:
                continue
            if event["record"] == "physical_forward":
                counts = event["rows_by_seq"]
                if (not counts or not set(counts) <= set(ids) or any(q != 32 for q in counts.values())
                        or sum(counts.values()) != event["physical_q"]):
                    raise ValueError("invalid native forward attribution")
                physical += 1
                rows.update(counts)
                participation.update(counts.keys())
            elif event["record"] == "dllm_scheduler_call":
                counts = event["m2t_by_seq"]
                if (not set(counts) <= set(ids) or any(not 0 <= n <= 32 for n in counts.values())
                        or sum(counts.values()) != event["mask_to_token"]):
                    raise ValueError("invalid native M2T attribution")
                edits.update(counts)
            else:
                raise ValueError("unexpected native ledger event")
    if (dict(rows) != ledger["rows_by_seq"] or dict(edits) != ledger["m2t_by_seq"]
            or (physical, sum(rows.values()), sum(edits.values())) !=
                (ledger["physical_forwards"], ledger["physical_q"], ledger["mask_to_token"])):
        raise ValueError("raw native ledger disagrees with summary")
    for r in smoke["results"]:
        # Older receipts stored already-filtered output IDs.
        delivered = sum(x not in receipt.get("output_special_ids", ()) for x in r["output_ids"])
        if (r["decoder_q"] != ledger["rows_by_seq"][r["rid"]] or r["decoder_q"] != 32*r["decoder_forwards"]
                or r["decoder_forwards"] != participation[r["rid"]]
                or r["decoder_m2t"] != ledger["m2t_by_seq"][r["rid"]]
                or not 0 < r["decoder_m2t"] <= r["decoder_q"]
                or r["committed_tokens"] != delivered or r["stop"] not in ("cap", "eos")):
            raise ValueError("native request ledger mismatch")
    for key, source in (("physical_forwards", "decoder_forwards"), ("physical_q", "decoder_query_rows"),
                        ("mask_to_token", "decoder_m2t")):
        if ledger[key] <= 0 or ledger[key] != smoke[source]:
            raise ValueError(f"native batch {key} mismatch")
    if sum(r["committed_tokens"] for r in smoke["results"]) != smoke["committed_non_special_tokens"]:
        raise ValueError("native delivery mismatch")
    return dict(gpu=handoff["gpu"], requests=2, F=ledger["physical_forwards"],
                Q=ledger["physical_q"], M2T=ledger["mask_to_token"], formal=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(audit(parser.parse_args().run), sort_keys=True))
