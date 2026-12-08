"""Compare complete old/new GSM8K runs without touching the inference process."""
import argparse
from collections import Counter
import json
from pathlib import Path


def compare(dirs):
    receipts = [json.loads((d / "receipt.json").read_bytes()) for d in dirs]
    for r in receipts:
        if not (r["status"] == "complete" and r["outputs_exported"] and r["batch"] == 16
                and r["unique_count"] == 1319 and r["cap"] == 512
                and r["summary"]["warmup"]["completed_requests"] == 256
                and r["summary"]["measurement"]["completed_requests"] == 1328):
            raise ValueError("incompatible or incomplete SDAR BS16 run")
    if [r["arm"] for r in receipts] != ["native", "mixedq", "mixedq"]:
        raise ValueError("expected native, old Mixed-Q, sealed Mixed-Q")
    for k in ("timing_sha256", "gains_sha256", "headroom_percent", "atlas_sha256"):
        if receipts[1][k] != receipts[2][k]:
            raise ValueError(f"changed Mixed-Q setting: {k}")
    rows = [[json.loads(line) for line in (d / "outputs.jsonl").read_bytes().splitlines()] for d in dirs]
    ref = sorted(rows[0], key=lambda row: row["ordinal"])
    identity = ("ordinal", "task_id", "queue_index", "seed", "first_pass")
    for arm in rows:
        arm.sort(key=lambda row: row["ordinal"])
        if [row["ordinal"] for row in arm] != list(range(1328)) or any(
                a[k] != b[k] for a, b in zip(ref, arm, strict=True) for k in identity):
            raise ValueError("different prompt/seed/ordered queue")
    keys = ("output_ids", "stop", "decoder_forwards", "decoder_q", "decoder_m2t", "decoder_t2t")
    mismatches = Counter({k: 0 for k in keys})
    for old, new in zip(*rows[1:], strict=True):
        for k in keys:
            mismatches[k] += int(old[k] != new[k])
    fields = ("wall_seconds", "decoder_forwards", "decoder_q", "decoder_m2t", "decoder_t2t", "delivered_non_special",
              "delivered_tokens_per_second", "q_per_forward", "actual_q_per_participation", "tpf", "completed_requests")
    return {"measurements": [{k: r["summary"]["measurement"][k] for k in fields} for r in receipts],
            "optimized_layout": receipts[2]["kv_layout"], "old_new_mismatches": mismatches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs=3, type=Path)
    print(json.dumps(compare(parser.parse_args().run), indent=2))
