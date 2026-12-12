import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DATASETS = ("sharegpt", "wildchat", "longbench")
MODELS = {"llada": "LLaDA 2.1-mini", "sdar": "SDAR-8B-Chat-b32"}
LANE = "/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-default-20261211"
PHYSICAL_LANE = LANE.replace("flowblock-w2-default-20261211", "flowblock-w2-physical-20261212")
SOURCE = r"""
import json
from pathlib import Path
import sys

lane = Path(sys.argv[1])
root = lane/"results"
out = {}
for where in root.iterdir():
    if not where.is_dir():
        continue
    tag = where.name
    result = where/("static" if tag.startswith("reference-") else "fifo")/"summary.json"
    status = where.with_suffix(".exit")
    if not status.is_file():
        continue
    code = int(status.read_text().strip())
    host = where/"runner_host"
    item = {"exit": code, "runner_host": host.read_text().strip() if host.is_file() else "n164"}
    allocator = where/"pytorch-allocator.txt"
    if allocator.is_file():
        item["pytorch_allocator"] = allocator.read_text().strip()
    if code == 0 and result.is_file():
        report = json.loads(result.read_text())
        keep = {
            "status", "model", "backend", "batch_size", "corpus_sha256", "request_count",
            "decode_threshold", "spawn_threshold", "controller", "decoder",
            "completed_requests", "wall_seconds", "warmup_requests", "max_new_tokens",
            "committed_non_special_tokens", "committed_tokens_per_second", "decode_forward_cuda_ms",
            "decode_cuda_tokens_per_second", "decoder_query_rows", "decoder_request_participations",
            "decoder_m2t", "decoder_m2t_per_physical_forward", "max_active_limit", "max_total_tokens",
            "delivered_tokens", "delivered_output_tokens_per_s", "global_output_tokens_per_s",
            "decode_cuda_output_tokens_per_s", "decode_cuda_seconds", "pool_restored",
            "logical_two_block_participations",
        }
        item.update({k: report[k] for k in keep if k in report})
        if tag in ("llada-sharegpt-bs1", "sdar-sharegpt-bs1"):
            ids = report["request_order"][:8]
            with (where/"fifo"/"outputs.jsonl").open() as stream:
                prefix = [json.loads(next(stream)) for _ in ids]
            assert [row["rid"] for row in prefix] == ids
            duration_ns = max(report["requests"][rid]["finished_ns"] for rid in ids)
            delivered = sum(row["committed_tokens"] for row in prefix)
            item["first_eight_prefix"] = dict(requests=len(ids), delivered=delivered,
                                               elapsed_seconds=duration_ns/1e9,
                                               global_tok_s=delivered*1e9/duration_ns)
    out[tag] = item
print(json.dumps(out))
"""


def expected_manifests(work):
    base = work / "longbench-goal" / "input"
    hashes = {"sharegpt": "1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29"}
    for dataset in ("wildchat", "longbench"):
        hashes[dataset] = sha256((base / f"{dataset}-1024.json").read_bytes()).hexdigest()
    return hashes


def validate(result, expected_hash, batch, model, preset):
    count = 256 if batch < 16 else 1024
    assert result["exit"] == 0 and result["status"] == "complete"
    assert result["model"] == model and result["backend"]["backend"] == "flowblock_sglang"
    assert result["backend"]["window"] == 2 and result["backend"]["block_size"] == 32
    profile = result["backend"]["profile"]
    expected = (.9, .8) if preset == "code" else (.5, .6)
    assert (profile["confidence"], profile["spawn"]) == expected
    assert result["corpus_sha256"] == expected_hash and result["completed_requests"] == count
    assert result["warmup_requests"] == 0 and result["max_new_tokens"] == 512
    assert result["batch_size"] == result["max_active_limit"] == batch
    assert result["pool_restored"]["kv_slots"] == result["max_total_tokens"]
    participations = result["decoder_request_participations"]
    rows, remainder = divmod(result["decoder_query_rows"], 32)
    assert not remainder and 1 <= participations <= rows <= 2 * participations
    if preset == "physical":
        assert result["backend"]["physical_blocks_per_request"] == 2 and rows == 2 * participations
        logical_two = result["logical_two_block_participations"]
        assert 0 <= logical_two <= participations
    else:
        logical_two = rows - participations
    tokens = result["committed_non_special_tokens"]
    global_tps = result["committed_tokens_per_second"]
    decode_tps = result["decode_cuda_tokens_per_second"]
    assert abs(tokens / result["wall_seconds"] - global_tps) < 1e-6
    assert abs(tokens * 1000 / result["decode_forward_cuda_ms"] - decode_tps) < 1e-6
    return {
        "flowblock_wall_seconds": result["wall_seconds"],
        "flowblock_delivered_tokens": tokens,
        "flowblock_end_to_end_tok_s": global_tps,
        "flowblock_decode_cuda_tok_s": decode_tps,
        "flowblock_m2t_per_forward": result["decoder_m2t_per_physical_forward"],
        "flowblock_two_block_participation_pct": 100 * (rows - participations) / participations,
        "flowblock_logically_open_two_block_participation_pct": 100 * logical_two / participations,
    }


def main():
    parser = argparse.ArgumentParser(description="Audit actual n164 FlowBlock result receipts.")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--preset", choices=("physical", "default", "code"), default="physical")
    args = parser.parse_args()
    work = Path(__file__).resolve().parents[1]
    manifest = expected_manifests(work)
    lane = {"physical": PHYSICAL_LANE, "default": LANE, "code": LANE.replace("-default", "")}[args.preset]
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "n164", "python3", "-", lane]
    found = json.loads(subprocess.check_output(command, input=SOURCE, text=True))
    rows, failures = [], {}
    for corpus in DATASETS:
        baseline = args.repo / "release/quality_recovery_20261211" / f"{corpus}.csv"
        with baseline.open() as handle:
            baselines = {(row["model"], int(row["batch"])): row for row in csv.DictReader(handle)}
        for model, label in MODELS.items():
            for batch in BATCHES:
                tag = f"{model}-{corpus}-bs{batch}"
                result = found.get(tag)
                if result is None:
                    continue
                if result["exit"]:
                    failures[tag] = result["exit"]
                    continue
                bench = dict(baselines[label, batch])
                for phase in ("end_to_end", "decode_cuda"):
                    earlier = f"native_{phase}_tok_s"
                    if earlier in bench:
                        bench[f"native_sglang_{phase}_tok_s"] = bench.pop(earlier)
                observed = validate(result, manifest[corpus], batch, model, args.preset)
                row = {"dataset": corpus, "runner_host": result["runner_host"],
                       "flowblock_pytorch_allocator": result.get("pytorch_allocator", ""), **bench, **observed}
                for compared in ("native_sglang", "mixedq", "focus"):
                    for phase in ("end_to_end", "decode_cuda"):
                        base = float(bench[f"{compared}_{phase}_tok_s"])
                        row[f"flowblock_relative_to_{compared}_{phase}"] = observed[f"flowblock_{phase}_tok_s"] / base
                rows.append(row)
    references = {tag: item for tag, item in found.items() if tag.startswith("reference-")}
    prefixes = {tag: item["first_eight_prefix"] for tag, item in found.items()
                if "first_eight_prefix" in item}
    state = {"preset": args.preset, "completed": len(rows), "expected": 54, "failures": failures,
             "references": references, "first_eight_adapted_bs1": prefixes, "rows": rows}
    if args.state:
        args.state.write_text(json.dumps(state, indent=2) + "\n")
    if args.csv and len(rows) == 54:
        with args.csv.open("w", newline="") as handle:
            fields = dict.fromkeys(key for row in rows for key in row)
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)}/54 formal cells, {len(references)} original references, {len(failures)} failed cells")
    for name, result in references.items():
        wall = result.get("delivered_output_tokens_per_s", result.get("global_output_tokens_per_s", 0))
        decode = result.get("decode_cuda_tokens_per_second", result.get("decode_cuda_output_tokens_per_s", 0))
        print(name, f"{wall:.2f}/{decode:.2f} token/s", "exit", result["exit"])
    for row in rows:
        print(row["model"], row["dataset"], f"BS{row['batch']}",
              f"{row['flowblock_end_to_end_tok_s']:.2f}/{row['flowblock_decode_cuda_tok_s']:.2f} token/s")


if __name__ == "__main__":
    main()
