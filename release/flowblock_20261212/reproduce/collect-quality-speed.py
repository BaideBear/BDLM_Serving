"""Audit the three measured arms and join the pre-existing native SGLang archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess


LARGE = (16, 32, 64, 128, 256)
TINY = (1, 2, 4, 8)
DATASETS = {"gsm8k": 1319, "humaneval": 164, "mbpp": 500, "ifeval": 541}
FLOWBLOCK_PAYLOAD_SHA256 = {
    "gsm8k": "94f86063f0dad74dfb846c075ce8cab90e04d2874414b30255b5a87664bc675a",
    "humaneval": "25ccea8e8d40d42e6220b0273dad852bbc3f7f0b7602305a099c9dba0021a9df",
    "mbpp": "b6dd490fcb411165720a60e85fa9326058175f19b6a5f2094649c9066b8e2e8d",
    "ifeval": "457ba801626436cd7d35f551213c4faa54f07be38a74f2cb2986cb6d3d5296e9",
}
MODELS = ("llada", "sdar")
HOSTS = {
    "n164": "/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212",
    "n33": "/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212",
}
READ_RECEIPTS = r"""
import json
from pathlib import Path
import sys

def json_at(path):
    return json.loads(path.read_bytes())

root = Path(sys.argv[1])
rows = {}
for model in ('llada', 'sdar'):
    for dataset in ('gsm8k', 'humaneval', 'mbpp', 'ifeval'):
        for batch in map(int, sys.argv[2].split(',')):
            for arm in sys.argv[3].split(','):
                tag = f'{arm}-{model}-{dataset}-bs{batch}'
                status = root / 'quality-speed' / f'{tag}.exit'
                if not status.is_file():
                    continue
                code = int(status.read_text())
                if code:
                    rows[tag] = dict(exit=code)
                    continue
                run = status.with_suffix('')
                payload_hash = None
                mixed_cuda_seconds = 0.0
                sdar_direct_slot_views = None
                max_active = None
                allocated_kv_tokens = None
                kv_pool_policy = None
                run_host = 'n33' if arm == 'focus' else 'n164'
                allocator = run / 'pytorch-allocator.txt'
                if arm == 'flowblock':
                    gpu_uuid = (run / 'gpu.uuid').read_text().strip()
                    s = json_at(run / 'fifo' / 'summary.json')
                    p = s['backend']['profile']
                    assert s['status'] == 'complete' and s['model'] == model and s['batch_size'] == batch
                    assert (s['backend']['window'], p['confidence'], p['spawn']) == (2, .5, .6)
                    assert s['backend']['physical_blocks_per_request'] == 2
                    assert s['decoder_query_rows'] == 64 * s['decoder_request_participations']
                    assert s['max_new_tokens'] == 512 and s['pool_restored']['kv_slots'] == s['max_total_tokens']
                    max_active = max(map(int, s['decoder_occupancy_histogram']))
                    allocated_kv_tokens = s['max_total_tokens']
                    count, warm, tokens, wall, decode = (s['completed_requests'], s['warmup_requests'],
                          s['committed_non_special_tokens'], s['wall_seconds'], s['decode_forward_cuda_ms'] / 1000)
                    input_hash = (run / 'manifest.sha256').read_text().split()[0]
                    payload_hash = s['corpus_sha256']
                    if model == 'sdar':
                        sdar_direct_slot_views = s['backend'].get('sdar_direct_slot_views', False)
                    producer = run / 'runner_host'
                    if producer.is_file():
                        assert batch in (128, 256) and producer.read_text().strip() == 'n33', tag
                        run_host = 'n33'
                    else:
                        # A zero exit from the guarded runner means restore() verified the heartbeat.
                        assert (run / 'holder-restore.log').stat().st_size > 0, tag
                elif arm == 'focus':
                    s = json_at(run / 'summary.json')
                    gpu_uuid = s['gpu_uuid']
                    assert s['cluster_alias'] == 'n33', tag
                    m = s['measurement']
                    assert s['model'] == model and s['batch'] == batch and s['cap'] == 512
                    assert s['threshold'] == (.8 if model == 'llada' else .9)
                    assert m['all_requested_rids_observed'] and s['request_count'] == m['request_count']
                    mixed_cuda_seconds = s['mixed_cuda_seconds']
                    count, warm, tokens, wall, decode = (m['request_count'], s['warmup_count'],
                          m['delivered_non_special'], s['wall_seconds'], s['decode_cuda_seconds'] + mixed_cuda_seconds)
                    input_hash = s['manifest_sha256']
                elif model == 'llada':
                    gpu_uuid = (run / 'gpu.uuid').read_text().strip()
                    outer = json_at(run / 'fifo' / 'summary.json')
                    assert outer['status'] == 'complete' and outer['order'] == ['tuned_decoder_moe'], tag
                    lane = run / 'fifo' / '1-tuned_decoder_moe'
                    s = json_at(lane / 'summary.json')
                    env = json_at(lane / 'environment.json')
                    assert s['status'] == 'complete' and s['allocator_restored'] and s['n_target'] == batch
                    assert env['cap'] == 512 and env['queue_sha256'] == s['queue_sha256'], tag
                    max_active = max(map(int, s['active_hist']))
                    allocated_kv_tokens = s.get('kv_admission_available_tokens')
                    kv_pool_policy = s.get('kv_admission_policy')
                    if allocated_kv_tokens is not None:
                        assert s['kv_admission_required_tokens'] <= allocated_kv_tokens, tag
                    count, warm, tokens, wall, decode = (s['request_count'], s['warmup_requests'],
                          s['committed'], s['wall_ms'] / 1000, s['forward_cuda_ms'] / 1000)
                    input_hash = (run / 'manifest.sha256').read_text().split()[0]
                    assert (run / 'holder-restore.log').stat().st_size > 0, tag
                else:
                    s = json_at(run / 'sdar-gsm' / 'receipt.json')
                    h = json_at(run / 'handoff.json')
                    gpu_uuid = h['uuid']
                    assert gpu_uuid.startswith('GPU-') and s['runner']['gpu_uuid'] in {gpu_uuid, gpu_uuid[4:]}, tag
                    m = s['summary']['measurement']
                    assert s['status'] == 'complete' and s['batch'] == batch and s['cap'] == 512
                    assert s['headroom_percent'] == 0 and h['holder_restored'] and h['exit_code'] == 0
                    max_active = max(map(int, m['occupancy']))
                    allocated_kv_tokens = s['effective_max_total_tokens']
                    assert allocated_kv_tokens == s['max_total_tokens'], tag
                    kv_pool_policy = 'bounded BS256' if 'bs256_kv_pool_bounds' in s else 'paired FIFO'
                    count, warm, tokens, wall, decode = (m['completed_requests'],
                          s['summary']['warmup']['completed_requests'], m['delivered_non_special'],
                          m['wall_seconds'], m['forward_cuda_ms'] / 1000)
                    input_hash = (run / 'manifest.sha256').read_text().split()[0]
                rows[tag] = dict(exit=0, model=model, dataset=dataset, batch=batch, arm=arm,
                                 gpu_uuid=gpu_uuid,
                                 count=count, warmup=warm, output_tokens=tokens, wall_seconds=wall,
                                 decode_cuda_seconds=decode, mixed_forward_cuda_seconds=mixed_cuda_seconds,
                                 input_file_sha256=input_hash,
                                 decoded_manifest_payload_sha256=payload_hash, host=run_host,
                                 sdar_direct_slot_views=sdar_direct_slot_views,
                                 observed_max_active=max_active, allocated_kv_tokens=allocated_kv_tokens,
                                 kv_pool_policy=kv_pool_policy,
                                 pytorch_allocator=allocator.read_text().strip() if allocator.is_file() else None)
print(json.dumps(rows))
"""


def count_for(dataset, batch):
    unique = DATASETS[dataset]
    if batch < 16:
        return unique
    return max(unique, 512)


def warmup_for(arm, model, batch):
    if arm == "focus":
        return 0
    if batch <= 64:
        return 4 * batch
    return 512 if model == "llada" and batch == 256 else 256


def read_host(item, batches):
    host, root = item
    arms = "focus" if host == "n33" else "flowblock,mixedq"
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, "python3", "-",
           root, ",".join(map(str, batches)), arms]
    found = json.loads(subprocess.check_output(cmd, input=READ_RECEIPTS, text=True))
    return {tag: {"host": host, **row} for tag, row in found.items()}


def accepted_rows(rows, baseline, manifests):
    for tag, row in rows.items():
        if row["exit"]:
            continue
        dataset, model, batch, arm = (row[k] for k in ("dataset", "model", "batch", "arm"))
        if row["count"] != count_for(dataset, batch) or row["warmup"] != warmup_for(arm, model, batch):
            raise ValueError(f"Unexpected batch protocol in {tag}")
        if row["input_file_sha256"] != manifests[dataset]:
            raise ValueError(f"Unexpected frozen manifest in {tag}")
        if arm == "flowblock" and row["decoded_manifest_payload_sha256"] != FLOWBLOCK_PAYLOAD_SHA256[dataset]:
            raise ValueError(f"Unexpected decoded manifest payload in {tag}")
        if arm != "focus" and row["observed_max_active"] != batch:
            raise ValueError(f"The configured active batch was not observed in {tag}")
        if not row["gpu_uuid"].startswith("GPU-"):
            raise ValueError(f"Missing recorded physical GPU in {tag}")
        if min(row["wall_seconds"], row["decode_cuda_seconds"]) <= 0 or row["output_tokens"] < 0:
            raise ValueError(f"Invalid timing or delivered tokens in {tag}")
        global_tps = row["output_tokens"] / row["wall_seconds"]
        decode_tps = row["output_tokens"] / row["decode_cuda_seconds"]
        base = baseline.get((dataset, model, batch), {})
        aligned = bool(base and row["count"] == base["measured_requests"]
                       and row["warmup"] == base["warmup_requests"])
        yield {**row, "global_tok_s": global_tps, "decode_cuda_tok_s": decode_tps,
               "archived_native_sglang_measured_requests": base.get("measured_requests"),
               "archived_native_sglang_warmup_requests": base.get("warmup_requests"),
               "archived_native_sglang_global_tok_s": base.get("global_tok_s"),
               "archived_native_sglang_decode_cuda_tok_s": base.get("decode_cuda_tok_s"),
               "archived_native_count_and_warmup_match": aligned if base else None,
               "global_ratio_to_matched_native": global_tps / base["global_tok_s"] if aligned else None}


def save_csv(path, data):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, data[0])
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def add_mixedq_ratios(data):
    references = {(row["dataset"], row["model"], row["batch"]): row
                  for row in data if row["arm"] == "mixedq"}
    for row in data:
        ref = references.get((row["dataset"], row["model"], row["batch"]))
        matched = (ref is not None and row["arm"] != "mixedq" and ref["output_tokens"] > 0
                   and (row["count"], row["warmup"]) == (ref["count"], ref["warmup"]))
        row["global_ratio_to_matched_mixedq"] = (
            row["global_tok_s"] / ref["global_tok_s"] if matched else None)
        row["decode_cuda_ratio_to_matched_mixedq"] = (
            row["decode_cuda_tok_s"] / ref["decode_cuda_tok_s"] if matched else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("large", "tiny", "all"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--witness", type=Path)
    args = parser.parse_args()
    batches = {"large": LARGE, "tiny": TINY, "all": LARGE + TINY}[args.phase]
    work = Path(__file__).resolve().parent
    module = __import__("runpy").run_path(str(work / "collect-quality.py"))
    manifests = {name: vals[1] for name, vals in module["DATASETS"].items()}
    hashes = json.loads((work / "quality-sample-hashes.json").read_text())
    archived = json.loads((work / "archived-native-quality.json").read_text())
    baseline = {(r["dataset"], r["model"], r["batch"]): r for r in archived}
    assert len(baseline) == 40 and all(
        r["audited_samples_sha256"] == hashes[r["dataset"]] for r in archived)
    with ThreadPoolExecutor(max_workers=2) as executor:
        host_results = executor.map(lambda x: read_host(x, batches), HOSTS.items())
        rows = {tag: row for group in host_results for tag, row in group.items()}
    data = sorted(accepted_rows(rows, baseline, manifests), key=lambda r: (r["dataset"], r["model"], r["batch"], r["arm"]))
    target = len(batches) * len(MODELS) * len(DATASETS) * 3
    failures = {tag: row["exit"] for tag, row in rows.items() if row["exit"]}
    print(f"{args.phase}: {len(data)}/{target} accepted", failures)
    if len(data) == target:
        if args.csv:
            add_mixedq_ratios(data)
            save_csv(args.csv, data)
        if args.witness:
            module["write_new"](args.witness, json.dumps({"phase": args.phase, "accepted": len(data)}) + "\n")


if __name__ == "__main__":
    main()
