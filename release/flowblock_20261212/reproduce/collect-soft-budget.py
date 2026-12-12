"""Verify same-card, same-queue soft-budget pairs before reporting deltas."""

import argparse
import csv
import json
from pathlib import Path
import subprocess


BATCHES = (1, 2, 4, 8, 16, 32)
ARMS = {"llada": ("scaled", "published"), "sdar": ("published", "expanded")}
ROOT = "/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212/soft-budget"
READ = r"""
import json
from pathlib import Path
import sys

def read(path):
    return json.loads(path.read_bytes())

def measured_output_ids(run):
    outputs = {}
    with (run / 'sdar-gsm' / 'outputs.jsonl').open() as stream:
        for row in map(json.loads, stream):
            if row['phase'] != 'measurement':
                continue
            key = (row['rid'], row['ordinal'], row['queue_index'], row['seed'])
            assert key not in outputs, key
            outputs[key] = row['output_ids']
    return outputs

root = Path(sys.argv[1]) / 'results'
arms = {'llada': ('scaled', 'published'), 'sdar': ('published', 'expanded')}
reports = {}
for model, variants in arms.items():
    for batch in (1,2,4,8,16,32):
        for arm in variants:
            key = f'{model}-sharegpt-bs{batch}-{arm}'
            out = root / key
            status = out.with_suffix('.exit')
            if not status.is_file():
                continue
            code = int(status.read_text())
            if code:
                reports[key] = {'exit': code}
                continue
            if model == 'llada':
                outer = read(out / 'fifo' / 'summary.json')
                assert outer['status'] == 'complete' and outer['order'] == ['tuned_decoder_moe'], key
                lane = out / 'fifo' / '1-tuned_decoder_moe'
                run = read(lane / 'summary.json')
                env = read(lane / 'environment.json')
                archive = lane / 'rounds.jsonl'
                assert run['status'] == 'complete' and run['allocator_restored'] and run['n_target'] == batch
                assert env['cap'] == 512 and env['queue_sha256'] == run['queue_sha256'], key
                # The guarded runner writes a zero exit only after verifying the restored heartbeat.
                assert (out / 'holder-restore.log').stat().st_size > 0, key
                q64_witnesses = q64_selected = q64_physical = participations = 0
                with archive.open() as stream:
                    for wave in map(json.loads, stream):
                        participations += wave['n_actual']
                        q64_witnesses += wave['actual_Q'] > 32 * wave['n_actual']
                        q64_selected += wave['q64_selected_requests']
                        q64_physical += wave['q64_physical_requests']
                assert participations == sum(int(k)*v for k,v in run['active_hist'].items())
                reports[key] = dict(exit=0, gpu_uuid=(out/'gpu.uuid').read_text().strip(),
                    queue_sha256=run['queue_sha256'], warmup=run['warmup_requests'],
                    requests=run['request_count'], target=env['row_target'],
                    model_cuda_seconds=run['forward_cuda_ms']/1000, wall_seconds=run['wall_ms']/1000,
                    tokens=run['committed'], forwards=run['decoder_F'], q64_witnesses=q64_witnesses,
                    q64_selected=q64_selected, q64_physical=q64_physical, participations=participations,
                    actual_q_per_participation=run['actual_Q']/participations)
            else:
                run = read(out / 'sdar-gsm' / 'receipt.json')
                handoff = read(out / 'handoff.json')
                assert run['status'] == 'complete' and handoff['holder_restored'] and handoff['exit_code'] == 0
                assert run['batch'] == batch and run['cap'] == 512 and run['headroom_percent'] == 0
                gpu_uuid = handoff['uuid']
                assert gpu_uuid.startswith('GPU-') and run['runner']['gpu_uuid'] in {gpu_uuid, gpu_uuid[4:]}, key
                m = run['summary']['measurement']
                reports[key] = dict(exit=0, gpu_uuid=gpu_uuid, queue_sha256=run['queue_sha256'],
                    capacity=run['max_total_tokens'], warmup=run['summary']['warmup']['completed_requests'],
                    requests=m['completed_requests'], target=run['soft_query_row_target'],
                    model_cuda_seconds=m['forward_cuda_ms']/1000, wall_seconds=m['wall_seconds'],
                    tokens=m['delivered_non_special'], forwards=m['decoder_forwards'],
                    q64_selected=m['q64_selected_requests'], q64_physical=m['q64_physical_requests'],
                    participations=m['decoder_request_participations'],
                    actual_q_per_participation=m['actual_q_per_participation'])
        if model == 'sdar':
            published, expanded = (f'{model}-sharegpt-bs{batch}-{arm}' for arm in variants)
            if all(tag in reports and reports[tag]['exit'] == 0 for tag in (published, expanded)):
                baseline = measured_output_ids(root / published)
                candidate = measured_output_ids(root / expanded)
                assert baseline.keys() == candidate.keys(), expanded
                assert len(baseline) == reports[expanded]['requests'], expanded
                reports[expanded]['exact_output_matches'] = sum(baseline[k] == candidate[k] for k in baseline)
print(json.dumps(reports))
"""


def compare(reports, model, batch):
    flavors = ARMS[model]
    a, b = (reports.get(f"{model}-sharegpt-bs{batch}-{arm}") for arm in flavors)
    if a is None or b is None or a['exit'] or b['exit']:
        return None
    for key in ("gpu_uuid", "queue_sha256", "capacity", "warmup", "requests"):
        if a.get(key) != b.get(key):
            raise ValueError(f"{model} BS{batch} changed {key} between arms")
    assert (a['warmup'], a['requests']) == (4 * batch, 256 if batch < 16 else 1024)
    accepted_target = 2320 if model == 'llada' else 32 * batch
    assert (a['target'], b['target']) == (batch * 2320 // 256, accepted_target)
    row = {"model": model, "batch": batch, "gpu_uuid": a['gpu_uuid'], "baseline": flavors[0],
           "candidate": flavors[1], "measurement_requests": a['requests'],
           "warmup_requests": a['warmup'], "queue_sha256": a['queue_sha256'],
           "exact_output_matches": b.get('exact_output_matches')}
    for prefix, part in (("baseline", a), ("candidate", b)):
        if not 0 <= part['q64_physical'] <= part['q64_selected'] <= part['participations']:
            raise ValueError(f"Inconsistent Q64 counts for {model} BS{batch} {prefix}")
        row[f'{prefix}_configured_soft_target'] = part['target']
        row[f'{prefix}_tokens'] = part['tokens']
        row[f'{prefix}_forwards'] = part['forwards']
        row[f'{prefix}_real_query_rows_per_participation'] = part['actual_q_per_participation']
        row[f'{prefix}_waves_over_single_block_rows'] = part.get('q64_witnesses')
        row[f'{prefix}_q64_selected_requests'] = part['q64_selected']
        row[f'{prefix}_q64_physical_requests'] = part['q64_physical']
        row[f'{prefix}_request_participations'] = part['participations']
        row[f'{prefix}_global_tok_s'] = part['tokens'] / part['wall_seconds']
        row[f'{prefix}_decode_cuda_tok_s'] = part['tokens'] / part['model_cuda_seconds']
    for metric in ("global_tok_s", "decode_cuda_tok_s"):
        row[f'{metric}_ratio'] = row[f'candidate_{metric}'] / row[f'baseline_{metric}']
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'n164', 'python3', '-', ROOT]
    reports = json.loads(subprocess.check_output(cmd, input=READ, text=True))
    data = [row for model in ARMS for batch in BATCHES
            if (row := compare(reports, model, batch)) is not None]
    print(f"{len(data)}/12 paired soft-budget runs", {k: r['exit'] for k, r in reports.items() if r['exit']})
    for row in data:
        print(f"{row['model']} BS{row['batch']} global {row['global_tok_s_ratio']:.4f}x "
              f"CUDA {row['decode_cuda_tok_s_ratio']:.4f}x")
    if len(data) == 12 and args.csv:
        tmp = args.csv.with_suffix('.csv.tmp')
        with tmp.open('w', newline='') as stream:
            output = csv.DictWriter(stream, data[0])
            output.writeheader()
            output.writerows(data)
        tmp.replace(args.csv)


if __name__ == '__main__':
    main()
