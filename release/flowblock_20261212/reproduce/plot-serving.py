"""Render a serving-throughput snapshot from audited and archived receipts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DATASETS = (('sharegpt', 'ShareGPT'), ('wildchat', 'WildChat'), ('longbench', 'LongBench'))
MODELS = ('LLaDA 2.1-mini', 'SDAR-8B-Chat-b32')
METRICS = (('end_to_end', 'Global throughput'), ('decode_cuda', 'Decode CUDA throughput'))
METHODS = {
    'native_sglang': ('Native SGLang · archive', '#2b5f8b', 's', (0, (4, 2))),
    'mixedq': ('Mixed-Q · archive', '#a75128', '^', (0, (1.1, 1.5))),
    'flowblock': ('FlowBlock W=2 · SGLang adapter', '#008269', 'o', '-'),
}


def load_archive(repo):
    series = {}
    for dataset, _ in DATASETS:
        with (repo / f'release/quality_recovery_20261211/{dataset}.csv').open() as handle:
            for row in csv.DictReader(handle):
                key = (dataset, row['model'], int(row['batch']))
                assert int(row['measurement_requests']) == (256 if key[2] < 16 else 1024)
                series[key] = row
    assert len(series) == 54
    return series


def value(method, metric, dataset, model, batch, archived, measured):
    key = dataset, model, batch
    if method == 'flowblock':
        row = measured.get(key)
        return float(row[f'flowblock_{metric}_tok_s']) if row else float('nan')
    row = archived[key]
    column = f'{method}_{metric}_tok_s'
    if column not in row and method == 'native_sglang':
        column = f'native_{metric}_tok_s'
    return float(row[column])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--as-of', required=True)
    args = parser.parse_args()
    state = json.loads(args.state.read_bytes())
    measured = {(r['dataset'], r['model'], int(r['batch'])): r for r in state['rows']}
    assert state['preset'] in ('default', 'physical') and len(measured) == state['completed']
    archived = load_archive(args.repo)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': '#172b3b', 'axes.labelcolor': '#395165'})
    fig, axes = plt.subplots(4, 3, figsize=(14.2, 10.5), facecolor='#ffffff')
    fig.subplots_adjust(left=.102, right=.98, top=.795, bottom=.102, hspace=.55, wspace=.21)
    fig.text(.102, .936, 'FlowBlock serving throughput', fontweight='bold', fontsize=27)
    profile = 'Fixed 64 query rows per active request' if state['preset'] == 'physical' else 'Superseded variable-width adapter'
    status = f"{state['completed']} / 54 runs   •   {profile}   •   {args.as_of} UTC+8"
    fig.text(.103, .902, status,
             size=11, color='#395165')

    handles = [Line2D([], [], label=label, color=color, marker=mark, linestyle=ls,
                      linewidth=2.15, markersize=5.5) for label, color, mark, ls in METHODS.values()]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.095, .886), ncols=3,
               frameon=False, columnspacing=2.3, fontsize=10.5)

    for m, (metric, metric_label) in enumerate(METRICS):
        ymax = max(value(method, metric, dataset, model, b, archived, measured)
                   for method in METHODS for dataset, _ in DATASETS for model in MODELS for b in BATCHES)
        for model_index, model in enumerate(MODELS):
            row_index = 2*m+model_index
            for col, (dataset, label) in enumerate(DATASETS):
                ax = axes[row_index, col]
                if row_index == 0:
                    ax.set_title(label, loc='left', fontweight='bold', fontsize=15, pad=13)
                ax.set_axisbelow(True)
                ax.grid(axis='y', color='#e4e9ec', linewidth=.8)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)
                for side in ('bottom', 'left'):
                    ax.spines[side].set_color('#b9c5ce')
                ax.set_xlim(-.27, 8.27)
                ax.set_ylim(0, ymax*1.08)
                ax.set_xticks(range(9), [str(b) for b in BATCHES])
                ax.tick_params(axis='both', labelsize=9, color='#afbcc6', labelcolor='#395165')
                ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
                if col == 0:
                    ax.set_ylabel(f'{model}\nOutput tok/s', fontsize=9.5, labelpad=9)
                if col == 1 and row_index == 3:
                    ax.set_xlabel('Batch size', fontsize=10, labelpad=8)
                for method, (_, color, marker, ls) in METHODS.items():
                    ys = [value(method, metric, dataset, model, b, archived, measured) for b in BATCHES]
                    ax.plot(range(9), ys, color=color, marker=marker, linestyle=ls,
                            linewidth=2.3 if method == 'flowblock' else 1.45,
                            markersize=5.1 if method == 'flowblock' else 4.05,
                            markeredgewidth=.7, zorder=4 if method == 'flowblock' else 3)
            if model_index == 0:
                box = axes[row_index, 0].get_position()
                fig.text(.102, box.y1 + (.049 if m == 0 else .021), metric_label,
                         fontsize=12, weight='bold', color='#395165')

    fig.text(.103, .048, 'FlowBlock settings   W=2  ·  B=32  ·  decode 0.50  ·  spawn 0.60  ·  512 output-token cap  ·  no request warmup',
             fontsize=9, color='#395165')
    coverage = 'Missing points are pending.' if state['preset'] == 'physical' else 'Previous run stopped after the two-block requirement.'
    fig.text(.103, .026, f'{coverage}   Requests per point   BS 1–8: 256   ·   BS 16–256: 1,024',
             fontsize=9, color='#395165')
    fig.savefig(args.output, dpi=190)


if __name__ == '__main__':
    main()
