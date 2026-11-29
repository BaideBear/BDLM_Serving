#!/usr/bin/env bash
# Only CPU sources/compact baselines go in; only the sealed compact JSON returns.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
rel=experiments/t2t/serving_slots/ordered_p
native=experiments/t2t/serving_slots/controls/gemma-factors/native-argmax-q256/pairs.csv
w2=$rel/gemma_full2b_report/pairs.csv
target=$here/paired_results/gemma-q512-s-A2.json
temp=$(mktemp "$here/paired_results/.gemma-q512-s-A2.XXXXXXXX")
trap 'rm -f "$temp"' EXIT
COPYFILE_DISABLE=1 tar --format=ustar --no-xattrs -czf - -C "$root" \
    "$rel"/gemma_q512_s{,_run,_seal}.py "$native" "$w2" \
    experiments/t2t/serving_slots/mask_pair_gemma.py \
    bdlm_serving/__init__.py bdlm_serving/evaluation/{__init__,frozen,frozen90,scoring}.py \
    benchmarks/{frozen30,frozen90}/manifest.json benchmarks/checkpoints/diffusiongemma.json |
  ssh -o BatchMode=yes -o ServerAliveInterval=15 n164 'set -eu
    umask 077
    base=/data1/project_data/gx-erqw-20261123
    stage=$(mktemp -d)
    trap '\''rm -r -- "$stage"'\'' EXIT
    tar -xzf - -C "$stage"
    cd "$stage"
    export PYTHONPATH="$stage:$base/runtime/diffusiongemma-native-20261125/deps:$base/runtime/fixed-baseline-deps"
    export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
    "$base/runtime/venv/bin/python" -B -m experiments.t2t.serving_slots.ordered_p.gemma_q512_s_seal \
        experiments/t2t/serving_slots/controls/gemma-factors/native-argmax-q256/pairs.csv \
        experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/pairs.csv' > "$temp"
if [[ -e "$target" ]]; then
    cmp "$temp" "$target"
else
    ln "$temp" "$target"
fi
printf '%s\n' "$target"
