#!/usr/bin/env bash
# Only source code, public registration and original30 counts go to n164.
# Only the compact CSV comes back. No data is read from A800.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
rel=experiments/t2t/serving_slots/ordered_p/gemma_full2b_report
tmp=$(mktemp "$here/.pairs.XXXXXX")
trap 'rm -f "$tmp"' EXIT
COPYFILE_DISABLE=1 tar --format=ustar -czf - -C "$repo" "$rel/extract.py" \
  bdlm_serving/evaluation/{__init__,frozen,frozen90,scoring}.py bdlm_serving/__init__.py \
  benchmarks/{frozen30,frozen90}/manifest.json archive/diffusiongemma-wave/requests.csv \
  tools/w2_decoder_bills.py |
  (ulimit -f 128; exec ssh -oBatchMode=yes n164 'set -eu
    umask 077
    s=$(mktemp -d); trap '\''rm -r -- "$s"'\'' EXIT
    tar -xzf - -C "$s"
    cd "$s"
    base=/data1/project_data/gx-erqw-20261123
    export PYTHONPATH="$s:$base/runtime/fixed-baseline-deps" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
    "$base/runtime/venv/bin/python" -B experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/extract.py \
      "$base/results/ordered-mask-right-prefix-1130-v1/gemma-q512-A0.YMcdoQbV" \
      "$base/runtime/t2t-native-1125/prefix90"') > "$tmp"
python3 -B "$here/report.py" "$tmp" "$here"
mv "$tmp" "$here/pairs.csv"
