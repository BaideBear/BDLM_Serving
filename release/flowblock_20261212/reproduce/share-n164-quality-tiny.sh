#!/usr/bin/env bash
set -euo pipefail

stage=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
ssh -o BatchMode=yes -o ConnectTimeout=8 n164 bash -s -- "$stage" <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
stage=$PWD
label=llada-quality-speed-tiny-gpu4
[[ -s quality-speed-large.ok && -s sdar-quality-speed-tiny.exit ]] || exit 0
grep -qx 0 sdar-quality-speed-tiny.exit || exit 0

if [[ -e "$label.pid" ]]; then
  for dataset in gsm8k humaneval mbpp ifeval; do
    for arm in flowblock mixedq; do
      tag="$arm-llada-$dataset-bs8"
      from="$stage/$label/$tag"
      dest="$stage/quality-speed/$tag"
      if [[ ! -s "$from.exit" || -e "$dest" || -e "$dest.exit" ]]; then continue; fi
      grep -qx 0 "$from.exit" || continue
      [[ -s "$from/manifest.sha256" && -s "$from/holder-restore.log" ]] || continue
      grep -qx GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e "$from/gpu.uuid" || continue
      mv -T -n "$from" "$dest"
      if [[ -e "$from" ]]; then continue; fi
      mv -T -n "$from.exit" "$dest.exit"
      printf '%s registered from n164 GPU4\n' "$tag"
    done
  done
  exit 0
fi

[[ ! -e llada-quality-speed-tiny.exit ]] || exit 0
current=$(awk '/ start / {batch=$NF} END {print batch}' llada-quality-speed-tiny.launch.log)
[[ "$current" == BS2 || "$current" == BS4 ]] || exit 0
python3 - "$label" <<'PY'
from pathlib import Path
import sys

label = sys.argv[1]
source = Path('run-n164-quality-speed.sh').read_text()
changes = {
    'batches=(1 2 4 8)': 'batches=(8)',
    'llada) export GPU=0': 'llada) export GPU=4',
    'mkdir -p "$lane/quality-speed"': f'mkdir -p "$lane/{label}"',
    'export RESULT_DIR="$lane/quality-speed/$arm-$model-$dataset-bs$batch"':
        'published="$lane/quality-speed/$arm-$model-$dataset-bs$batch"\n'
        '      if [[ -e "$published" || -e "$published.exit" ]]; then continue; fi\n'
        f'      export RESULT_DIR="$lane/{label}/$arm-$model-$dataset-bs$batch"',
}
for old, new in changes.items():
    assert source.count(old) == 1
    source = source.replace(old, new)
Path(f'run-{label}.sh').write_text(source)
PY
bash -n "run-$label.sh"
nohup bash -c '
  label=$1
  rc=0
  bash "./run-$label.sh" llada tiny || rc=$?
  printf "%s\n" "$rc" >"$label.exit"
  exit "$rc"
' _ "$label" >"$label.launch.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$label.pid"
printf 'n164 GPU4 started LLaDA FlowBlock and Mixed-Q BS8 PID %s\n' "$!"
REMOTE
