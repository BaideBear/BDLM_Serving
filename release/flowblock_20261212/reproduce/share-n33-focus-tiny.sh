#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212
ssh -o BatchMode=yes -o ConnectTimeout=8 n33 bash -s -- "$stage" <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
stage=$PWD
label=llada-focus-tiny-gpu3
[[ -s quality-speed-large.ok && -s sdar-quality-speed-tiny.exit ]] || exit 0
grep -qx 0 sdar-quality-speed-tiny.exit || exit 0

publish() {
  local job dataset batch tag from dest
  for job in 'gsm8k 4' 'ifeval 4' 'gsm8k 8' 'humaneval 8' 'mbpp 8' 'ifeval 8'; do
    read -r dataset batch <<<"$job"
    tag="focus-llada-$dataset-bs$batch"
    from="$stage/$label/$tag"
    dest="$stage/quality-speed/$tag"
    if [[ ! -s "$from.exit" || -e "$dest" || -e "$dest.exit" ]]; then continue; fi
    grep -qx 0 "$from.exit" || continue
    [[ -s "$from/summary.json" ]] || continue
    mv -T -n "$from" "$dest"
    if [[ -e "$from" ]]; then continue; fi
    mv -T -n "$from.exit" "$dest.exit"
    printf '%s registered from n33 GPU3\n' "$tag"
  done
}

if [[ -e "$label.pid" ]]; then
  publish
  exit 0
fi

[[ ! -e llada-quality-speed-tiny.exit ]] || exit 0
used=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader,nounits)
[[ "$used" =~ ^[0-9]+$ && "$used" -lt 64 && -z "$apps" ]] || exit 0
jobs=('gsm8k 8' 'humaneval 8' 'mbpp 8' 'ifeval 8')
current=$(awk '/ start FOCUS llada / {job=$(NF-1) " " $NF} END {print job}' llada-quality-speed-tiny.launch.log)
case "$current" in
  'gsm8k BS2'|'humaneval BS2'|'mbpp BS2') jobs=('gsm8k 4' 'ifeval 4' "${jobs[@]}") ;;
  'ifeval BS2') jobs=('ifeval 4' "${jobs[@]}") ;;
esac
pending=()
for job in "${jobs[@]}"; do
  read -r dataset batch <<<"$job"
  dest="$stage/quality-speed/focus-llada-$dataset-bs$batch"
  if [[ ! -e "$dest" && ! -e "$dest.exit" ]]; then pending+=("$job"); fi
done
if ((${#pending[@]} == 0)); then exit 0; fi

python3 - "$label" <<'PY'
from pathlib import Path
import sys

label = sys.argv[1]
source = Path('run-n33-quality-speed.sh').read_text()
changes = {
    'batches=(1 2 4 8)': 'batches=(delegated)',
    'for dataset in gsm8k humaneval mbpp ifeval; do': 'for job in "${@:4}"; do\n    read -r dataset batch <<<"$job"',
    'mkdir -p "$stage/quality-speed"': f'mkdir -p "$stage/{label}"',
    'out="$stage/quality-speed/focus-$model-$dataset-bs$batch"':
        'published="$stage/quality-speed/focus-$model-$dataset-bs$batch"\n'
        '    if [[ -e "$published" || -e "$published.exit" ]]; then continue; fi\n'
        f'    out="$stage/{label}/focus-$model-$dataset-bs$batch"',
}
for old, new in changes.items():
    assert source.count(old) == 1
    source = source.replace(old, new)
Path(f'run-{label}.sh').write_text(source)
PY
bash -n "run-$label.sh"
nohup bash -c '
  label=$1; shift
  rc=0
  bash "./run-$label.sh" llada 3 tiny "$@" || rc=$?
  printf "%s\n" "$rc" >"$label.exit"
  exit "$rc"
' _ "$label" "${pending[@]}" >"$label.launch.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$label.pid"
printf 'n33 GPU3 started LLaDA FOCUS small-batch offload PID %s\n' "$!"
REMOTE
