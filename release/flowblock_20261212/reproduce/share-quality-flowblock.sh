#!/usr/bin/env bash
set -euo pipefail
umask 077

here=$(cd "$(dirname "$0")" && pwd)
priority=/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/flowblock-w2-physical-20261212
offload=/data0/gs/mixedq-n33-20261209/runs/flowblock-w2-physical-20261212
ssh_args=(-o BatchMode=yes -o ConnectTimeout=8)

if [[ ! -e "$here/quality-flowblock-offload.staged" ]]; then exit 0; fi

pending=$(ssh "${ssh_args[@]}" n164 bash -s -- "$priority" <<'REMOTE'
set -euo pipefail
cd "$1"
for model in llada sdar; do
  if [[ -e "$model-quality-speed-large.exit" ]]; then continue; fi
  for batch in 128 256; do
    for dataset in gsm8k humaneval mbpp ifeval; do
      tag="flowblock-$model-$dataset-bs$batch"
      if [[ ! -e "quality-speed/$tag" && ! -e "quality-speed/$tag.exit" ]]; then
        printf '%s %s %s\n' "$model" "$dataset" "$batch"
      fi
    done
  done
done
REMOTE
)
if [[ -z "$pending" ]]; then exit 0; fi

for model in llada sdar; do
  cells=()
  while read -r run_model dataset batch; do
    if [[ $run_model == "$model" ]]; then cells+=("$dataset:$batch"); fi
  done <<< "$pending"
  if ((${#cells[@]} == 0)); then continue; fi
  gpu=2
  if [[ $model == sdar ]]; then gpu=3; fi
  ssh "${ssh_args[@]}" n33 bash -s -- "$offload" "$model" "$gpu" "${cells[@]}" <<'REMOTE'
set -euo pipefail
umask 077
cd "$1"
shift
model=$1 gpu=$2
shift 2
label="flowblock-quality-offload-$model"
[[ ! -e "$label.pid" && -s "$model-quality-speed-large.exit" ]] || exit 0
grep -qx 0 "$model-quality-speed-large.exit" || exit 0
used=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ "$used" =~ ^[0-9]+$ && "$used" -lt 64 && -z "$apps" ]] || exit 0
nohup bash -c '
  label=$1; shift
  rc=0
  bash ./run-n33-quality-flowblock.sh "$@" || rc=$?
  printf "%s\n" "$rc" >"$label.exit"
  exit "$rc"
' _ "$label" "$model" "$gpu" "$@" >"$label.launch.log" 2>&1 </dev/null &
printf '%s\n' "$!" >"$label.pid"
printf 'n33 GPU%s started FlowBlock %s large batches PID %s\n' "$gpu" "$model" "$!"
REMOTE
done

ready=$(ssh "${ssh_args[@]}" n33 bash -s -- "$offload" <<'REMOTE'
set -euo pipefail
cd "$1/quality-speed"
shopt -s nullglob
for status in flowblock-*-bs128.exit flowblock-*-bs256.exit; do
  if grep -qx 0 "$status"; then printf '%s\n' "${status%.exit}"; fi
done
REMOTE
)
while read -r model dataset batch; do
  if [[ -z $model ]]; then continue; fi
  tag="flowblock-$model-$dataset-bs$batch"
  if ! grep -Fxq "$tag" <<< "$ready"; then continue; fi
  source="$offload/quality-speed/$tag"
  ssh "${ssh_args[@]}" n33 bash -s -- "$source" <<'REMOTE' |
set -euo pipefail
cd "$1"
files=(code.sha256 gpu.uuid manifest.sha256 fifo/summary.json)
if [[ -s pytorch-allocator.txt ]]; then files+=(pytorch-allocator.txt); fi
tar -cf - "${files[@]}"
REMOTE
  ssh "${ssh_args[@]}" n164 "
    set -euo pipefail
    umask 077
    dest='$priority/quality-speed/$tag'
    if [[ -e \"\$dest\" || -e \"\$dest.exit\" ]]; then cat >/dev/null; exit 0; fi
    incoming=\$(mktemp -d '$priority/.quality-n33-$tag.XXXXXX')
    tar -xf - -C \"\$incoming\"
    cd '$priority/quality-speed-code'
    if ! sha256sum --check --status \"\$incoming/code.sha256\"; then
      cd '$priority/quality-speed-code-before-sdar-logit-views'
      sha256sum --check --status \"\$incoming/code.sha256\"
    fi
    printf '%s\\n' n33 >\"\$incoming/runner_host\"
    mv -T -n \"\$incoming\" \"\$dest\"
    if [[ -e \"\$incoming\" ]]; then exit 0; fi
    printf '%s\\n' 0 >\"\$dest.exit\"
    printf '%s registered from n33\\n' '$tag'
  "
done <<< "$pending"
