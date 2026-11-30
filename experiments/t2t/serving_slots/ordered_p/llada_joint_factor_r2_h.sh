#!/usr/bin/env bash
# Q64 paid-writeback co-sampling r2 (source-fix): one n164 H4 card, no retries, no A800,
# holder stop/run/trap.  The run is preregistered before any formal case.
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
root=$base/results/ordered-mask-right-prefix-1130-v1
run=$root/llada-q64-joint-factor-h4-r2
archive=$root/llada-q64-secondary-fallback-h-v1
parent=$root/llada-v5-2b-A0-v3.qvP8Xc2s
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
module=experiments.t2t.serving_slots.ordered_p.llada_joint_factor
action=${1:-preflight}
gpu=4
uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e

sha() { sha256sum "$1" | awk '{print $1}'; }

[[ -d "$run/source" && -f "$run/frozen-p.json" && -f "$run/ours.sha256" ]]
[[ -d "$archive/H4" && -f "$archive/paired-sealed.json" ]]
[[ $(sha "$archive/paired-sealed.json") == ff2d84c6a1cb807a865fe4b21a49a1f396837df612dfa92da455122bf73b7dc3 ]]
[[ $(sha "$run/frozen-p.json") == e1f1b143b5bfe5eea340b5aba6ee27fdd78731b29389f12b487d75d03ad4036a ]]
cd "$run/source"
sha256sum --quiet -c "$parent/source.sha256"
sha256sum --quiet -c ../ours.sha256

export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=$base/runtime/t2t-native-1125/frozen90-native/llada21
CUDA_VISIBLE_DEVICES="" "$py" -B -c "import $module" >/dev/null

args=(--out "$run/H4"
      --samples "$base/runtime/t2t-native-1125/prefix90/samples.json"
      --reference "$BDLM_LLADA_REFERENCE"
      --checkpoint /data0/ysy/models/LLaDA2.1-mini
      --frozen-p "$run/frozen-p.json"
      --parent-stack "$archive/H4/registration.json"
      --archive "$archive")

if [[ "$action" == preflight ]]; then
  CUDA_VISIBLE_DEVICES="" "$py" -Bu -m "$module" "${args[@]}" --preflight
  exit 0
fi
[[ "$action" == run ]]

actual=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$actual" == "$uuid" ]]
"$hold" status "$gpu" > "$run/preflight-H4-holder.json"
pid=$("$py" -c 'import json,sys; s,=json.load(open(sys.argv[1])); assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2]; print(s["pid"])' \
  "$run/preflight-H4-holder.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]

out=$run/H4
mkdir "$out"
[[ ! -e "$out/registration.json" && ! -e "$out/worker.pid" && ! -e "$out/exit" ]]
"$hold" status "$gpu" > "$out/holder-before.json"
pid=$("$py" -c 'import json,sys; s,=json.load(open(sys.argv[1])); assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2]; print(s["pid"])' \
  "$out/holder-before.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]

holder_stopped=0
restore_holder() {
  rc=$?
  set +e
  if [[ "$holder_stopped" == 1 ]] && [[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]') ]]; then
    "$hold" start "$gpu" > "$out/holder-after.json"
  fi
  exit "$rc"
}
trap restore_holder EXIT
"$hold" stop "$gpu" > "$out/holder-stop.json"
holder_stopped=1
[[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]') ]]
export CUDA_VISIBLE_DEVICES="$uuid"
"$py" -Bu -m "$module" "${args[@]}" >"$out/worker.jsonl" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/worker.pid"
set +e
wait "$worker"; rc=$?
printf '%s\n' "$rc" > "$out/exit"
exit "$rc"
