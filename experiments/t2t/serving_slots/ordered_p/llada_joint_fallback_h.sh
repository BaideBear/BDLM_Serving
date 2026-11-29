#!/usr/bin/env bash
# Employ one n164 holder card only; no retries and no competing-process cleanup.
set -euo pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
root=$base/results/ordered-mask-right-prefix-1130-v1
run=${2:?absolute run folder}; gpu=${1:?physical GPU}
case "$gpu" in
  0) shard=0; uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb ;;
  4) shard=1; uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e ;;
  *) exit 64 ;;
esac
out=$run/H$gpu
expected=$base/results/ordered-open32-paired-h-v1/H$gpu/q8/registration.json
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
parent=$root/llada-v5-2b-A0-v3.qvP8Xc2s
cd "$run/source"
sha256sum --quiet -c "$parent/source.sha256"
[[ ! -f "$out/registration.json" && ! -f "$out/worker.pid" ]]
py=$base/runtime/venv/bin/python
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=$base/runtime/t2t-native-1125/frozen90-native/llada21
mod=experiments.t2t.serving_slots.ordered_p.llada_joint_fallback
CUDA_VISIBLE_DEVICES="" "$py" -B -m "$mod" --help >/dev/null
[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
"$hold" status "$gpu" > "$out/holder-before.json"
pid=$(python3 -c 'import json,sys; s,=json.load(open(sys.argv[1])); assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2]; print(s["pid"])' "$out/holder-before.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]
trap 'if [[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) ]]; then "$hold" start "$gpu" > "$out/holder-after.json"; fi' EXIT
"$hold" stop "$gpu" > "$out/holder-stop.json"
[[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) ]]
export CUDA_VISIBLE_DEVICES="$uuid"
"$py" -Bu -m "$mod" --out "$out" --samples "$base/runtime/t2t-native-1125/prefix90/samples.json" \
  --reference "$BDLM_LLADA_REFERENCE" --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  --frozen-p "$parent/frozen-p.json" --parent-stack "$expected" --shard "$shard" \
  >"$out/worker.log" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/worker.pid"
set +e
wait "$worker"; rc=$?
printf '%s\n' "$rc" > "$out/exit"
exit "$rc"
