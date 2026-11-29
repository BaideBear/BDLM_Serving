#!/usr/bin/env bash
# Q64 first-natural-write fork: one holder card, no retry, no old-directory writes.
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
root=$base/results/ordered-mask-right-prefix-1130-v1
run=$root/llada-q64-successor-fork-h-v1
archive=$root/llada-q64-secondary-fallback-h-v1
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
module=experiments.t2t.serving_slots.ordered_p.llada_successor_fork
module_path=experiments/t2t/serving_slots/ordered_p/llada_successor_fork.py

gpu=${1:?physical H800 GPU: 0 or 4}
indices=${2:-}
action=${3:-run}
case "$gpu" in
  0) shard=0; uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb; default_indices=0,30 ;;
  4) shard=1; uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e; default_indices=1,31 ;;
  *) echo "unsupported physical GPU" >&2; exit 64 ;;
esac
indices=${indices:-$default_indices}
case "$action" in
  run|preflight) ;;
  *) echo "action must be run or preflight" >&2; exit 64 ;;
esac

sha() { sha256sum "$1" | awk '{print $1}'; }
clean_csv() {
  [[ "$indices" =~ ^[0-9]+(,[0-9]+)*$ ]] || return 1
  local total unique
  total=$(tr ',' '\n' <<<"$indices" | wc -l)
  unique=$(tr ',' '\n' <<<"$indices" | sort -u | wc -l)
  [[ "$total" == "$unique" ]] || return 1
  while IFS= read -r i; do
    [[ "$i" -lt 90 ]] || return 1
    [[ $((10#$i % 2)) == "$shard" ]] || return 1
  done < <(tr ',' '\n' <<<"$indices")
}

[[ -d "$run/source" && -f "$run/source.sha256" && -f "$run/frozen-p.json" ]]
[[ -d "$archive/H0" && -d "$archive/H4" && -f "$archive/paired-sealed.json" ]]
[[ $(sha "$run/frozen-p.json") == e1f1b143b5bfe5eea340b5aba6ee27fdd78731b29389f12b487d75d03ad4036a ]]
[[ $(sha "$archive/paired-sealed.json") == ff2d84c6a1cb807a865fe4b21a49a1f396837df612dfa92da455122bf73b7dc3 ]]
[[ $(sha "$archive/H0/registration.json") == d0d89aa49ba3b37d618cd4ce4bc325e255cbdb224b9b7b5cf99e8eb6bc4ac52e ]]
[[ $(sha "$archive/H4/registration.json") == 733ac7fd5d595adfb96782a862245a3e351355288dd20076e914890265d397cb ]]
cd "$run/source"
sha256sum --quiet -c ../source.sha256
[[ $(sha "$module_path") == fc3b1c9ab4261960a28db886ac7a14980db1e0040f9836d59de050a3f033e3b5 ]]
[[ $(sha experiments/t2t/serving_slots/ordered_p/llada_joint_fallback.py) == 08e495091fc5d70555a2abf381c2fcf634969d718effc3383e365785084d1efa ]]
[[ $(sha experiments/t2t/serving_slots/ordered_p/llada_v5_2b_run.py) == 9fd503339af4cdcba3ffaaf8a06c744077b4932ed8fe4200d321f5037cbce0e5 ]]
[[ $(sha experiments/t2t/serving_slots/ordered_p/llada_v5_2b.py) == 6d1d763cdeddad993b5d0902ad496008e9ae47283648bf363c2133a1b22eaf37 ]]
clean_csv

export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=$base/runtime/t2t-native-1125/frozen90-native/llada21
CUDA_VISIBLE_DEVICES="" "$py" -B -c "import $module" >/dev/null

actual=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$actual" == "$uuid" ]]
"$hold" status "$gpu" > "$run/preflight-H$gpu-holder.json"
pid=$("$py" -c 'import json,sys; s,=json.load(open(sys.argv[1])); assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2]; print(s["pid"])' \
  "$run/preflight-H$gpu-holder.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]

if [[ "$action" == preflight ]]; then
  "$py" -c 'import json,sys; s,=json.load(open(sys.argv[1])); print(json.dumps({"preflight":True,"gpu":sys.argv[2],"uuid":sys.argv[3],"holder_pid":s["instance"]["pid"],"holder_started_at":s["instance"].get("started_at")},sort_keys=True))' \
    "$run/preflight-H$gpu-holder.json" "$gpu" "$uuid"
  exit 0
fi

out=$run/H$gpu
mkdir "$out"
[[ ! -e "$out/registration.json" && ! -e "$out/worker.pid" && ! -e "$out/exit" ]]
[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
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
"$py" -Bu -m "$module" \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  --samples "$base/runtime/t2t-native-1125/prefix90/samples.json" \
  --reference "$BDLM_LLADA_REFERENCE" \
  --frozen-p "$run/frozen-p.json" \
  --indices "$indices" --gpu-uuid "$uuid" --archive-parent "$archive" \
  >"$out/worker.jsonl" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/worker.pid"
set +e
wait "$worker"; rc=$?
printf '%s\n' "$rc" > "$out/exit"
exit "$rc"
