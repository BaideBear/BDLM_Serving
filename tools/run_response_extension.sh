#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=${1:?fresh output dir}
source=${2:?source dir}
lane=${3:?lane H0/H4/A2/A3}
mode=${4:?pilot or formal}
samples=${5:?verified extension snapshot}
case "$mode" in pilot|formal) ;; *) exit 2 ;; esac
mkdir -p "$root"
cd "$source"
trap 'rc=$?; printf "%s\n" "$rc" > "$root/launcher.exit"' EXIT
base=/data1/project_data/gx-erqw-20261123
holder=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
runbox=$root/scratch
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
export TMPDIR=$runbox/tmp XDG_CACHE_HOME=$runbox/xdg
export CUDA_CACHE_PATH=$runbox/cuda TRITON_CACHE_DIR=$runbox/triton
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

mbpp_preflight() {
  "$py" -B -c 'from bdlm_serving.evaluation.scoring import score; r = score("def f(): return 1", {"dataset": "mbpp", "source": {"test_imports": [], "test_list": ["assert f() == 1"]}}); assert r["correct"], r'
}

case "$lane" in
H0|H4)
  gpu=${lane#H}
  if [[ $gpu == 0 ]]; then
    uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb
    readarray -t ids < <(seq 90 2 179)
  else
    uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e
    readarray -t ids < <(seq 91 2 179)
  fi
  if [[ $mode == pilot ]]; then
    [[ $lane == H0 ]]
    ids=(90 120)
  fi
  args=()
  for i in "${ids[@]}"; do
    if [[ $mode == formal && ( $i == 90 || $i == 120 ) ]]; then continue; fi
    args+=(--task "$i")
  done
  py=$base/runtime/venv/bin/python
  export CUDA_VISIBLE_DEVICES=$uuid
  export PYTHONPATH="$source:$base/runtime/diffusiongemma-native-20261125/deps:$base/runtime/fixed-baseline-deps"
  mbpp_preflight
  exec 9>"$base/runtime/.response-extension-$lane.lock"
  flock -n 9
  mkdir -p "$root/raw"
  check_holder() {
    "$holder" status "$gpu" | "$py" -c 'import json,sys; r=json.load(sys.stdin); r=r[0] if isinstance(r,list) else r; assert r["running"]; print(r["pid"])'
  }
  holder_pid=$(check_holder)
  [[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits) == "$holder_pid" ]]
  restore() {
    local rc=$?
    trap - EXIT
    if [[ $(check_holder 2>/dev/null || :) != "$holder_pid" ]]; then
      "$holder" start "$gpu" >> "$root/holder.log" 2>&1 || rc=92
      check_holder > "$root/holder-returned.txt" || rc=92
    fi
    printf "%s\n" "$rc" > "$root/launcher.exit"
    exit "$rc"
  }
  trap restore EXIT
  trap 'exit 130' HUP INT TERM
  "$holder" stop "$gpu" > "$root/holder.log" 2>&1
  [[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits) ]]
  "$py" -Bu -m experiments.t2t.serving_slots.response90.gemma_formal \
    --gpu "$gpu" --cohort extension90 --samples "$samples" \
    --worker "$mode-$lane" --out "$root/raw" "${args[@]}"
  ;;
A2|A3)
  gpu=${lane#A}
  if [[ $gpu == 2 ]]; then
    uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5
    ids=$(seq 92 2 178 | awk '$1 != 120' | paste -sd, -)
  else
    uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c
    ids=$(seq 91 2 179 | paste -sd, -)
  fi
  if [[ $mode == pilot ]]; then
    [[ $lane == A2 ]]
    ids=90,120
  fi
  py=/gs/env/venv-llada/bin/python
  export CUDA_VISIBLE_DEVICES=$uuid PYTHONPATH="$source:/gs/env/fixed-baseline-deps"
  mbpp_preflight
  exec 9<"/dev/shm/gpu-a$gpu.lock" 8<"/dev/shm/formal-7a38ffc-$lane.lock"
  flock -n 9
  flock -n 8
  [[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits) ]]
  for path in native flow2 uniform; do
    "$py" -Bu -m experiments.t2t.serving_slots.response90.llada_formal "$lane" "$path" \
      --cohort extension90 --samples "$samples" --tasks "$ids" --out "$root/$path"
  done
  ;;
*) exit 2 ;;
esac
