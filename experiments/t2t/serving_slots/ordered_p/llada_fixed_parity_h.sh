#!/usr/bin/env bash
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
module=experiments.t2t.serving_slots.ordered_p.llada_fixed_parity
lane=${1:?H0 or H4}
run=${2:?fresh absolute run root}
mode=${3:-run}
case "$lane" in
  H0) gpu=0; uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb ;;
  H4) gpu=4; uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e ;;
  *) exit 64 ;;
esac
[[ "$mode" == run || "$mode" == preflight ]]
[[ "$run" == "$base"/results/ordered-mask-right-prefix-1130-v1/llada-fixed-parity-h-v1.* ]]
[[ $(realpath "$run") == "$run" ]]
cd "$run/source"
sha256sum --quiet --check ../source.sha256
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=$base/runtime/t2t-native-1125/frozen90-native/llada21
args=(--base "$base" --lane "$lane" --frozen-p "$run/frozen-p.json")
CUDA_VISIBLE_DEVICES="" "$py" -B -m "$module" worker "${args[@]}" --preflight

compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits; }
parse_holder() {
  "$py" -B -c 'import json,sys
s,=json.load(sys.stdin)
assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[1]
assert s["pid"]==s["instance"]["pid"] and s["pid"]>0
print(s["pid"])' "$uuid"
}
[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
before=$("$hold" status "$gpu")
before_pid=$(parse_holder <<<"$before")
[[ $(compute) == "$before_pid" ]]
printf 'Preflight %s: sole compute PID %s belongs to the registered project holder\n' "$lane" "$before_pid"
[[ "$mode" == run ]] || exit 0

exec 9>"$run/$lane.lock"
flock -n 9
out=$run/$lane
mkdir "$out"
printf '%s\n' "$before" > "$out/holder-before.json"
worker=
restore_needed=0

finish() {
  local rc=$? apps restored after_pid
  trap - EXIT
  trap '' TERM INT HUP
  set +e
  if [[ -n "$worker" ]]; then
    # Only the timeout process we spawned; it relays TERM to its own child.
    kill -TERM "$worker" 2>/dev/null
    wait "$worker"
  fi
  if [[ "$restore_needed" == 1 ]]; then
    for ((i=0; i<30; i++)); do
      if apps=$(compute) && [[ -z "$apps" ]]; then break; fi
      if [[ "$apps" == "$before_pid" ]]; then break; fi
      sleep 2
    done
    if ! apps=$(compute); then
      echo 'Cannot observe GPU compute processes; refusing holder start' >&2
      rc=70
    elif [[ -z "$apps" ]]; then
      "$hold" start "$gpu" 9>&- >"$out/holder-start.json" || rc=70
    elif [[ "$apps" != "$before_pid" ]]; then
      echo 'GPU has an unrecognized compute PID; refusing holder start' >&2
      rc=70
    fi
    if restored=$("$hold" status "$gpu") && after_pid=$(parse_holder <<<"$restored") &&
       apps=$(compute) && [[ "$apps" == "$after_pid" ]]; then
      printf '%s\n' "$restored" > "$out/holder-after.json"
      if [[ "$before_pid" != "$after_pid" ]]; then
        "$py" -B -c 'import json,sys
print(json.dumps(dict(gpu_uuid=sys.argv[1], before_pid=int(sys.argv[2]),
after_pid=int(sys.argv[3]), sole_compute_pid=int(sys.argv[4]))))' \
          "$uuid" "$before_pid" "$after_pid" "$apps" > "$out/holder-verified.json" || rc=70
      else
        echo 'Original holder still present; there was no completed handoff' >&2
        rc=70
      fi
    else
      echo 'Holder restoration could not be verified' >&2
      rc=70
    fi
  fi
  printf '%s\n' "$rc" > "$out/launcher.exit"
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
[[ "$(parse_holder <<<"$("$hold" status "$gpu")")" == "$before_pid" &&
   "$(compute)" == "$before_pid" ]]
restore_needed=1
"$hold" stop "$gpu" 9>&- > "$out/holder-stop.json"
[[ -z "$(compute)" ]]
export CUDA_VISIBLE_DEVICES="$uuid"
timeout --signal=TERM --kill-after=45s 45m "$py" -Bu -m "$module" worker "${args[@]}" \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini --out "$out" \
  > "$out/worker.log" 2> "$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/timeout.pid"
rc=0
wait "$worker" || rc=$?
worker=
printf '%s\n' "$rc" > "$out/worker.exit"
exit "$rc"
