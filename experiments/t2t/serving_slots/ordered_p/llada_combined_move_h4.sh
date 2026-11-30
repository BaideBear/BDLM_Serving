#!/usr/bin/env bash
# Single H4 supervisor; no A800 commands, no retries.
set -euo pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
root=$base/results/ordered-mask-right-prefix-1130-v1
run=${1:?new staged run directory}
handoff_pid=${2:?confirmed sole project holder PID}
[[ "$handoff_pid" =~ ^[1-9][0-9]+$ && "$run" == "$root"/llada-combined-move-H4.* && $(realpath "$run") == "$run" && -O $run ]]
py=$base/runtime/venv/bin/python
mod=experiments.t2t.serving_slots.ordered_p.llada_combined_move_h4
uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
exec 9>>"$base/runtime/shared-formal-H4.lock"
flock -n 9 || exit 75
cd "$run/source"
sha256sum --quiet --strict -c ../source.sha256
sha256sum --quiet --strict -c ../overlay.sha256
out=$run/H4
mkdir "$out"
printf '%s\n' "$$" > "$out/supervisor.pid"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PACKED_FULL_CACHE=0
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=$base/runtime/t2t-native-1125/frozen90-native/llada21
CUDA_VISIBLE_DEVICES= "$py" -Bu -m "$mod" register > "$out/registration.json"
sha256sum "$out/registration.json" > "$out/registration.sha256"
compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader; }
holder_pid() {
    python3 -c 'import json,sys; s,=json.load(sys.stdin); assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[1] and s["instance"]["pid"]==s["pid"]; print(s["pid"])' "$uuid"
}
[[ $(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
"$hold" status 4 > "$out/holder-before.json"
[[ $(holder_pid < "$out/holder-before.json") == "$handoff_pid" && $(compute) == "$handoff_pid" ]]
[[ $(holder_pid <<<"$("$hold" status 4)") == "$handoff_pid" && $(compute) == "$handoff_pid" ]]
worker=
finish() {
    local rc=$? apps
    trap - EXIT
    trap '' INT TERM HUP
    set +e
    if [[ -n "$worker" ]]; then wait "$worker"; fi
    if apps=$(compute) && [[ -z "$apps" ]]; then
        "$hold" start 4 --timeout 180 9>&- > "$out/holder-start.json" || rc=70
    fi
    "$hold" status 4 > "$out/holder-after.json" || rc=70
    local p
    if p=$(holder_pid < "$out/holder-after.json") && [[ $(compute) == "$p" ]]; then
        printf '%s\n' "$p" > "$out/holder-sole.pid"
    else rc=70; fi
    printf '%s\n' "$rc" > "$out/supervisor.exit"
    exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
"$hold" stop 4 9>&- > "$out/holder-stop.json"
actual=$(compute)
[[ -z "$actual" ]]
CUDA_VISIBLE_DEVICES="$uuid" "$py" -Bu -m "$mod" run 9>&- > "$out/worker.jsonl" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/worker.pid"
rc=0
wait "$worker" || rc=$?
worker=
printf '%s\n' "$rc" > "$out/worker.exit"
exit "$rc"
