#!/usr/bin/env bash
set -euo pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
rt=$base/runtime
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$rt/venv/bin/python
uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb
root=${1:?stage}
approved=${2:?manifest hash}
owner=${3:?authorized holder PID}
mode=${4:-paired}
case "$mode" in
  paired) runner=gemma_combined_sparse.py ;;
  q128-standalone) runner=gemma_combined_sparse_q128.py ;;
  q128-parent-audit) runner=gemma_combined_sparse_q128_parent.py ;;
  q128-phase-replay) runner=gemma_q128_phase_replay.py ;;
  q128-flip-replay) runner=gemma_q128_flip_replay.py ;;
  q128-flip-same-source) runner=gemma_q128_flip_same_source.py ;;
  q128-backend-probe) runner=gemma_q128_backend_probe.py ;;
  q128-qproj) runner=gemma_q128_backend_probe.py; export GEMMA_QPROJ=1 ;;
  *) exit 64 ;;
esac
[[ $(hostname -s) == amax && "$root" == "$base"/results/gemma-combined-sparse-h0.* &&
   $(realpath "$root") == "$root" && -O "$root" ]]
cd "$root/source"
[[ $(sha256sum ../source.sha256 | cut -d ' ' -f1) == "$approved" ]]
sha256sum --quiet --strict -c ../source.sha256
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD:$rt/diffusiongemma-native-20261125/deps:$rt/fixed-baseline-deps"
export HF_HOME="$root/H0-hf" CUDA_CACHE_PATH="$root/H0-cuda" PYTORCH_ALLOC_CONF=expandable_segments:True
export GEMMA_CLOSING_SOURCE="$approved"
exec 9<"$rt/shared-formal-H0.lock"
flock -n 9
out=$root/H0
mkdir "$out"
"$py" -Bu "$runner" preflight "$out" > "$out/registration.json"
compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits; }
holder() {
  "$hold" status 0 | "$py" -B -c 'import json,os,sys
s, = json.load(sys.stdin)
i,h = s["instance"],s["heartbeat"]
assert s["running"] and s["phase"] == h["phase"] == "running"
assert s["pid"] == i["pid"] == h["pid"] and i["uid"] == os.getuid()
assert i["gpu_uuid"] == h["gpu_uuid"] == sys.argv[1] and i["token"] == h["token"]
print(s["pid"], i["start_ticks"], h["iterations"])' "$uuid"
}
stable() {
  local pid ticks h next_pid next_ticks next_h
  read -r pid ticks h <<<"$(holder)" || return 1
  [[ $pid && $(compute) == "$pid" ]] || return 1
  sleep 10
  read -r next_pid next_ticks next_h <<<"$(holder)" || return 1
  [[ $pid == "$next_pid" && $ticks == "$next_ticks" && $next_h -gt $h &&
     $(compute) == "$pid" ]] || return 1
  printf '%s %s %s %s\n' "$pid" "$ticks" "$h" "$next_h"
}
restore=0
worker=
finish() {
  local rc=$? apps= restored_pid= found=0
  trap - EXIT
  trap '' TERM INT HUP
  set +e
  if [[ -n $worker ]]; then
    kill -TERM "$worker" 2>/dev/null
    wait "$worker"
  fi
  if [[ $restore == 1 ]]; then
    for ((i=0;i<30;i++)); do
      if apps=$(compute) && [[ -z "$apps" || "$apps" == "$owner" ]]; then found=1; break; fi
      sleep 2
    done
    if [[ $found == 0 ]]; then
      rc=70
    else
      if [[ -z $apps ]]; then
        "$hold" start 0 --timeout 180 9>&- >"$out/holder-start.json" 2>&1 || rc=70
      fi
      found=0
      for ((i=0;i<6;i++)); do
        if stable >"$out/holder-heartbeat.tmp"; then
          mv "$out/holder-heartbeat.tmp" "$out/holder-heartbeat.txt"
          read -r restored_pid _ <"$out/holder-heartbeat.txt"
          if [[ "$restored_pid" != "$owner" || $apps == "$owner" ]]; then found=1; break; fi
        fi
        sleep 5
      done
      [[ $found == 1 ]] || rc=70
    fi
  fi
  printf '%s\n' "$rc" > "$out/launcher.exit"
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
[[ $(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
stable >"$out/holder-before.txt"
read -r pid _ <"$out/holder-before.txt"
[[ "$pid" == "$owner" && $(compute) == "$pid" ]]
restore=1
"$hold" stop 0 9>&- > "$out/holder-stop.json"
[[ -z $(compute) ]]
CUDA_VISIBLE_DEVICES="$uuid" timeout --signal=TERM --kill-after=45s 8h \
  "$py" -Bu "$runner" run "$out" 9>&- >"$out/events.ndjson" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/timeout.pid"
rc=0
wait "$worker" || rc=$?
worker=
printf '%s\n' "$rc" > "$out/worker.exit"
exit "$rc"
