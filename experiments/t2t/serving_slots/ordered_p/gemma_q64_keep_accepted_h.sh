#!/usr/bin/env bash
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
rt=$base/runtime
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$rt/venv/bin/python
legacy=$rt/gemma-q32-debt-rank-h0-six-v1
uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb
stage=${1:?run root}
approved=${2:?source manifest SHA256}
owner_pid=${3:?authorized pre-existing holder PID}
[[ $(hostname -s) == amax && "$stage" == "$base"/results/gemma_q64_keep_accepted.* &&
   $(realpath "$stage") == "$stage" && -O "$stage" ]]
cd "$stage/source"
[[ $(sha256sum ../source.sha256 | cut -d ' ' -f1) == "$approved" ]]
sha256sum --quiet --strict -c ../source.sha256
[[ $(sha256sum "$legacy/source.sha256" | cut -d ' ' -f1) == \
   4d25a379e827a5bb292f917a231326daf72508f806f5354afcdba752c264f806 ]]
(cd "$legacy" && sha256sum --quiet --strict -c source.sha256)
[[ $(<"$stage/weights-verified.txt") == \
   'ceb951734eb354728d7ba984093739119addbeda981b554af46d5dc105071f53 19' ]]
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$legacy:$rt/diffusiongemma-native-20261125/deps:$rt/fixed-baseline-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp PYTORCH_ALLOC_CONF=expandable_segments:True
export GEMMA_CLOSING_SOURCE=$approved
export HF_HOME="$stage/H0-hf" CUDA_CACHE_PATH="$stage/H0-cuda"
runner=gemma_q64_keep_accepted_run.py
registration=$("$py" -Bu "$runner" preflight H0 "$stage")

compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits; }
holder() {
  "$hold" status 0 | "$py" -B -c 'import json, os, sys
s, = json.load(sys.stdin)
i, h = s["instance"], s["heartbeat"]
if not (i and h and s["running"] and s["phase"] == h["phase"] == "running"
        and s["pid"] == i["pid"] == h["pid"] and i["uid"] == os.getuid()
        and i["gpu_uuid"] == h["gpu_uuid"] == sys.argv[1]
        and i["token"] == h["token"] and h["iterations"] > 0):
    raise SystemExit("No verified running H0 holder")
print(s["pid"], i["start_ticks"], h["iterations"])' "$uuid"
}
stable() {
  local pid ticks iteration next_pid next_ticks next_iteration
  read -r pid ticks iteration <<<"$(holder)" || return 1
  [[ $pid && $(compute) == "$pid" ]] || return 1
  sleep 10
  read -r next_pid next_ticks next_iteration <<<"$(holder)" || return 1
  [[ $pid == "$next_pid" && $ticks == "$next_ticks" &&
     $next_iteration -gt $iteration && $(compute) == "$pid" ]] || return 1
  printf '%s %s %s %s\n' "$pid" "$ticks" "$iteration" "$next_iteration"
}

exec 9<"$rt/shared-formal-H0.lock"
flock -n 9
out=$stage/H0
mkdir "$out"
printf '%s\n' "$registration" > "$out/preflight.ndjson"
restore=0
worker=
finish() {
  local rc=$? apps= restored_pid=
  trap - EXIT
  trap '' TERM INT HUP
  set +e
  if [[ -n $worker ]]; then
    kill -TERM "$worker" 2>/dev/null
    wait "$worker"
  fi
  if [[ $restore == 1 ]]; then
    for ((i=0;i<30;i++)); do
      if apps=$(compute) && [[ -z "$apps" || "$apps" == "$owner_pid" ]]; then break; fi
      sleep 2
    done
    if ! apps=$(compute); then
      rc=70
    elif [[ -z "$apps" ]]; then
      "$hold" start 0 --timeout 180 9>&- >"$out/holder-start.json" 2>&1 || rc=70
    elif [[ "$apps" != "$owner_pid" ]]; then
      rc=70
    fi
    if [[ $rc != 70 ]] && stable >"$out/holder-heartbeat.txt"; then
      read -r restored_pid _ <"$out/holder-heartbeat.txt"
      [[ "$restored_pid" != "$owner_pid" ]] || rc=70
    else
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

[[ $(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
stable >"$out/holder-before.txt"
read -r pid _ <"$out/holder-before.txt"
[[ "$pid" == "$owner_pid" && $(compute) == "$pid" ]]
restore=1
"$hold" stop 0 9>&- >"$out/holder-stop.json"
[[ -z $(compute) ]]
CUDA_VISIBLE_DEVICES="$uuid" timeout --signal=TERM --kill-after=45s 90m \
  "$py" -Bu "$runner" run H0 "$out" > "$out/stdout.ndjson" 2> "$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/timeout.pid"
rc=0
wait "$worker" || rc=$?
worker=
printf '%s\n' "$rc" > "$out/worker.exit"
if [[ "$rc" == 0 ]]; then
  "$py" -Bu "$runner" verify-lane H0 "$out" >"$out/verified.ndjson"
fi
exit "$rc"
