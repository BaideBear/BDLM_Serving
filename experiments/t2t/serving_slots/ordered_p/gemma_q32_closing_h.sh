#!/usr/bin/env bash
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
rt=$base/runtime
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$rt/venv/bin/python
legacy=$rt/gemma-q32-debt-rank-h0-six-v1
stage=${1:?run root}
lane=${2:?H0 or H4}
mode=${3:?preflight, run, or seal}
approved=${4:?sealed source manifest SHA256}
# n164 is the SSH alias; the machine itself reports amax.
[[ $(hostname -s) == amax && "$stage" == "$base"/results/gemma_q32_closing_h.* &&
   $(realpath "$stage") == "$stage" && -O "$stage" ]]
case "$lane" in
  H0) gpu=0; uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb ;;
  H4) gpu=4; uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e ;;
  both) [[ "$mode" == seal ]] ;;
  *) exit 64 ;;
esac
cd "$stage/source"
[[ "$approved" =~ ^[0-9a-f]{64}$ ]]
[[ $(sha256sum ../source.sha256 | cut -d ' ' -f1) == "$approved" ]]
sha256sum --quiet --strict -c ../source.sha256
[[ $(sha256sum "$legacy/source.sha256" | cut -d ' ' -f1) == \
   4d25a379e827a5bb292f917a231326daf72508f806f5354afcdba752c264f806 ]]
(cd "$legacy" && sha256sum --quiet --strict -c source.sha256)
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$legacy:$rt/diffusiongemma-native-20261125/deps:$rt/fixed-baseline-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp TMP=/tmp TEMP=/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GEMMA_CLOSING_SOURCE=$approved
export HF_HOME="$stage/$lane-hf" CUDA_CACHE_PATH="$stage/$lane-cuda"
export TRITON_CACHE_DIR="$stage/$lane-triton" TORCHINDUCTOR_CACHE_DIR="$stage/$lane-inductor"
runner=gemma_q32_closing_run.py
if [[ "$mode" == seal ]]; then
  [[ "$lane" == both ]]
  exec "$py" -Bu "$runner" seal both "$stage"
fi
[[ "$mode" == preflight || "$mode" == run ]]
[[ -f "$stage/weights-verified.txt" &&
   $(<"$stage/weights-verified.txt") == 'ceb951734eb354728d7ba984093739119addbeda981b554af46d5dc105071f53 19' ]]
registration=$("$py" -Bu "$runner" preflight "$lane" "$stage")
printf '%s\n' "$registration"
[[ "$mode" == run ]] || exit 0

compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits; }
parse_holder() {
  "$py" -B -c 'import json,sys
s,=json.load(sys.stdin)
if not (s["running"] and s["instance"]["gpu_uuid"]==sys.argv[1]
        and s["pid"]==s["instance"]["pid"] and s["pid"]>0):
    raise SystemExit("No verified project holder on requested card")
print(s["pid"])' "$uuid"
}
# Use the same lane locks as the preceding formal H experiment.
exec 9<"$rt/shared-formal-$lane.lock"
flock -n 9
out=$stage/$lane
mkdir "$out"
printf '%s\n' "$registration" > "$out/preflight.ndjson"
worker=
before_pid=
restore_needed=0

finish() {
  local rc=$? apps= restored after_pid
  trap - EXIT
  trap '' TERM INT HUP
  set +e
  if [[ -n "$worker" ]]; then
    kill -TERM "$worker" 2>/dev/null
    wait "$worker"
  fi
  if [[ "$restore_needed" == 1 ]]; then
    for ((i=0; i<30; i++)); do
      if apps=$(compute) && [[ -z "$apps" || "$apps" == "$before_pid" ]]; then break; fi
      sleep 2
    done
    if ! apps=$(compute); then
      echo 'Cannot observe compute processes; refusing holder start' >&2
      rc=70
    elif [[ -z "$apps" ]]; then
      "$hold" start "$gpu" 9>&- > "$out/holder-start.json" || rc=70
    elif [[ "$apps" != "$before_pid" ]]; then
      echo 'Unrecognized compute PID; refusing holder start' >&2
      rc=70
    fi
    if restored=$("$hold" status "$gpu") && after_pid=$(parse_holder <<<"$restored") &&
       apps=$(compute) && [[ "$apps" == "$after_pid" ]]; then
      printf '%s\n' "$restored" > "$out/holder-after.json"
      "$py" -B -c 'import json,sys
print(json.dumps(dict(gpu_uuid=sys.argv[1], before_pid=int(sys.argv[2]),
after_pid=int(sys.argv[3]), sole_compute_pid=int(sys.argv[4]))))' \
        "$uuid" "$before_pid" "$after_pid" "$apps" > "$out/holder-verified.json" || rc=70
      if [[ "$before_pid" == "$after_pid" ]]; then
        echo 'Original holder remains; no completed handoff' >&2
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

[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
before=$("$hold" status "$gpu")
before_pid=$(parse_holder <<<"$before")
printf '%s\n' "$before" > "$out/holder-before.json"
[[ $(compute) == "$before_pid" &&
   $(parse_holder <<<"$("$hold" status "$gpu")") == "$before_pid" &&
   $(compute) == "$before_pid" ]]
restore_needed=1
"$hold" stop "$gpu" 9>&- > "$out/holder-stop.json"
[[ -z $(compute) ]]
CUDA_VISIBLE_DEVICES="$uuid" timeout --signal=TERM --kill-after=45s 90m \
  "$py" -Bu "$runner" run "$lane" "$out" > "$out/stdout.ndjson" 2> "$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/timeout.pid"
rc=0
wait "$worker" || rc=$?
worker=
printf '%s\n' "$rc" > "$out/worker.exit"
if [[ "$rc" == 0 ]]; then
  "$py" -Bu "$runner" verify-lane "$lane" "$out" > "$out/verified.ndjson"
  sha256sum "$out/stdout.ndjson" "$out/verified.ndjson" > "$out/receipts.sha256"
fi
exit "$rc"
