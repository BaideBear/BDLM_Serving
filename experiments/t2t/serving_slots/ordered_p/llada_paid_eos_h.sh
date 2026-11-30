#!/usr/bin/env bash
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
mod=experiments.t2t.serving_slots.ordered_p.llada_paid_eos_formal
formal_sha=15168deaea545cc526b2f3d1323362a624351b7ef20ade58abed5836d7c98ee1
lane=${1:?H0 or H4}
run=${2:?fresh absolute run root}
mode=${3:?preflight or run}
approved=${4:?staged source.sha256 digest}
case "$lane" in
  H0) gpu=0; uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb ;;
  H4) gpu=4; uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e ;;
  *) exit 64 ;;
esac
[[ "$mode" == preflight || "$mode" == run ]]
[[ "$approved" =~ ^[0-9a-f]{64}$ ]]
[[ "$run" == "$base"/results/ordered-mask-right-prefix-1130-v1/llada-paid-eos-h.* &&
   $(realpath "$run") == "$run" && -O "$run" ]]
cd "$run/source"
[[ "$(sha256sum ../source.sha256 | cut -d ' ' -f1)" == "$approved" ]]
sha256sum --quiet --strict -c ../source.sha256
printf '%s  %s\n' "$formal_sha" "${mod//.//}.py" | sha256sum --quiet --strict -c -
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=$base/runtime/t2t-native-1125/frozen90-native/llada21
samples=$base/runtime/t2t-native-1125/prefix90/samples.json
args=(--lane "$lane" --samples "$samples" --reference "$BDLM_LLADA_REFERENCE" --root "$PWD")

verify_stream() {
  "$py" -B - "$lane" "$uuid" "$samples" "$@" <<'PY'
import json
from pathlib import Path
import sys

from bdlm_serving.evaluation import frozen90
from experiments.t2t.serving_slots.ordered_p.llada_paid_eos_formal import LANES, PROTOCOL
from experiments.t2t.serving_slots.ordered_p.llada_paid_eos_probe import digest
from tools.frozen90_six_shards import split

lane, uuid, samples, text = sys.argv[1:5]
tasks = split(frozen90.load_tasks(Path(samples)))[LANES[lane]]
indices = [t["index"] for t in tasks]
records = [json.loads(line) for line in text.splitlines()]
reg, = records
if (reg["kind"], reg["protocol"], reg["lane"], reg["offer"], reg["p"], reg["indices"]) != (
        "registration", PROTOCOL, lane, 4, [1, 8], indices):
    raise ValueError("CPU registration does not match the frozen shard")
if len(tasks) != 15:
    raise ValueError("Expected 15 unique tasks")
if len(sys.argv) == 5:
    raise SystemExit(0)
path = Path(sys.argv[5])
raw = path.read_bytes()
if not raw.endswith(b"\n"):
    raise ValueError("Truncated NDJSON")
rows = [json.loads(line) for line in raw.splitlines()]
if [r["kind"] for r in rows] != ["registration", "start"] + ["case"]*15 + ["complete"]:
    raise ValueError("Incomplete NDJSON event sequence")
if rows[0] != reg or rows[1]["lane"] != lane or rows[1]["gpu"] != uuid:
    raise ValueError("Preflight or physical GPU drift")
hashes = []
for event, task in zip(rows[2:-1], tasks, strict=True):
    row = dict(event)
    row.pop("kind")
    h = row.pop("hash")
    if h != digest(row) or any(row[k] != task[k] for k in ("index", "task_id", "dataset", "seed")):
        raise ValueError(f"Case hash or frozen identity mismatch: {task['index']}")
    if not all(arm["F"] > 0 and arm["Q"] > 0 for arm in (row["S"], row["paid"])):
        raise ValueError(f"Missing arm work: {task['index']}")
    hashes.append(h)
if (rows[-1]["lane"], rows[-1]["indices"], rows[-1]["cases"]) != (lane, indices, hashes):
    raise ValueError("Wrong completion record")
print(json.dumps(dict(lane=lane, cases=len(hashes), indices=indices, case_hashes=hashes)))
PY
}

registration=$(CUDA_VISIBLE_DEVICES="" "$py" -Bu -m "$mod" preflight "${args[@]}")
verify_stream "$registration"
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
# Use the lock namespace of prior n164 formal jobs and serialize each lane.
exec 9>>"$base/runtime/shared-formal-$lane.lock"
flock -n 9
out=$run/$lane
mkdir "$out"
printf '%s\n' "$registration" > "$out/preflight.ndjson"
printf '%s\n' "$approved" > "$out/source-manifest.sha256"
worker=
before_pid=
restore_needed=0

finish() {
  local rc=$? apps= restored after_pid
  trap - EXIT
  trap '' TERM INT HUP
  set +e
  if [[ -n "$worker" ]]; then
    # GNU timeout owns this worker and relays the signal to it.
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
[[ "$(compute)" == "$before_pid" &&
   "$(parse_holder <<<"$("$hold" status "$gpu")")" == "$before_pid" &&
   "$(compute)" == "$before_pid" ]]
restore_needed=1
"$hold" stop "$gpu" 9>&- > "$out/holder-stop.json"
[[ -z "$(compute)" ]]
export CUDA_VISIBLE_DEVICES="$uuid"
timeout --signal=TERM --kill-after=45s 120m "$py" -Bu -m "$mod" run "${args[@]}" \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  > "$out/stdout.ndjson" 2> "$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/timeout.pid"
rc=0
wait "$worker" || rc=$?
worker=
printf '%s\n' "$rc" > "$out/worker.exit"
if [[ "$rc" == 0 ]]; then
  verify_stream "$registration" "$out/stdout.ndjson" > "$out/verified.json"
  sha256sum "$out/stdout.ndjson" "$out/verified.json" > "$out/receipts.sha256"
fi
exit "$rc"
