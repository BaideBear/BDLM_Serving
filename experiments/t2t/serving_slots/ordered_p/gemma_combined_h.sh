#!/usr/bin/env bash
# Gemma unified-fixed-request H4 harness. One card only: lock, UUID, holder
# stop, trap restore --timeout 180, verify sole compute PID and heartbeat.
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
root=$base/results/ordered-mask-right-prefix-1130-v1
run=$root/gemma-combined-h4-v1
parent=$root/gemma-v5-b256-l-A3-q7x2/src
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
module=experiments.t2t.serving_slots.ordered_p.gemma_combined_h
gpu=4
uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e
mode=${1:-preflight}
q=${2:-}
indices=${3:-}
sha() { sha256sum "$1" | awk '{print $1}'; }

mkdir -p "$run"
exec 9>"$run/.lock"
flock -n 9 || { echo "run lock already held" >&2; exit 75; }
[[ -d "$run/source" && -f "$run/ours.sha256" ]]
cd "$run/source"
sha256sum --quiet -c ../ours.sha256

export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$base/runtime/diffusiongemma-native-20261125/deps:$base/runtime/fixed-baseline-deps:$base/runtime/formal90-7a38ffc/src"
export HF_HOME=/data1/project_data/gx-erqw-20261123/runtime/hf-cache
CUDA_VISIBLE_DEVICES="" "$py" -B -c "import $module" >/dev/null

args=(--checkpoint /data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195)
if [[ "$mode" == preflight ]]; then
  CUDA_VISIBLE_DEVICES="" "$py" -Bu -m "$module" preflight "${args[@]}"
  exit 0
fi
[[ -n "$q" && "$q" =~ ^(256|512)$ ]]
[[ "$mode" =~ ^(parent-reference|qualify|run)$ ]]
out=$run/H4/$mode-q$q
if [[ "$mode" == run ]]; then out=$run/H4/run-q$q; fi
mkdir -p "$run/H4"
[[ ! -e "$out" ]]

[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
"$hold" status "$gpu" > "$run/preflight-H4-holder.json"
pid=$($py -c 'import json,sys;s,=json.load(open(sys.argv[1]));assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2];print(s["pid"])' \
  "$run/preflight-H4-holder.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]
[[ ! -e "$out/worker.pid" && ! -e "$out/exit" ]]
mkdir "$out"
"$hold" status "$gpu" > "$out/holder-before.json"
pid=$($py -c 'import json,sys;s,=json.load(open(sys.argv[1]));assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2];print(s["pid"])' \
  "$out/holder-before.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]

holder_stopped=0
restore_holder() {
  rc=$?
  set +e
  if [[ "$holder_stopped" == 1 ]]; then
    "$hold" start "$gpu" --timeout 180 > "$out/holder-after.json" 2>&1
    "$hold" status "$gpu" > "$out/holder-after-status.json" 2>/dev/null
    python3 - "$out" "$gpu" "$uuid" <<'PY'
import json,sys,subprocess,hashlib,time,os
out,gpu,uuid=sys.argv[1],int(sys.argv[2]),sys.argv[3]
try:
    s=json.load(open(out+"/holder-after-status.json"))[0]
    apps=[int(x) for x in subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid","--format=csv,noheader"]).decode().split() if x.strip()]
    rec=dict(schema="gpu-holder-restore-independent-v1",gpu=gpu,uuid=uuid,checked_at_epoch=int(time.time()),
             compute_pids=apps,only_holder_compute=(len(apps)==1 and apps[0]==s["pid"]),
             holder_pid=s["pid"],holder_running=bool(s["running"]),holder_phase=s["phase"],
             heartbeat_updated_at=s.get("heartbeat",{}).get("updated_at"),
             heartbeat_iterations=s.get("heartbeat",{}).get("iterations"),
             action="start_timeout_180",timeout_used=180,trap_receipt="holder-after.json",
             untouched=["H4/exit"])
    if not rec["only_holder_compute"] or not rec["holder_running"]:
        rec["error"]="holder not sole/running after timeout-180 restore"
except Exception as exc:
    rec=dict(schema="gpu-holder-restore-independent-v1",gpu=gpu,uuid=uuid,action="start_timeout_180",
             error=f"{type(exc).__name__}: {exc}")
open(out+"/holder-restore-independent.json","w").write(json.dumps(rec,sort_keys=True,indent=1)+"\n")
print(json.dumps(rec,sort_keys=True))
if rec.get("error"): sys.exit(3)
PY
  fi
  exit "$rc"
}
trap restore_holder EXIT
"$hold" stop "$gpu" > "$out/holder-stop.json"
holder_stopped=1
[[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]') ]]
export CUDA_VISIBLE_DEVICES="$uuid"
"$py" -Bu -m "$module" "$mode" --q "$q" --indices "$indices" --out "$out" "${args[@]}" \
  >"$out/worker.jsonl" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/worker.pid"
set +e
wait "$worker"; rc=$?
printf '%s\n' "$rc" > "$out/exit"
exit "$rc"
