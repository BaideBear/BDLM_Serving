#!/usr/bin/env bash
# H4 matched-six: fresh stock Flow W1 on H4, then the W2/combined report.
set -euo pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
run=$base/results/llada-flow-w1-port-h4-matched6-v1
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e
gpu=4
mkdir -p "$run"
exec 9>"$run/.lock"
flock -n 9 || { echo "lock held" >&2; exit 75; }
[[ -f "$run/llada_flow_h4_matched6.py" ]]
[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
"$hold" status "$gpu" > "$run/holder-before.json"
pid=$($py -c 'import json,sys;s,=json.load(open(sys.argv[1]));assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2];print(s["pid"])' "$run/holder-before.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]
holder_stopped=0
restore() {
  rc=$?
  set +e
  if [[ "$holder_stopped" == 1 ]]; then
    "$hold" start "$gpu" --timeout 180 > "$run/holder-after.json" 2>&1
    "$hold" status "$gpu" > "$run/holder-after-status.json" 2>/dev/null
    python3 - "$run" "$gpu" "$uuid" <<'PY'
import json,sys,subprocess,time,os
out,gpu,uuid=sys.argv[1],int(sys.argv[2]),sys.argv[3]
s=json.load(open(out+"/holder-after-status.json"))[0]
apps=[int(x) for x in subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid","--format=csv,noheader"]).decode().split() if x.strip()]
rec=dict(schema="gpu-holder-restore-independent-v1",gpu=gpu,uuid=uuid,checked_at_epoch=int(time.time()),
         compute_pids=apps,only_holder_compute=(len(apps)==1 and apps[0]==s["pid"]),
         holder_pid=s["pid"],holder_running=bool(s["running"]),holder_phase=s["phase"],
         heartbeat_updated_at=s.get("heartbeat",{}).get("updated_at"),
         heartbeat_iterations=s.get("heartbeat",{}).get("iterations"),
         action="start_timeout_180",timeout_used=180,trap_receipt="holder-after.json")
open(out+"/holder-restore-independent.json","w").write(json.dumps(rec,sort_keys=True,indent=1)+"\n")
print(json.dumps(rec,sort_keys=True))
if rec.get("error") or not rec["only_holder_compute"]: sys.exit(3)
PY
  fi
  exit "$rc"
}
trap restore EXIT
"$hold" stop "$gpu" > "$run/holder-stop.json"
holder_stopped=1
[[ -z $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]') ]]
export CUDA_VISIBLE_DEVICES="$uuid"
export PYTHONPATH="$run:/data1/project_data/gx-erqw-20261123/results/llada-flow-w1-port-h4-six-v1:/data1/project_data/gx-erqw-20261123/runtime/llada-ibs-q16-paid-agreement-frozen90-h0-v1:/data1/project_data/gx-erqw-20261123/runtime/fixed-baseline-deps"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
"$py" -Bu "$run/llada_flow_h4_matched6.py" run-w1 > "$run/w1-worker.jsonl" 2> "$run/w1-worker.stderr"
"$py" -B "$run/llada_flow_h4_matched6.py" report > "$run/report.log" 2>&1
