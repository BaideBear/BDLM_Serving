#!/usr/bin/env bash
# Q32 .85/.50 mask-free paid post-edit r3 (pilot key fix): H4 only. Lock, UUID, holder handoff,
# restore with --timeout 180 and require the holder as the sole compute PID.
set -euo pipefail
umask 077

base=/data1/project_data/gx-erqw-20261123
root=$base/results/ordered-mask-right-prefix-1130-v1
run=$root/llada-q32-post-edit-h4-r3
parent=$root/llada-v5-b32-A1-r3.rGG52I
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
module=experiments.t2t.serving_slots.ordered_p.llada_q32_post_edit
action=${1:-preflight}
gpu=4
uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e

sha() { sha256sum "$1" | awk '{print $1}'; }
mkdir -p "$run"
exec 9>"$run/.lock"
flock -n 9 || { echo "run lock already held" >&2; exit 75; }

[[ -d "$run/source" && -f "$run/frozen-p.json" && -f "$run/ours.sha256" ]]
[[ -d "$parent/source" && -f "$parent/frozen-p.json" ]]
[[ $(sha "$run/frozen-p.json") == e1f1b143b5bfe5eea340b5aba6ee27fdd78731b29389f12b487d75d03ad4036a ]]
cd "$run/source"
sha256sum --quiet -c "$run/source.sha256"
sha256sum --quiet -c ../ours.sha256

export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
export BDLM_LLADA_REFERENCE=$base/runtime/t2t-native-1125/frozen90-native/llada21
CUDA_VISIBLE_DEVICES="" "$py" -B -c "import $module" >/dev/null

args=(--out "$run/H4"
      --samples "$base/runtime/t2t-native-1125/prefix90/samples.json"
      --reference "$BDLM_LLADA_REFERENCE"
      --checkpoint /data0/ysy/models/LLaDA2.1-mini
      --frozen-p "$run/frozen-p.json")

if [[ "$action" == preflight ]]; then
  CUDA_VISIBLE_DEVICES="" "$py" -Bu -m "$module" "${args[@]}" --preflight
  exit 0
fi
[[ "$action" == run ]]

[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
"$hold" status "$gpu" > "$run/preflight-H4-holder.json"
pid=$("$py" -c 'import json,sys; s,=json.load(open(sys.argv[1])); assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2]; print(s["pid"])' \
  "$run/preflight-H4-holder.json" "$uuid")
[[ $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) == "$pid" ]]

out=$run/H4
mkdir "$out"
[[ ! -e "$out/registration.json" && ! -e "$out/worker.pid" && ! -e "$out/exit" ]]
"$hold" status "$gpu" > "$out/holder-before.json"
pid=$("$py" -c 'import json,sys; s,=json.load(open(sys.argv[1])); assert s["running"] and s["instance"]["gpu_uuid"]==sys.argv[2]; print(s["pid"])' \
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
import json,sys,subprocess,hashlib,time
out,gpu,uuid=sys.argv[1],int(sys.argv[2]),sys.argv[3]
s=json.load(open(out+"/holder-after-status.json"))[0]
apps=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid","--format=csv,noheader"]).decode().split()
apps=[int(x) for x in apps if x.strip()]
rec=dict(schema="gpu-holder-restore-independent-v1",gpu=gpu,uuid=uuid,checked_at_epoch=int(time.time()),
         compute_pids=apps,only_holder_compute=(len(apps)==1 and apps[0]==s["pid"]),
         holder_pid=s["pid"],holder_running=bool(s["running"]),holder_phase=s["phase"],
         heartbeat_updated_at=s.get("heartbeat",{}).get("updated_at"),heartbeat_iterations=s.get("heartbeat",{}).get("iterations"),
         action="start_timeout_180",timeout_used=180,
         trap_receipt="holder-after.json",untouched=["H4/exit"],
         exit_file_present=__import__("os").path.exists(out+"/exit"))
if not rec["only_holder_compute"] or not rec["holder_running"]:
    rec["error"]="holder not sole/running after timeout-180 restore"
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
"$py" -Bu -m "$module" "${args[@]}" >"$out/worker.jsonl" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" > "$out/worker.pid"
set +e
wait "$worker"; rc=$?
printf '%s\n' "$rc" > "$out/exit"
exit "$rc"
