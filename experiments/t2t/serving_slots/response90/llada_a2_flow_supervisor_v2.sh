#!/usr/bin/env bash
# A2 -> flow2 supervisor v2 (fixed audit path): wait for the exact native PID, free GPU, paired
# parity (measured widths/F + token digest), audited single-case receipt, then
# the full 90 flow2 into the same stage's formal/flow2. Never touches A3.
set -u
stage=${1:?stage}; native_pid=${2:?native pid}
uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5
mod=experiments.t2t.serving_slots.response90
log=$stage/supervisor.log
issue=$stage/ISSUE-flow2
say(){ printf '%s %s\n' "$(date -Is)" "$*" >> "$log"; }
say "start pid=$native_pid stage=$stage"
for _ in $(seq 1 1800); do kill -0 "$native_pid" 2>/dev/null || break; sleep 20; done
kill -0 "$native_pid" 2>/dev/null && { say "native pid still alive; abort"; echo native_alive > "$issue"; exit 75; }
say "native pid exited; waiting for A2 to drain"
for _ in $(seq 1 60); do
  apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
  mem=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [[ -z "$apps" && "$mem" -lt 500 ]] && break
  sleep 10
done
if [[ -n "$apps" || "${mem:-9999}" -ge 500 ]]; then say "A2 busy apps=$apps mem=$mem"; echo busy > "$issue"; exit 75; fi
cd "$stage/source"
export CUDA_VISIBLE_DEVICES=$uuid PYTHONPATH=$PWD:/gs/env/fixed-baseline-deps
export PYTHONDONTWRITEBYTECODE=1 HF_HOME=$stage/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
py=/gs/env/venv-llada/bin/python
say "paired trace start"
$py -B -m $mod.llada_flow_trace A2 --task 0 --cap 512 > "$stage/flow2-trace.json" 2> "$stage/flow2-trace.err" || {
  say "trace failed rc=$?"; echo trace_failed > "$issue"; exit 1; }
$py - "$stage/flow2-trace.json" <<'PY' || { say "parity failed"; echo parity_failed > "$issue"; exit 2; }
import json,sys
d=json.load(open(sys.argv[1])); c=d["compare"]
ok=(c["same_sequence"] and c["orig_sum"]==c["mine_sum"] and c["orig_dual"]==c["mine_dual"]
    and c["output_equal"] and c["mine_end"]["F"]==c["orig_ticks"] and c["mine_end"]["Q"]==c["orig_sum"])
print(json.dumps({"ok":ok,"compare":c},indent=1))
raise SystemExit(0 if ok else 3)
PY
AUD=$stage/source/experiments/t2t/serving_slots/response90/llada_formal_audit.py
[[ -f $AUD ]] || { say "audit script missing at $AUD"; echo audit_missing > "$issue"; exit 3; }
say "parity ok; single-case audited receipt"
mkdir -p "$stage/queue/flow2" "$stage/formal/flow2"
bash "$stage/run.sh" "$stage" flow2 --tasks 0-0 --link-test --out "$stage/queue/flow2" > "$stage/queue-case.log" 2>&1 || {
  say "single case failed"; echo single_failed > "$issue"; exit 4; }
$py "$stage/source/experiments/t2t/serving_slots/response90/llada_formal_audit.py" "$stage/queue" --paths flow2 --tasks 90 --json "$stage/queue/audit.json" > "$stage/queue/audit.out" 2>&1
$py - "$stage/queue/audit.json" <<'PY' || { say "audit failed"; echo audit_failed > "$issue"; exit 5; }
import json,sys
d=json.load(open(sys.argv[1]))
raise SystemExit(0 if d["present_groups"]==1 and not d["problems"] else 6)
PY
$py - "$stage/queue/flow2/00.jsonl" "$stage/flow2-trace.json" <<'PY' || { say "digest mismatch"; echo digest_mismatch > "$issue"; exit 6; }
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]; end=rows[-1]
ref=json.load(open(sys.argv[2]))["compare"]["orig_hash"]
raise SystemExit(0 if end.get("output_sha256")==ref else 7)
PY
say "waiting for A2 to drain after the single case"
for _ in $(seq 1 60); do
  apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
  mem=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [[ -z "$apps" && "$mem" -lt 500 ]] && break
  sleep 5
done
say "queueing flow2 0-89"
nohup bash "$stage/run.sh" "$stage" flow2 --tasks 0-89 --out "$stage/formal/flow2" \
  > "$stage/flow2.log" 2> "$stage/flow2.err" &
echo "$!" > "$stage/flow2.pid"
say "flow2 launched pid=$(cat "$stage/flow2.pid")"
