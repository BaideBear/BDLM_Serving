#!/usr/bin/env bash
# Standalone H0 smoke. H4 is never named or changed.
set -Eeuo pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
root=${1:?isolated source root}
out=${2:?new output directory}
approved=${3:?source manifest digest}
expected_holder=${4:?authorized H0 holder pid}
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb
[[ $(hostname -s) == amax && -d $root && $root == $base/runtime/response90-gemma-* &&
   $(realpath $root) == $root && ! -e $out ]]
cd "$root"
[[ $(sha256sum source.sha256 | cut -d' ' -f1) == "$approved" ]]
sha256sum --quiet --strict -c source.sha256
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$root:$base/runtime/diffusiongemma-native-20261125/deps:$base/runtime/fixed-baseline-deps"
export HF_HOME="$out/hf" CUDA_CACHE_PATH="$out/cuda" PYTORCH_ALLOC_CONF=expandable_segments:True
exec 9<"$base/runtime/shared-formal-H0.lock"
flock -n 9
mkdir -m 700 "$out"
export CUDA_VISIBLE_DEVICES=""
"$py" -Bu -m experiments.t2t.serving_slots.response90.gemma_response preflight --out "$out/preflight"
compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits | sort -n | xargs; }
holder() {
  "$hold" status 0 9>&- | "$py" -B -c 'import json,os,sys,pathlib
s, = json.load(sys.stdin)
i,h = s["instance"],s["heartbeat"]
p = pathlib.Path("/proc")/str(s["pid"])
assert s["running"] and s["phase"] == h["phase"] == "running"
assert s["gpu"] == s["gpu_status"]["index"] == 0
assert s["pid"] == i["pid"] == h["pid"] and p.stat().st_uid == os.getuid()
assert p.stat().st_uid == os.getuid() and i["boot_id"] == pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert i["gpu_uuid"] == h["gpu_uuid"] == s["gpu_status"]["uuid"] == sys.argv[1]
assert i["token"] == h["token"] and i["token"].encode() in (p/"cmdline").read_bytes().split(b"\0")
print(s["pid"],i["start_ticks"],h["iterations"],i["memory_gib"],i["duty"],i["matrix_size"])' "$uuid"
}
stable() {
  local allowed=${1:-} pid ticks h rest next_pid next_ticks next_h next_rest
  read -r pid ticks h rest <<<"$(holder)"
  [[ -n $allowed ]] || allowed=$pid
  [[ $pid && $(compute) == "$allowed" ]] || return 1
  sleep 5
  read -r next_pid next_ticks next_h next_rest <<<"$(holder)"
  [[ $pid == "$next_pid" && $ticks == "$next_ticks" && $next_h -gt $h &&
     $(compute) == "$allowed" ]]
  printf '%s %s %s %s\n' "$pid" "$ticks" "$h" "$rest"
}
restore=0 worker= released=0
finish() {
  local rc=${1:-$?} apps= restored=0 found=0
  trap - EXIT
  trap '' TERM INT HUP
  set +e
  if [[ -n $worker ]] && kill -0 "$worker" 2>/dev/null; then
    kill -TERM "$worker" 2>/dev/null
    wait "$worker" 2>/dev/null
  fi
  if [[ $released == 1 ]]; then
    for ((i=0;i<45;i++)); do
      apps=$(compute) || break
      [[ -z $apps ]] && { found=1; break; }
      sleep 2
    done
    if [[ $found == 1 ]]; then
      "$hold" start 0 --timeout 180 --memory-gib 16 --duty 1 --matrix-size 4096 \
        9>&- >"$out/holder-start.log" 2>&1
      for ((i=0;i<12;i++)); do
        if stable >"$out/holder-returned.tmp"; then
          mv "$out/holder-returned.tmp" "$out/holder-returned.txt"
          restored=1
          break
        fi
        sleep 5
      done
    fi
  fi
  [[ $restored == 1 || $released == 0 ]] || rc=70
  printf '%s\n' "$rc" >"$out/launcher.exit"
  exit "$rc"
}
trap finish EXIT
trap 'finish 143' TERM
trap 'finish 130' INT
trap 'finish 129' HUP
[[ $(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
stable >"$out/holder-before.txt"
read -r pid _ <"$out/holder-before.txt"
[[ $pid == "$expected_holder" ]]
export GEMMA_RESPONSE_HOLDER="$pid"
export GEMMA_RESPONSE_SOURCE_SHA256="$approved"
export CUDA_VISIBLE_DEVICES="$uuid"
mkdir -m 700 "$out/raw"
"$py" -Bu -m experiments.t2t.serving_slots.response90.gemma_response run \
  --out "$out/raw" --go "$out/go" 9>&- >"$out/events.ndjson" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" >"$out/worker.pid"
# Cold weights and prefill overlap the official holder, so H0 is never idle.
for ((i=0;i<900;i++)); do
  [[ -f $out/ready || -f $out/raw/failure.json ]] && break
  kill -0 "$worker" 2>/dev/null || break
  sleep 1
done
[[ -f $out/ready ]] || { wait "$worker" || true; exit 71; }
stable "$(printf '%s\n%s\n' "$pid" "$worker" | sort -n | xargs)" >"$out/holder-pre-release.txt"
[[ $(compute) == "$(printf '%s\n%s\n' "$pid" "$worker" | sort -n | xargs)" ]]
released=1
# The identity above was rechecked while the worker was co-resident.  A holder
# has no user state; force avoids a SIGTERM-busy occupancy loop delaying handoff.
"$hold" stop 0 --force 9>&- >"$out/holder-stop.log" 2>&1
for ((i=0;i<30;i++)); do
  [[ $(compute) == "$worker" ]] && break
  sleep 1
done
[[ $(compute) == "$worker" ]]
touch "$out/go"
wait "$worker"
worker=
[[ -f $out/raw/complete.json ]]
