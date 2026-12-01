#!/usr/bin/env bash
# One formal Gemma worker on physical H800 0 or 4. No other GPU is named.
set -Eeuo pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
root=${1:?isolated source root}
out=${2:?new output root}
approved=${3:?source manifest digest}
expected_holder=${4:?authorized holder pid}
gpu=${5:?physical GPU 0 or 4}
tasks=${6:?task argument or ALL}
paths=${7:-native,flow_w2,uniform}
[[ $tasks == ALL || $tasks =~ ^[0-9]+(,[0-9]+)*$ ]] || {
  printf 'refusing tasks=%q: expected ALL or numeric task IDs\n' "$tasks" >&2
  exit 64
}
if [[ $paths == llada_debt || $paths == llada_block ]]; then
  llada_rev=${root#"$base"/runtime/response90-llada-switch-}
  [[ $root == "$base"/runtime/response90-llada-switch-* &&
     -n $llada_rev && $llada_rev != */* ]] || {
    printf 'refusing root=%q: expected %s/runtime/response90-llada-switch-<rev>\n' \
      "$root" "$base" >&2
    exit 65
  }
else
  [[ $paths =~ ^paired_(m0|head|close|switch|block)$ || $paths =~ ^(native|flow_w2|uniform)(,(native|flow_w2|uniform))*$ ]] || {
    printf 'refusing paths=%q\n' "$paths" >&2
    exit 65
  }
  [[ $root == "$base"/runtime/response90-gemma-formal-* ]] || {
    printf 'refusing root=%q: expected %s/runtime/response90-gemma-formal-<rev>\n' \
      "$root" "$base" >&2
    exit 65
  }
fi
[[ $(hostname -s) == amax && ( $gpu == 0 || $gpu == 4 ) && -d $root &&
   $(realpath $root) == $root && ! -e $out ]]
if [[ $paths == llada_debt || $paths == llada_block ]]; then
  [[ $out == "$base/results/response90-llada-switch-$llada_rev-H$gpu" ]] || {
    printf 'refusing out=%q: expected %s/results/response90-llada-switch-%s-H%s\n' \
      "$out" "$base" "$llada_rev" "$gpu" >&2
    exit 66
  }
fi
case $gpu in
  0) uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb; lock=$base/runtime/shared-formal-H0.lock ;;
  4) uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e; lock=$base/runtime/shared-formal-H4.lock ;;
esac
cd "$root"
[[ $(sha256sum source.sha256 | cut -d' ' -f1) == "$approved" ]]
sha256sum --quiet --strict -c source.sha256
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
exec 9<"$lock"
flock -n 9
mkdir -m 700 "$out" "$out/raw"
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [[ $paths == llada_debt || $paths == llada_block ]]; then
  # Known-good LLaDA environment: fixed-baseline-deps are the only extra deps.
  export PYTHONPATH="$root:$base/runtime/fixed-baseline-deps"
else
  export PYTHONPATH="$root:$base/runtime/diffusiongemma-native-20261125/deps:$base/runtime/fixed-baseline-deps"
fi
export HF_HOME="$out/hf" CUDA_CACHE_PATH="$out/cuda" PYTORCH_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=""
compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits | sort -n | xargs; }
holder() {
  "$hold" status "$gpu" 9>&- | "$py" -B -c 'import json,os,sys,pathlib
s, = json.load(sys.stdin)
i,h = s["instance"],s["heartbeat"]
p = pathlib.Path("/proc")/str(s["pid"])
assert s["running"] and s["phase"] == h["phase"] == "running"
assert s["gpu"] == s["gpu_status"]["index"] == int(sys.argv[2])
assert s["pid"] == i["pid"] == h["pid"] and p.stat().st_uid == os.getuid()
assert i["gpu_uuid"] == h["gpu_uuid"] == s["gpu_status"]["uuid"] == sys.argv[1]
assert i["token"] == h["token"] and i["token"].encode() in (p/"cmdline").read_bytes().split(b"\0")
print(s["pid"],i["start_ticks"],h["iterations"],i["memory_gib"],i["duty"],i["matrix_size"])' "$uuid" "$gpu"
}
stable() {
  local allowed=${1:-} pid ticks h rest next_pid next_ticks next_h next_rest
  read -r pid ticks h rest <<<"$(holder)"
  [[ -n $allowed ]] || allowed=$pid
  [[ $pid && $(compute) == "$allowed" ]] || return 1
  sleep 5
  read -r next_pid next_ticks next_h next_rest <<<"$(holder)"
  [[ $pid == "$next_pid" && $ticks == "$next_ticks" && $next_h -gt $h &&
     $(compute) == "$allowed" ]] || return 1
  printf '%s\n' "$allowed"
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
      "$hold" start "$gpu" --timeout 180 --memory-gib 16 --duty 1 --matrix-size 4096 \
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
[[ $(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
stable >"$out/holder-before.txt"
read -r pid _ <"$out/holder-before.txt"
[[ $pid == "$expected_holder" ]]
args=(--gpu "$gpu" --out "$out/raw" --worker "H$gpu" --paths "$paths")
module=experiments.t2t.serving_slots.response90.gemma_formal
case $paths in
  llada_debt) module=experiments.t2t.serving_slots.response90.llada_switch ;;
  llada_block|paired_block) module=tools.response90_block_trace ;;
  paired_*) module=experiments.t2t.serving_slots.response90.gemma_m0_pair ;;
esac
if [[ $tasks != ALL ]]; then
  read -ra task_array <<<"${tasks//,/ }"
  for t in "${task_array[@]}"; do args+=(--task "$t"); done
fi
printf '%q ' "${args[@]}" >"$out/argv.txt"
export CUDA_VISIBLE_DEVICES="$uuid"
"$py" -Bu -m "$module" \
  "${args[@]}" --ready "$out/ready" --go "$out/go" 9>&- \
  >"$out/events.ndjson" 2>"$out/worker.stderr" &
worker=$!
printf '%s\n' "$worker" >"$out/worker.pid"
for ((i=0;i<1200;i++)); do
  if [[ $paths == llada_debt || $paths == paired_switch || $paths == llada_block || $paths == paired_block ]]; then
    # llada_switch writes ready only after its CUDA context and weights are live.
    [[ -f $out/ready ]]
  else
    [[ -f $out/ready || -f $out/raw/manifest.json ]]
  fi && break
  kill -0 "$worker" 2>/dev/null || break
  sleep 1
done
[[ -f $out/ready ]] || { wait "$worker" || true; exit 71; }
stable "$(printf '%s\n' "$pid" "$worker" | sort -n | xargs)" >"$out/holder-pre-release.txt"
released=1
"$hold" stop "$gpu" --force 9>&- >"$out/holder-stop.log" 2>&1
for ((i=0;i<30;i++)); do
  [[ $(compute) == "$worker" ]] && break
  sleep 1
done
[[ $(compute) == "$worker" ]]
touch "$out/go"
wait "$worker"
worker=
[[ -f $out/raw/manifest.json ]]
