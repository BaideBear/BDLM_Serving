#!/usr/bin/env bash
# One frozen-mother timing pilot. Never touch unrelated processes or another GPU.
set -euo pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
root=$(realpath "${1:?isolated source}")
out=$(realpath -m "${2:?new output directory}")
[[ $(hostname -s) == amax && $root == "$base"/runtime/response90-mother-* &&
   $out == "$base"/results/response90-mother-* && ! -e $out ]]
cd "$root"
sha256sum --strict --quiet -c source.sha256
mkdir -m 700 "$out"
uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
py=$base/runtime/venv/bin/python
exec 9<"$base/runtime/shared-formal-H4.lock"
flock -n 9
compute() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader; }
holder() {
    "$hold" status 4 9>&- | python3 -c 'import json, os, sys
s,=json.load(sys.stdin); i=s["instance"]; h=s["heartbeat"]
assert s["running"] and h["phase"]=="running" and s["gpu"]==i["gpu"]==4
assert i["gpu_uuid"]==h["gpu_uuid"]==sys.argv[1] and s["pid"]==h["pid"]==i["pid"]
assert os.stat("/proc/%d"%s["pid"]).st_uid==os.getuid()
print(s["pid"], i["memory_gib"],i["duty"],i["matrix_size"])' "$uuid"
}
before=$(holder)
read -r pid mem duty shape <<<"$before"
[[ $(compute) == "$pid" && $(holder) == "$before" ]]
restore() {
    local rc=$? apps new
    trap - EXIT
    trap '' HUP TERM INT
    set +e
    apps=$(compute)
    if [[ -z $apps ]]; then
        "$hold" start 4 --memory-gib "$mem" --duty "$duty" --matrix-size "$shape" --timeout 180 \
          9>&- >"$out/holder-start.json" || rc=72
    fi
    new=$(holder) || rc=72
    [[ $(compute) == "${new%% *}" && "${new#* }" == "${before#* }" ]] || rc=72
    printf '%s\n' "$new" >"$out/holder-returned"
    printf '%s\n' "$rc" >"$out/exit"
    exit "$rc"
}
trap restore EXIT
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$root:$base/runtime/diffusiongemma-native-20261125/deps:$base/runtime/fixed-baseline-deps"
"$hold" stop 4 9>&- >"$out/holder-stop.json"
[[ -z $(compute) ]]
timeout --kill-after=15 420 "$py" -Bu -m experiments.t2t.serving_slots.response90.mother_timing \
    "$out/receipt.json" >"$out/steps.ndjson" 2>"$out/stderr"
