#!/usr/bin/env bash
# Start once on n164. The sampler and profiler own the GPUs until their
# guarded runs end. Preparation is CPU-only; measurements use GPU handoff.
set -euo pipefail
umask 077
: "${SDAR_RUNTIME:?}" "${SDAR_ROOT:?}" "${SDAR_MIXEDQ_SOURCE:?}" "${SDAR_W2_PID:?}" "${SDAR_TIME_PID:?}"
d=$SDAR_RUNTIME
bundle=${1:?fresh result directory}
[[ $bundle == /* ]]
mkdir "$bundle"
cd "$SDAR_MIXEDQ_SOURCE"
py=$d/venv/bin/python
export PYTHONPATH="$PWD:$d/sdar-mixedq-model-v2:$d/sglang-llada-prefill-kv-1204-v1/python:/data1/project_data/gx-loopep-20261119/fastenv/lib/python3.12/site-packages"
export PYTORCH_ALLOC_CONF=expandable_segments:True
timing=$d/sdar-time-staggered-missing-r2
w2=$d/sdar-stock-w2-replay-v10
while kill -0 "$SDAR_TIME_PID" 2>/dev/null; do sleep 10; done
export SDAR_TIMING=$bundle/time.json
"$py" -B -m experiments.sdar-serving.policy_timing \
    "$d/sdar-timedb-146feea-full-spread-gpu0-20261207-115623/profile" \
    "$d/sdar-timedb-f4791bc-firstopen-fullspread-gpu0-20261207-134803/profile" \
    "$timing/profile" --out "$SDAR_TIMING"
while kill -0 "$SDAR_W2_PID" 2>/dev/null; do sleep 15; done
pilot=$d/sdar-stock-w2-q0-h4-v10
shards=("$pilot/stock-w2")
for ((lo=1;lo<180;lo+=8)); do
    hi=$((lo+7)); ((hi<=179)) || hi=179
    printf -v shard '%s-%03d-%03d/stock-w2' "$w2" "$lo" "$hi"
    shards+=("$shard")
done
for shard in "${shards[@]}"; do
    "$py" -c 'import json,sys; j=json.load(open(sys.argv[1])); assert j["ok"] and j["exit_code"]==0 and j["holder_restored"] and j["kind"]=="stock-w2"' "${shard%/stock-w2}/handoff.json"
done
index=$("$py" -B -m experiments.sdar-serving.atlas_export \
    --attribution "$d/sdar-native-uniform-180-attribution-r1.json" \
    --out "$bundle/atlas.json" "${shards[@]}")
export SDAR_GAINS=$bundle/gains.npz
"$py" -B -m bdlm_serving.runtime.mixedq_gain_table "$bundle/atlas.json" "$SDAR_GAINS" \
    --model sdar --index-sha256 "$index"
hash() { sha256sum "$1" | cut -d' ' -f1; }
SDAR_GAINS_SHA256=$(hash "$SDAR_GAINS")
SDAR_TIMING_SHA256=$(hash "$SDAR_TIMING")
SDAR_ATLAS_SHA256=$(hash "$bundle/atlas.json")
export SDAR_GAINS_SHA256 SDAR_TIMING_SHA256 SDAR_ATLAS_SHA256
sha256sum "$SDAR_TIMING" "$SDAR_GAINS" "$bundle/atlas.json" > "$bundle/inputs.sha256"
run_series() {
    local gpu=$1 bs out
    shift
    for bs in "$@"; do
        out=$bundle/h10-bs$bs
        if ! bash experiments/sdar-serving/run_mixedq_fifo.sh run "$gpu" "$bs" 10 "$out"; then
            "$py" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); h=json.loads((p/"handoff.json").read_bytes()); r=json.loads((p/"mixedq-fifo/receipt.json").read_bytes()); assert h["holder_restored"] and not h["ok"] and r["status"]=="oom"' "$out" || return 1
        fi
    done
}
run_series 0 16 64 256 > "$bundle/gpu0.log" 2>&1 & p0=$!
run_series 4 32 128 > "$bundle/gpu4.log" 2>&1 & p4=$!
rc=0
wait "$p0" || rc=1
wait "$p4" || rc=1
exit "$rc"
