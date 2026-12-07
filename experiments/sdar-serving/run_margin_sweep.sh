#!/usr/bin/env bash
# Run prepare once on n164 and then lane 0 and lane 4 concurrently.
set -euo pipefail
umask 077
export SDAR_ROOT=/data1/project_data/gx-erqw-20261123
export SDAR_RUNTIME=$SDAR_ROOT/runtime/mixedq-srt-1201
export SDAR_MIXEDQ_SOURCE=$SDAR_RUNTIME/sdar-staggered-time-r1-code
d=$SDAR_RUNTIME
base=$d/sdar-mixedq-buffered-h10-r1
bundle=$d/sdar-llada-margin-sweep-r1
tag=llada-edge-margin-r1
if [[ ${1:-} == prepare ]]; then
    sha256sum -c "$base/inputs.sha256"
    mkdir "$bundle"
    for file in gains.npz atlas.json time.json; do ln -s "$base/$file" "$bundle/$file"; done
    for pct in 20 30; do
        src=$bundle/llada-h$pct
        cp -a "$d/fixed-batch-edge-r2-code" "$src"
        "$d/venv/bin/python" - "$src/experiments/soft_headroom10/settings.json" "$pct" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
cfg = json.loads(p.read_text())
assert cfg["decoder_latency_margin"] == 0.1
cfg["decoder_latency_margin"] = int(sys.argv[2]) / 100
p.write_text(json.dumps(cfg, indent=2) + "\n")
PY
    done
    exit 0
fi
gpu=${1:?expected prepare, 0 or 4}
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SDAR_GAINS=$base/gains.npz SDAR_TIMING=$base/time.json
export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
case "$gpu" in
    0) llada_bs=(32 128 256); sdar_bs=(16 64 256);;
    4) llada_bs=(64 16); sdar_bs=(32 128);;
    *) exit 2;;
esac
run_llada() {
    local pct=$1 bs=$2 src=$bundle/llada-h$1
    PATH="$src/holder-target-bin:$PATH" MIXEDQ_HEADROOM_ARM=include_zero \
        bash "$src/tools/mixedq_serving_speed_matrix.sh" "$tag-h$pct-n$bs" "$gpu" "$bs"
}
run_sdar() {
    bash "$SDAR_MIXEDQ_SOURCE/experiments/sdar-serving/run_mixedq_fifo.sh" \
        run "$gpu" "$2" "$1" "$bundle/h$1-bs$2"
}
for bs in "${sdar_bs[@]}"; do run_sdar 0 "$bs"; done
for pct in 20 30; do
    for bs in "${llada_bs[@]}"; do run_llada "$pct" "$bs"; done
    for bs in "${sdar_bs[@]}"; do run_sdar "$pct" "$bs"; done
done
printf 'complete\n' > "$bundle/gpu$gpu.done"
