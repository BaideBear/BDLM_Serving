#!/usr/bin/env bash
# Registered SDAR comparison profile; the underlying launcher owns n164 handoff.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
gpu=${1:?physical GPU 0 or 4}
batch=${2:?batch}
manifest=${3:?frozen manifest}
out=${4:?fresh absolute output path}
: "${SDAR_ROOT:?set SDAR_ROOT to the checkpoint/runtime root}"
: "${SDAR_RUNTIME:?set SDAR_RUNTIME to the prepared SGLang runtime}"
[[ "$batch" =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
export GSM_WORKLOAD
GSM_WORKLOAD=$(cd "$(dirname "$manifest")" && pwd)/$(basename "$manifest")
[[ -f "$GSM_WORKLOAD" ]]
export SDAR_MIXEDQ_SOURCE="$root" SDAR_ROOT SDAR_RUNTIME
export SDAR_GAINS="$root/release/inputs/sdar/gains.npz"
export SDAR_TIMING="$root/release/inputs/sdar/time.json"
export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
export BDLM_KV_READ_POLICY=clean SDAR_PAIRED_FIFO_KV_POOL=1
export SDAR_HEADROOM_PERCENT=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export SDAR_TIMEOUT="${SDAR_TIMEOUT:-7200}"
unset MIXEDQ_MEASUREMENT_COUNT
if [[ -n "${BDLM_FIXED_Q_ARM:-}" ]]; then
    [[ "$batch" == 64 ]]
    export MIXEDQ_WARMUP_COUNT=0
else
    if [[ "$batch" -lt 16 && ${BDLM_QUALITY_SPEED_QUEUE:-0} != 1 ]]; then
        export MIXEDQ_MEASUREMENT_COUNT=256
    fi
    if [[ "$batch" -le 64 ]]; then
        export MIXEDQ_WARMUP_COUNT=$((4 * batch))
    else
        export MIXEDQ_WARMUP_COUNT=256
    fi
fi
exec bash "$root/release/sdar_gsm/run_gsm_mixedq.sh" "$gpu" "$batch" "$out"
