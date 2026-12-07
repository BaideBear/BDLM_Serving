#!/usr/bin/env bash
# Repeat only the two GSM8K OOM cells, preserving the registered BS256 KV pool.
set -euo pipefail
gpu=${1:?gpu}; dest=${2:?new absolute directory}
src=$(cd "$(dirname "$0")/../.." && pwd)
[[ $dest == /* && ! -e $dest && $gpu =~ ^(0|4)$ ]]
export SDAR_ROOT=${SDAR_ROOT:?} SDAR_RUNTIME=${SDAR_RUNTIME:?} GSM_WORKLOAD=${GSM_WORKLOAD:?}
export SDAR_MIXEDQ_SOURCE=$src SDAR_NATIVE_SOURCE=$src
export SDAR_GAINS=$src/release/inputs/sdar/gains.npz SDAR_TIMING=$src/release/inputs/sdar/time.json
export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
export PYTORCH_ALLOC_CONF=expandable_segments:True
[[ $(sha256sum "$GSM_WORKLOAD" | cut -d' ' -f1) == ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67 ]]
bash "$src/release/sdar_gsm/run_lane.sh" mixedq "$gpu" "$dest" 128
bash "$src/release/sdar_gsm/run_gsm_bs256_pool.sh" mixedq "$gpu" 320000 "$dest/bs256"
