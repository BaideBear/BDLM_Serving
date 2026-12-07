#!/usr/bin/env bash
# Opt-in repair replay. The original h30-bs16 failure is never overwritten.
set -euo pipefail
export SDAR_ROOT=/data1/project_data/gx-erqw-20261123
export SDAR_RUNTIME=$SDAR_ROOT/runtime/mixedq-srt-1201
export SDAR_MIXEDQ_SOURCE=$SDAR_RUNTIME/sdar-resident-drain-r1-code
base=$SDAR_RUNTIME/sdar-mixedq-buffered-h10-r1
export SDAR_TIMING=$base/time.json SDAR_GAINS=$base/gains.npz
export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
export SDAR_RESIDENT_EOS_DRAIN=1 PYTORCH_ALLOC_CONF=expandable_segments:True
case ${1:?batch} in
    16) gpu=0;;
    32) gpu=4;;
    *) exit 2;;
esac
exec bash "$SDAR_MIXEDQ_SOURCE/experiments/sdar-serving/run_mixedq_fifo.sh" run "$gpu" "$1" 30 \
    "$SDAR_RUNTIME/sdar-resident-drain-r1/h30-bs$1"
