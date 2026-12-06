#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=$1 arm=$2 label=$3
export PATH="$PWD/holder-target-bin:$PATH" MIXEDQ_HEADROOM_ARM=include_zero
export SCHEDULER_SPLIT_PRIVATE_READ_PREFIX=1 SCHEDULER_BOUNDED_PREFIX_SCAN=1
export SCHEDULER_PREFIX_ALIAS_INDEX=1 MIXEDQ_REUSE_FRONTIER=1
unset MIXEDQ_STAGE_WAVE_EDITS MIXEDQ_REUSE_BIND_BOUNDS MIXEDQ_DEVICE_WAVE_EDITS
unset MIXEDQ_VERIFY_RUNTIME_PATH MIXEDQ_RETAIN_PHASES MIXEDQ_BIND_ONE_READ
case "$arm" in
    base) ;;
    stage) export MIXEDQ_STAGE_WAVE_EDITS=1 ;;
    layout) export MIXEDQ_REUSE_BIND_BOUNDS=1 ;;
    both) export MIXEDQ_STAGE_WAVE_EDITS=1 MIXEDQ_REUSE_BIND_BOUNDS=1 ;;
    joint) export MIXEDQ_DEVICE_WAVE_EDITS=1 ;;
    *) exit 2 ;;
esac
case "$label" in *witness*) export MIXEDQ_VERIFY_RUNTIME_PATH=1 ;; esac
case "$label" in *phases*) export MIXEDQ_RETAIN_PHASES=1 ;; esac
exec bash tools/mixedq_serving_speed_matrix.sh "$label" "$gpu" 256
