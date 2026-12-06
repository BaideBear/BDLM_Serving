#!/usr/bin/env bash
# Use the fixed +10% FIFO/holder protocol; use unique names for every lane.
set -euo pipefail
gpu=$1 mode=$2 label=$3
cd "$(dirname "$0")/../.."
case "$mode" in
    control) unset MIXEDQ_GPU_INPUT_PACKET ;;
    first) export MIXEDQ_GPU_INPUT_PACKET=1 ;;
    resident) export MIXEDQ_GPU_INPUT_PACKET=resident ;;
    *) exit 2 ;;
esac
exec bash experiments/runtime_edge/run_joint.sh "$gpu" base "$label"
