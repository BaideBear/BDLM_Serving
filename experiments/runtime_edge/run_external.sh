#!/usr/bin/env bash
# Run from the sealed H800 snapshot with the FIFO assets (see PROFILE256.md).
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=$1 arm=$2 label=$3
unset MIXEDQ_SET_WINDOWS MIXEDQ_SCORE_RECEIPTS MIXEDQ_COMPACT_EVENT
case "$arm" in
    control) ;;
    windows) export MIXEDQ_SET_WINDOWS=1 ;;
    scores) export MIXEDQ_SCORE_RECEIPTS=1 ;;
    windows_scores) export MIXEDQ_SET_WINDOWS=1 MIXEDQ_SCORE_RECEIPTS=1 ;;
    events) export MIXEDQ_COMPACT_EVENT=1 ;;
    *) exit 2 ;;
esac
exec bash experiments/runtime_edge/run_joint.sh "$gpu" base "$label"
