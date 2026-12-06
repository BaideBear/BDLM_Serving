#!/usr/bin/env bash
# Execute in a sealed checkout alongside the deployment's .so files and gain table.
set -euo pipefail
gpu=$1 n=$2 label=$3
cd "$(dirname "$0")/../.."
export PATH="$PWD/holder-target-bin:$PATH" MIXEDQ_HEADROOM_ARM=include_zero
unset MIXEDQ_BIND_ONE_READ
case "$label" in
  base*) fast=0 ;;
  fast*) fast=1 ;;
  *) exit 2 ;;
esac
export SCHEDULER_SPLIT_PRIVATE_READ_PREFIX=$fast SCHEDULER_BOUNDED_PREFIX_SCAN=$fast
export SCHEDULER_PREFIX_ALIAS_INDEX=$fast MIXEDQ_REUSE_FRONTIER=$fast
case "$label" in *witness) export MIXEDQ_VERIFY_RUNTIME_PATH=1 ;; *) unset MIXEDQ_VERIFY_RUNTIME_PATH ;; esac
case "$label" in *2) export MIXEDQ_RETAIN_PHASES=1 ;; *) unset MIXEDQ_RETAIN_PHASES ;; esac
exec bash tools/mixedq_serving_speed_matrix.sh "rtedge-f3-$label-n$n" "$gpu" "$n"
