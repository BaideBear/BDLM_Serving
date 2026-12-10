#!/usr/bin/env bash
# Run LLaDA ShareGPT batches on one physical GPU of n164.
# usage: llada_sg_queue.sh <gpu> <bs...>
set -uo pipefail
gpu=$1; shift
base=/data1/project_data/gx-erqw-20261123/runtime/sharegpt-retest-1209
holder=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
cd /data1/project_data/gx-erqw-20261123/runtime/llada-test-v1
for bs in "$@"; do
  lane=$base/runs/retest/llada-sg-bs$bs
  if [ -f "$lane/b$bs/n$bs/summary.json" ]; then echo "skip gpu$gpu bs$bs"; continue; fi
  # Wait only for THIS gpu: the holder sits at ~17 GiB, a live run above 20 GiB.
  while [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 20000 ]; do sleep 10; done
  rm -rf "$lane"
  "$holder" start "$gpu" >/dev/null 2>&1 || true
  sleep 15
  # Small batches follow the SDAR rule: measure 256 requests, not the full queue.
  if [ "$bs" -lt 16 ]; then REQ=256; else REQ=1024; fi
  export LLADA_GSM_OUTPUT=$lane LLADA_GSM_MIXEDQ_SHADOW=1 MIXEDQ_SPEED_REQUEST_COUNT=$REQ MIXEDQ_HEADROOM_ARM=include_zero
  export SCHEDULER_ACCEPT_CHECKOUT_DIFF_SHA256=dbc9f56e5796e910271d1b8e6eef0bc6fd91ab1777019c968ba082bdb5722d1d
  export SCHEDULER_GC_OFF=1 SDAR_FAST_VALIDATE=1
  export SCHEDULER_COHORT=sharegpt WORKLOAD_CORPUS=/data1/project_data/gx-erqw-20261123/runtime/sharegpt-serving-v1/input/manifest.json
  export CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini
  # ShareGPT generations are ~10x longer than the old extension90 corpus; the
  # screen's default 2700 s backend timeout kills bs<=2 before they finish.
  export BACKEND_TIMEOUT=7200
  echo "=== gpu$gpu start bs$bs $(date -Is)"
  timeout 5400 bash tools/mixedq_serving_speed_matrix.sh gsm-sealed "$gpu" "$bs" > "$base/runs/retest.lladasg-gpu$gpu-$bs.log" 2>&1
  echo "=== gpu$gpu end bs$bs rc=$? $(date -Is)"
done
echo "QUEUE_GPU${gpu}_DONE"
