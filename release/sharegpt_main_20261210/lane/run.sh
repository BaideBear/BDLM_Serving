#!/usr/bin/env bash
export PATH=/data1/project_data/gx-loopep-20261119/fastenv/bin:$PATH
set -uo pipefail
model=$1; gpu=$2; bs=$3; out=$4
if [[ $bs -lt 16 ]]; then export MIXEDQ_MEASUREMENT_COUNT=256 MIXEDQ_WARMUP_COUNT=64; fi
W=/data1/project_data/gx-erqw-20261123/runtime/sharegpt-serving-v1/input/manifest.json
if [[ $model == llada ]]; then
  cd /data1/project_data/gx-erqw-20261123/runtime/llada-test-v1
  export LLADA_GSM_MIXEDQ_CODE_ROOT=$PWD
  export LLADA_GSM_WORKLOAD=$W LLADA_GSM_CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini LLADA_GSM_OUTPUT=$out
  export SCHEDULER_SDAR_FAST=1 SDAR_PLAN_DP=0
  export SCHEDULER_ACCEPT_CHECKOUT_DIFF_SHA256=dbc9f56e5796e910271d1b8e6eef0bc6fd91ab1777019c968ba082bdb5722d1d
  bash release/llada_gsm/run.sh --arm mixedq --batch "$bs" --workload "$W" --checkpoint /data0/ysy/models/LLaDA2.1-mini --output "$out" --gpu "$gpu"
else
  cd /data1/project_data/gx-erqw-20261123/runtime/gsm8k-sdar-timed-1209/code
  export SDAR_ROOT=/data1/project_data/gx-erqw-20261123
  export SDAR_RUNTIME=$SDAR_ROOT/runtime/mixedq-srt-1201
  export SDAR_MIXEDQ_SOURCE=$PWD SDAR_NATIVE_SOURCE=$PWD
  export SDAR_GAINS=$PWD/release/inputs/sdar/gains.npz SDAR_TIMING=$PWD/release/inputs/sdar/time.json
  export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
  export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
  export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
  export GSM_WORKLOAD=$W BDLM_KV_READ_POLICY=clean SDAR_PAIRED_FIFO_KV_POOL=1
  export SDAR_GC_OFF=1 SDAR_FAST_VALIDATE=1
export SCHEDULER_SDAR_FAST=1 SCHEDULER_SDAR_BATCH_SAMPLE=1 SDAR_LAZY_QUOTE=1
  export PYTORCH_ALLOC_CONF=expandable_segments:True
  bash release/sdar_gsm/run_gsm_mixedq.sh "$gpu" "$bs" "$out"
fi
rc=$?
echo $rc > "$out.exit"
