#!/usr/bin/env bash
# Reuse the sealed tuned executor for controlled cap, reclamation and stage comparisons.
set -euo pipefail
umask 077
[[ $# == 3 || $# == 4 ]] || {
  echo "usage: $0 CAP_RUN_ID {0|4} {check|run} [abba|near-optimus|equal-q-optimus|host-kv-match128|host-kv-match256|async-prefill|host-fa2-plan|packed-decoder-readback|reclaim-probe|batched-reclaim|stage-bias|stage-bias-tight|stage-bias-factorial|solver-comparison|solver-shadow|solver-replay]" >&2; exit 2;
}
run=$1
export GPU=$2
mode=$3
preset=${4:-abba}
[[ "$run" =~ ^[A-Za-z0-9][A-Za-z0-9_-]+$ && ( "$mode" == check || "$mode" == run ) ]]
root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
sealed=$root/scheduler-standalone-prefill-moe-1796398295
src=$sealed
baseline=$root/scheduler-tuned-runtime-rows-1796399624-q3963-first-h0
deps=/data1/project_data/gx-loopep-20261119/fastenv
export SCHEDULER_PROFILE_HOST=0
export SCHEDULER_BATCH_KV_RECLAIMS=0
export SCHEDULER_STAGE_BIAS=
export SCHEDULER_NUMERIC_SOLVER=
export SCHEDULER_SAME_STATE_PROBE=0
stages=()
solvers=()
prompt_checks=()
host_fa2_metadata=()
packed_decoder_readback=()
host_kv_leases=()
prefix_facts=()
compact_ownership=()
slot_prefix=()
case "$preset:$GPU" in
  abba:0) n=256; seed=20261206; targets=(3072 3963 3963 3072) ;;
  abba:4) n=128; seed=20261204; targets=(1160 2009 2009 1160) ;;
  near-optimus:0) n=256; seed=20261206; targets=(2320) ;;
  near-optimus:4) n=128; seed=20261204; targets=(1160); export SCHEDULER_PROFILE_HOST=1 ;;
  equal-q-optimus:0|equal-q-optimus:4) n=256; seed=20261206; targets=(2320) ;;
  async-prefill:0|async-prefill:4)
    n=256; seed=20261206; targets=(2320 2320); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then prompt_checks=(0 1); else prompt_checks=(1 0); fi
    ;;
  host-fa2-plan:0|host-fa2-plan:4)
    n=256; seed=20261206; targets=(2320 2320); prompt_checks=(1 1); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then host_fa2_metadata=(0 1); else host_fa2_metadata=(1 0); fi
    ;;
  packed-decoder-readback:0|packed-decoder-readback:4)
    n=256; seed=20261206; targets=(2320 2320); prompt_checks=(1 1); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then packed_decoder_readback=(0 1); else packed_decoder_readback=(1 0); fi
    ;;
  host-kv-leases:0|host-kv-leases:4)
    n=128; seed=20261204; targets=(1160 1160); prompt_checks=(1 1); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then host_kv_leases=(0 1); else host_kv_leases=(1 0); fi
    ;;
  host-kv-match8:[04]|host-kv-match32:[04]|host-kv-match128:[04]|host-kv-match256:[04])
    n=${preset#host-kv-match}
    case "$n" in
      8|32) seed=20261204; targets=("${HOST_KV_ROW_TARGET:?set from the same-card Optimus reference}") ;;
      128) seed=20261204; targets=("${HOST_KV_ROW_TARGET:-1150}") ;;
      256) seed=20261206; targets=("${HOST_KV_ROW_TARGET:-2320}") ;;
    esac
    [[ "${targets[0]}" =~ ^[1-9][0-9]{0,4}$ ]] || exit 2
    prompt_checks=(1); host_kv_leases=(1); src=$root/$run-code
    if [[ ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 ]]; then
      [[ ${SCHEDULER_PREFIX_FACTS_AB:-0} == 0 && ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 0 &&
        ${SCHEDULER_PRIVATE_SLOT_PREFIX_AB:-0} == 0 ]] || exit 2
    elif [[ ${SCHEDULER_PREFIX_FACTS_AB:-0} == 1 || ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 1 ||
          ${SCHEDULER_PRIVATE_SLOT_PREFIX_AB:-0} == 1 ]]; then
      order=(0 1)
      if [[ "$GPU" == 4 ]]; then order=(1 0); fi
      targets+=("${targets[0]}"); prompt_checks+=(1); host_kv_leases+=(1)
      if [[ ${SCHEDULER_PRIVATE_SLOT_PREFIX_AB:-0} == 1 ]]; then
        [[ ${SCHEDULER_PREFIX_FACTS_AB:-0} == 0 && ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 0 ]] || exit 2
        slot_prefix=("${order[@]}")
      elif [[ ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 1 ]]; then
        [[ ${SCHEDULER_PREFIX_FACTS_AB:-0} == 0 ]] || exit 2
        compact_ownership=("${order[@]}")
      else
        prefix_facts=("${order[@]}")
      fi
    fi
    ;;
  reclaim-probe:0|reclaim-probe:4|batched-reclaim:0|batched-reclaim:4)
    n=128; seed=20261204; targets=(1160)
    src=$root/$run-code
    export SCHEDULER_PROFILE_HOST=1
    if [[ "$preset" == batched-reclaim ]]; then export SCHEDULER_BATCH_KV_RECLAIMS=1; fi
    ;;
  stage-bias:0|stage-bias:4|stage-bias-tight:0|stage-bias-tight:4)
    n=256; targets=(3963 3963 3963 3963); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then
      seed=20261206; stages=(off open1 open2 open1-close)
    else
      seed=20261204; stages=(open1-close open2 open1 off)
    fi
    if [[ "$preset" == stage-bias-tight ]]; then
      targets=(3072 3072); stages=("${stages[0]}" "${stages[3]}")
    fi
    ;;
  stage-bias-factorial:0|stage-bias-factorial:4)
    n=256; targets=(3072 3072 3072 3072); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then
      seed=20261206; stages=(off open1 close-only open1-close)
    else
      seed=20261204; stages=(open1-close close-only open1 off)
    fi
    ;;
  solver-comparison:0|solver-comparison:4|solver-shadow:0|solver-shadow:4)
    n=256; targets=(3072 3072 3072); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then
      seed=20261206; solvers=(price greedy dp)
    else
      seed=20261204; solvers=(dp greedy price)
    fi
    if [[ "$preset" == solver-shadow ]]; then
      targets=(3072); solvers=(price); export SCHEDULER_SAME_STATE_PROBE=1
    fi
    ;;
  solver-replay:0|solver-replay:4)
    n=256; targets=(3072); solvers=(price); src=$root/$run-code
    if [[ "$GPU" == 0 ]]; then seed=20261206; else seed=20261204; fi
    export SCHEDULER_SAME_STATE_PROBE=1
    export SCHEDULER_SAME_STATE_REPLAY_ROUNDS=${SCHEDULER_SAME_STATE_REPLAY_ROUNDS:-0 7 16 25}
    ;;
  *) exit 2 ;;
esac
case "${SCHEDULER_PROFILE_CLOSING_COORDINATE:-0}" in
  0) ;;
  1) [[ "$preset" == host-kv-match8 || "$preset" == host-kv-match32 ]] || exit 2 ;;
  *) exit 2 ;;
esac
if [[ -n ${SCHEDULER_CLOSING_PROFILE_SEED:-} ]]; then
  [[ ${SCHEDULER_PROFILE_CLOSING_COORDINATE:-0} == 1 &&
    "$SCHEDULER_CLOSING_PROFILE_SEED" =~ ^[0-9]{1,9}$ ]] || exit 2
  seed=$SCHEDULER_CLOSING_PROFILE_SEED
fi

if [[ ${SCHEDULER_PREFIX_FACTS_AB:-0} == 1 || ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 1 ||
      ${SCHEDULER_PRIVATE_SLOT_PREFIX_AB:-0} == 1 || ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match* && ${SCHEDULER_PROMPT_TRACE:-0} == 0 &&
    ${SCHEDULER_NSYS_WAVES:-0} == 0 && ${SCHEDULER_JOINT_PRELAUNCH_AB:-0} == 0 &&
    ${SCHEDULER_PACKED_PROMPT_AB:-0} == 0 && ${SCHEDULER_FA2_WORKSPACE_AB:-0} == 0 &&
    ${SCHEDULER_PROMPT_QK_AB:-0} == 0 && ${SCHEDULER_ALLOCATOR_TIMEDB_DIAGNOSTIC:-0} == 0 ]] || exit 2
fi
if [[ ${SCHEDULER_COMBINED_BIND_DIAGNOSTIC:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match256 && ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 &&
    ${SCHEDULER_SPLIT_PRIVATE_READ_PREFIX:-0} == 1 && ${SCHEDULER_PROFILE_DECODER_BIND:-0} == 1 &&
    ${SCHEDULER_COMBINED_PROMPT_TRACE:-0} == 0 && ${SCHEDULER_PROFILE_CLOSING_COORDINATE:-0} == 0 ]] || exit 2
fi
if [[ ${SCHEDULER_PRIVATE_SLOT_PREFIX_AB:-0} == 1 || ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 ]]; then
  [[ ${SCHEDULER_COMBINED_BIND_DIAGNOSTIC:-0} == 1 || ( -z ${SCHEDULER_DECODER_CPU_WAVES:-} &&
    ( ${SCHEDULER_PROFILE_DECODER_BIND:-0} == 0 ||
      ( ${SCHEDULER_PROFILE_CLOSING_COORDINATE:-0} == 1 && ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 ) ) ) ]] || exit 2
fi
if [[ ${SCHEDULER_PAID_KEYS_AB:-0} == 1 || ${SCHEDULER_PARTITIONED_PAID_KEYS:-0} == 1 ]]; then
  [[ ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 && ${SCHEDULER_PAID_KEYS_AB:-0} == 1 ]] || exit 2
fi
if [[ -v SCHEDULER_RUNTIME_PREFILL_WIDTH ]]; then
  [[ ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 && ${SCHEDULER_PAID_KEYS_AB:-0} == 0 &&
    ( "$SCHEDULER_RUNTIME_PREFILL_WIDTH" == 32 || "$SCHEDULER_RUNTIME_PREFILL_WIDTH" == 64 ) ]] || exit 2
fi
if [[ ${SCHEDULER_PREFILL_WIDTH_PROBE:-0} == 1 ]]; then
  [[ ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 && ! -v SCHEDULER_RUNTIME_PREFILL_WIDTH &&
    ${SCHEDULER_PAID_KEYS_AB:-0} == 0 ]] || exit 2
fi

if [[ ${SCHEDULER_PROFILE_DECODER_BIND:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match* && ${SCHEDULER_PREFIX_FACTS_AB:-0} == 0 &&
    ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 0 && ${SCHEDULER_PROMPT_TRACE:-0} == 0 &&
    ${SCHEDULER_NSYS_WAVES:-0} == 0 && ${SCHEDULER_JOINT_PRELAUNCH_AB:-0} == 0 &&
    ${SCHEDULER_PACKED_PROMPT_AB:-0} == 0 && ${SCHEDULER_FA2_WORKSPACE_AB:-0} == 0 &&
    ${SCHEDULER_PROMPT_QK_AB:-0} == 0 && ${SCHEDULER_ALLOCATOR_TIMEDB_DIAGNOSTIC:-0} == 0 ]] || exit 2
fi

cd "$src"
export MIXEDQ_ENTRY=tools.mixedq_scheduler32 MIXEDQ_PY="$root/venv/bin/python"
export SGLANG_CHECKOUT="$root/sglang-llada-prefill-kv-1204-v1"
export PATH="$deps/bin:$PATH" PYTHONPATH="$src:$SGLANG_CHECKOUT/python:$deps/lib/python3.12/site-packages"
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ "$preset" == host-kv-match* ]]; then
  case "${SCHEDULER_EXPANDABLE_SEGMENTS:-1}" in
    1) ;;
    0) export PYTORCH_ALLOC_CONF=expandable_segments:False ;;
    *) exit 2 ;;
  esac
fi
if [[ ${SCHEDULER_ALLOCATOR_TIMEDB_DIAGNOSTIC:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match* ]] || exit 2
  export SCHEDULER_PROMPT_TRACE=1 SCHEDULER_PROMPT_ALLOC_STATS=1
fi
if [[ ${SCHEDULER_PROMPT_QK_AB:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match* && "$PYTORCH_ALLOC_CONF" == expandable_segments:True ]] || exit 2
  export SCHEDULER_PROMPT_TRACE=1 SCHEDULER_PROMPT_ALLOC_STATS=1
fi
if [[ ${SCHEDULER_FA2_WORKSPACE_AB:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match* && "$PYTORCH_ALLOC_CONF" == expandable_segments:True ]] || exit 2
fi
if [[ ${SCHEDULER_JOINT_PRELAUNCH_AB:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match* ]] || exit 2
  export SCHEDULER_PROMPT_TRACE=1
fi
if [[ ${SCHEDULER_PACKED_PROMPT_AB:-0} == 1 ]]; then
  [[ "$preset" == host-kv-match* && ${SCHEDULER_JOINT_PRELAUNCH_AB:-0} == 0 ]] || exit 2
  export SCHEDULER_PROMPT_TRACE=1
fi
export CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini
export WORKLOAD_CORPUS="${root%/*}/response-extension-20261201/samples.json"
export SCHEDULER_TPF_ATLAS="$root/scheduler32-inputs-1203/response-llada21.json"
export SCHEDULER_TIMEDB="$root/timedb-per-batch200-llada21-p32-h0-1796307973/stats/timedb.json"
export SCHEDULER_CLOSING_TIMEDB="$root/scheduler32-replay-batched-closing-1204-h0-fit/timedb.json"
export SCHEDULER_HISTORICAL_CLOSING_DIAGNOSTIC=${SCHEDULER_HISTORICAL_CLOSING_DIAGNOSTIC:-0}
case "$SCHEDULER_HISTORICAL_CLOSING_DIAGNOSTIC" in
  0) ;;
  1)
    [[ "$preset" == host-kv-match32 && ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 ]] || exit 2
    export SCHEDULER_CLOSING_TIMEDB="$root/scheduler32-phase-replay-sealed-h0-1204-result/timedb.json"
    ;;
  *) exit 2 ;;
esac
export SCHEDULER_PAIRED_DECODER_MOE_CONFIG="$root/llada-moe-http-h4-1796235548/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H800_PCIe.json"
export SCHEDULER_NATIVE_PRICE_LIB="$src/price_bracket/libmixedq_price.so"
export SCHEDULER_M2T_GAIN_TABLE="$src/gain-table.npz"
export SCHEDULER_NATIVE_NUMERIC_MENU_LIB="$src/packed_head_quote/_mixedq_quote_state.so"
export SCHEDULER_COHORT=extension90 SCHEDULER_SEED="$seed" SCHEDULER_STEADY_WINDOWS=2
export BACKEND_TIMEOUT=420 SCHEDULER_DECODER_MOE_ARM=tuned_decoder_moe SCHEDULER_TRACE_RETENTION=events
export SCHEDULER_PROBE_OTHER_H800=1 SCHEDULER_COMPLETE_FIRST_CYCLE=1 SCHEDULER_FREEZE_STARTUP_GC=1
export SCHEDULER_BATCH_FROZEN_SAMPLING=1 SCHEDULER_USE_COMMITTED_PREFIX=1 SCHEDULER_USE_LOGIT_EXTREMA=1
export SCHEDULER_USE_PREFILL_KV_ONLY=1 SCHEDULER_USE_HOST_EDITS=1 SCHEDULER_USE_READ_OWNERSHIP=1
export SCHEDULER_USE_SETWISE_SLOT_CHECKS=1 SCHEDULER_USE_SHARED_QUOTE_MENU=1 SCHEDULER_USE_PRICE_SOLVER=1
export SCHEDULER_PAIRED_COUNTED_MENU=1 SCHEDULER_NUMERIC_MENU_COLUMNS=1 SCHEDULER_NUMERIC_JOINT_MENU=1
export SCHEDULER_NUMERIC_EOS_MENU=1 SCHEDULER_BATCHED_QUOTE=1 SCHEDULER_BRACKET_PRICE=1
export SCHEDULER_NATIVE_BUDGET_VALIDATOR=1 SCHEDULER_PACKED_PAID_HEAD=1 SCHEDULER_COMPACT_DECODER_AUDIT=1
export SCHEDULER_UNIQUE_PROMPT_OWNERSHIP=1 SCHEDULER_TUNE_PREFILL_MOE=1 SCHEDULER_PROFILE_PREFILL=1
if [[ "$preset" == async-prefill || "$preset" == host-fa2-plan || "$preset" == packed-decoder-readback || "$preset" == host-kv-* ]]; then
  export SCHEDULER_PROFILE_PREFILL=0
fi

(cd "$sealed" && sha256sum --check --quiet "$baseline/code.sha256")
if [[ "$src" != "$sealed" ]]; then
  diff_rc=0
  difference=$(LC_ALL=C diff -qr --exclude=__pycache__ "$sealed" "$src") || diff_rc=$?
  expected=()
  changed=(bdlm_serving/runtime/mixedq_request_srt.py tools/mixedq_h800_screen.sh tools/mixedq_scheduler32.py)
  if [[ "$preset" == async-prefill || "$preset" == host-kv-* ]]; then
    changed=(bdlm_serving/runtime/mixedq_request_srt.py tools/mixedq_scheduler32.py)
    if [[ "$preset" == host-kv-match* && ${SCHEDULER_PROMPT_TRACE:-0} == 1 ]]; then
      changed=(bdlm_serving/runtime/mixedq_request_srt.py bdlm_serving/runtime/mixedq_timing.py
               tools/mixedq_scheduler32.py)
    fi
    if [[ "$preset" == host-kv-match* && ${SCHEDULER_NSYS_WAVES:-0} != 0 ]]; then
      changed=(bdlm_serving/runtime/mixedq_request_srt.py bdlm_serving/runtime/mixedq_timing.py
               tools/mixedq_h800_screen.sh tools/mixedq_scheduler32.py)
    fi
  fi
  if [[ "$preset" == stage-bias* || "$preset" == solver-* ]]; then
    changed=(bdlm_serving/runtime/mixedq_native_planner.py "${changed[@]}")
  fi
  if [[ "$preset" == solver-* || "$preset" == stage-bias-factorial ]]; then
    changed=(bdlm_serving/runtime/mixedq_budget_solver.py "${changed[@]}")
  fi
  if [[ "$preset" == stage-bias-factorial || "$preset" == solver-replay ]]; then
    changed+=(tools/mixedq_scheduler_report.py)
  fi
  for relative in "${changed[@]}"; do
    if [[ "$preset" == reclaim-probe && "$relative" == tools/* ]]; then continue; fi
    expected+=("Files $sealed/$relative and $src/$relative differ")
  done
  if [[ "$preset" == host-kv-* ]]; then
    expected=("Only in $src/bdlm_serving/runtime: mixedq_host_kv.py" "${expected[@]}")
    if [[ ${SCHEDULER_PROFILE_CLOSING_COORDINATE:-0} == 1 ]]; then
      for module in mixedq_budget_solver mixedq_native_planner; do
        expected+=("Files $sealed/bdlm_serving/runtime/$module.py and $src/bdlm_serving/runtime/$module.py differ")
      done
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_PREFILL_WIDTH_PROBE:-0} == 1 ]]; then
      expected+=("Files $sealed/tools/mixedq_llada_timedb_replay.py and $src/tools/mixedq_llada_timedb_replay.py differ")
    fi
    if [[ ${SCHEDULER_PAID_KEYS_AB:-0} == 1 || ${SCHEDULER_SET_ACTIVE_VISIBILITY_AB:-0} == 1 ]]; then
      expected+=("Files $sealed/bdlm_serving/runtime/mixedq_llada_v1.py and $src/bdlm_serving/runtime/mixedq_llada_v1.py differ")
    fi
    if [[ ${SCHEDULER_PROFILE_DECODER_BIND:-0} == 1 || ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 1 ||
          ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 ]]; then
      for module in mixedq_backends mixedq_srt mixedq_timing; do
        expected+=("Files $sealed/bdlm_serving/runtime/$module.py and $src/bdlm_serving/runtime/$module.py differ")
      done
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_PREFIX_FACTS_AB:-0} == 1 ]]; then
      for module in mixedq_plan mixedq_private_layout; do
        expected+=("Files $sealed/bdlm_serving/runtime/$module.py and $src/bdlm_serving/runtime/$module.py differ")
      done
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_PRIVATE_SLOT_PREFIX_AB:-0} == 1 ]]; then
      expected+=("Files $sealed/bdlm_serving/runtime/mixedq_private_layout.py and $src/bdlm_serving/runtime/mixedq_private_layout.py differ")
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_COMPACT_OWNERSHIP_AB:-0} == 1 || ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 ]]; then
      for module in mixedq_plan mixedq_private_layout; do
        expected+=("Files $sealed/bdlm_serving/runtime/$module.py and $src/bdlm_serving/runtime/$module.py differ")
      done
      for module in mixedq_compact_ownership mixedq_ownership_kernel; do
        expected+=("Only in $src/bdlm_serving/runtime: $module.py")
      done
      if [[ ${SCHEDULER_DEVICE_PREFIX_AB:-0} == 1 ]]; then
        expected+=("Only in $src/bdlm_serving/runtime: mixedq_device_prefix.py")
      fi
      if [[ ${SCHEDULER_NATIVE_PAID_SPAN_AB:-0} == 1 ]]; then
        expected+=("Files $sealed/bdlm_serving/runtime/mixedq_native_planner.py and $src/bdlm_serving/runtime/mixedq_native_planner.py differ")
      fi
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_JOINT_PRELAUNCH_AB:-0} == 1 ]]; then
      for relative in bdlm_serving/runtime/mixedq_backends.py bdlm_serving/runtime/mixedq_srt.py; do
        expected+=("Files $sealed/$relative and $src/$relative differ")
      done
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_PACKED_PROMPT_AB:-0} == 1 ]]; then
      expected+=("Files $sealed/bdlm_serving/runtime/mixedq_backends.py and $src/bdlm_serving/runtime/mixedq_backends.py differ"
                 "Files $sealed/bdlm_serving/runtime/mixedq_srt.py and $src/bdlm_serving/runtime/mixedq_srt.py differ")
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_FA2_WORKSPACE_AB:-0} == 1 ]]; then
      expected+=("Files $sealed/bdlm_serving/runtime/mixedq_backends.py and $src/bdlm_serving/runtime/mixedq_backends.py differ")
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
    if [[ ${SCHEDULER_PROMPT_QK_AB:-0} == 1 ]]; then
      expected=("${expected[0]}" "Only in $src/bdlm_serving/runtime: mixedq_prompt_scratch.py" "${expected[@]:1}")
      difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
      mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
    fi
  fi
  if [[ "$preset" == stage-bias* || "$preset" == solver-* ]]; then
    expected+=("Only in $src/bdlm_serving/runtime: mixedq_stage_bias.py"
               "Only in $src/tools: mixedq_llada_cap_recheck.sh")
  fi
  if [[ "$preset" == solver-replay ]]; then
    expected+=("Only in $src/tools: mixedq_budget_replay.py")
  fi
  if [[ "$preset" == host-fa2-plan || "$preset" == packed-decoder-readback ]]; then
    changed=(bdlm_serving/runtime/mixedq_backends.py bdlm_serving/runtime/mixedq_request_srt.py
             bdlm_serving/runtime/mixedq_srt.py tools/mixedq_scheduler32.py)
  fi
  if [[ "$preset" == packed-decoder-readback ]]; then
    changed=(bdlm_serving/runtime/mixedq_backends.py bdlm_serving/runtime/mixedq_llada_v1.py
             bdlm_serving/runtime/mixedq_request_srt.py bdlm_serving/runtime/mixedq_srt.py tools/mixedq_scheduler32.py)
  fi
  if [[ "$preset" == stage-bias* || "$preset" == solver-* ]]; then
    difference=$(printf '%s\n' "$difference" | LC_ALL=C sort)
    mapfile -t expected < <(printf '%s\n' "${expected[@]}" | LC_ALL=C sort)
  fi
  [[ "$diff_rc" == 1 && "$difference" == "$(printf '%s\n' "${expected[@]}")" ]]
fi
if [[ -n ${SCHEDULER_DECODER_CPU_WAVES:-} ]] &&
   ! grep -Fq 'SCHEDULER_DECODER_CPU_WAVES' tools/mixedq_scheduler32.py; then
  printf '%s\n' 'The selected snapshot does not support decoder call-stack profiling.' >&2
  exit 2
fi
"$MIXEDQ_PY" -B -m "$MIXEDQ_ENTRY" --help >/dev/null
"$MIXEDQ_PY" -B - "$baseline/n256/1-tuned_decoder_moe/environment.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

env = json.loads(Path(sys.argv[1]).read_text())
for key, field in [
    ("WORKLOAD_CORPUS", "corpus_sha256"), ("SCHEDULER_TPF_ATLAS", "atlas_export_sha256"),
    ("SCHEDULER_TIMEDB", "timedb_sha256"), ("SCHEDULER_CLOSING_TIMEDB", "closing_timedb_sha256"),
    ("SCHEDULER_PAIRED_DECODER_MOE_CONFIG", "decoder_moe_table_sha256"),
]:
    expected = env[field]
    if key == "SCHEDULER_CLOSING_TIMEDB" and os.environ["SCHEDULER_HISTORICAL_CLOSING_DIAGNOSTIC"] == "1":
        expected = "0334256215f6e0ef75b45e4c8ee5ad45c48eba1a35d0141b4278788a3d5aa3c3"
    if hashlib.sha256(Path(os.environ[key]).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"unexpected {key} fingerprint")
if str(torch.__version__) != env["torch"]:
    raise SystemExit("unexpected torch version")
PY
printf 'GPU=%s n=%s FIFO seed=%s, row targets: %s (host profiling: %s)\n' \
  "$GPU" "$n" "$seed" "${targets[*]}" "$SCHEDULER_PROFILE_HOST"
if [[ "$SCHEDULER_HISTORICAL_CLOSING_DIAGNOSTIC" == 1 ]]; then printf 'Historical n32 closing table; diagnostic only\n'; fi
if [[ "${#stages[@]}" -gt 0 ]]; then printf 'Stage order: %s\n' "${stages[*]}"; fi
if [[ "${#solvers[@]}" -gt 0 ]]; then printf 'Solver order: %s\n' "${solvers[*]}"; fi
if [[ "${#prompt_checks[@]}" -gt 0 ]]; then printf 'Deferred prompt check order: %s\n' "${prompt_checks[*]}"; fi
if [[ "${#host_fa2_metadata[@]}" -gt 0 ]]; then printf 'Host FA2 plan metadata order: %s\n' "${host_fa2_metadata[*]}"; fi
if [[ "${#packed_decoder_readback[@]}" -gt 0 ]]; then printf 'Packed decoder readback order: %s\n' "${packed_decoder_readback[*]}"; fi
if [[ "${#prefix_facts[@]}" -gt 0 ]]; then printf 'Private prefix facts order: %s\n' "${prefix_facts[*]}"; fi
if [[ "${#compact_ownership[@]}" -gt 0 ]]; then printf 'Compact ownership order: %s\n' "${compact_ownership[*]}"; fi
if [[ "${#slot_prefix[@]}" -gt 0 ]]; then printf 'Slot prefix order: %s\n' "${slot_prefix[*]}"; fi
[[ "$mode" == run ]] || exit 0
lane=$root/$run-h$GPU
mkdir "$lane"
trap 'rc=$?; printf "%s\n" "$rc" > "$lane/exit"' EXIT
for i in "${!targets[@]}"; do
  export SCHEDULER_PRICE_ROW_TARGET=${targets[i]}
  export SCHEDULER_STAGE_BIAS=${stages[i]:-}
  export SCHEDULER_NUMERIC_SOLVER=${solvers[i]:-}
  export SCHEDULER_DEFER_LAST_PROMPT_CHECK=${prompt_checks[i]:-0}
  export SCHEDULER_HOST_FA2_METADATA=${host_fa2_metadata[i]:-${SCHEDULER_JOINT_PRELAUNCH_AB:-0}}
  export SCHEDULER_PACKED_DECODER_READBACK=${packed_decoder_readback[i]:-0}
  export SCHEDULER_HOST_KV_LEASES=${host_kv_leases[i]:-0}
  export SCHEDULER_REUSE_PRIVATE_PREFIX_FACTS=${prefix_facts[i]:-0}
  export SCHEDULER_COMPACT_PRIVATE_OWNERSHIP=${compact_ownership[i]:-0}
  export SCHEDULER_PRIVATE_SLOT_PREFIX=${slot_prefix[i]:-0}
  export RESULT_DIR=$lane/$((i+1))-q$SCHEDULER_PRICE_ROW_TARGET${SCHEDULER_STAGE_BIAS:+-$SCHEDULER_STAGE_BIAS}${SCHEDULER_NUMERIC_SOLVER:+-$SCHEDULER_NUMERIC_SOLVER}
  if [[ "${#prefix_facts[@]}" -gt 0 ]]; then
    RESULT_DIR+=-prefix$SCHEDULER_REUSE_PRIVATE_PREFIX_FACTS
  fi
  if [[ "${#compact_ownership[@]}" -gt 0 ]]; then
    RESULT_DIR+=-ownership$SCHEDULER_COMPACT_PRIVATE_OWNERSHIP
  fi
  if [[ "${#slot_prefix[@]}" -gt 0 ]]; then
    RESULT_DIR+=-slotprefix$SCHEDULER_PRIVATE_SLOT_PREFIX
  fi
  if [[ ${SCHEDULER_COMBINED_HOST_KV:-0} == 1 && ${SCHEDULER_PREFILL_WIDTH_PROBE:-0} == 0 ]]; then
    SCHEDULER_COMPACT_PRIVATE_OWNERSHIP=1 SCHEDULER_COMPACT_OWNERSHIP_AB=1 \
      SCHEDULER_PRIVATE_SLOT_PREFIX=1 SCHEDULER_PRIVATE_SLOT_PREFIX_AB=1 bash tools/mixedq_h800_screen.sh "$n"
  else
    bash tools/mixedq_h800_screen.sh "$n"
  fi
done
