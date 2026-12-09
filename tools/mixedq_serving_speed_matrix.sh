#!/usr/bin/env bash
# Run from a sealed Mixed-Q snapshot containing the fixed FIFO measurement.
set -euo pipefail
umask 077
[[ $# -ge 3 && $1 =~ ^[A-Za-z0-9_-]+$ && ( $2 == 0 || $2 == 4 ) ]] || exit 2
run=$1
export GPU=$2
shift 2
for n in "$@"; do
  case "$n" in 1|2|4|8|16|32|64|128|256) ;; *) exit 2 ;; esac
done
root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
deps=/data1/project_data/gx-loopep-20261119/fastenv
cd "$(dirname "$0")/.."
export MIXEDQ_ENTRY=tools.mixedq_scheduler32 MIXEDQ_PY="$root/venv/bin/python"
export SGLANG_CHECKOUT="$root/sglang-llada-prefill-kv-1204-v1"
export PATH="$deps/bin:$PATH" PYTHONPATH="$PWD:$SGLANG_CHECKOUT/python:$deps/lib/python3.12/site-packages"
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini
export WORKLOAD_CORPUS="${root%/*}/response-extension-20261201/samples.json"
export SCHEDULER_TPF_ATLAS="$root/scheduler32-inputs-1203/response-llada21.json"
export SCHEDULER_TIMEDB="$root/timedb-per-batch200-llada21-p32-h0-1796307973/stats/timedb.json"
export SCHEDULER_CLOSING_TIMEDB="$root/scheduler32-replay-batched-closing-1204-h0-fit/timedb.json"
export SCHEDULER_PAIRED_DECODER_MOE_CONFIG="$root/llada-moe-http-h4-1796235548/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H800_PCIe.json"
export SCHEDULER_NATIVE_PRICE_LIB="$PWD/price_bracket/libmixedq_price.so"
export SCHEDULER_M2T_GAIN_TABLE="$PWD/gain-table.npz"
export SCHEDULER_NATIVE_NUMERIC_MENU_LIB="$PWD/packed_head_quote/_mixedq_quote_state.so"
export SCHEDULER_COHORT=extension90 SCHEDULER_SEED=20261206 SCHEDULER_STEADY_WINDOWS=2
export BACKEND_TIMEOUT=2700 SCHEDULER_DECODER_MOE_ARM=tuned_decoder_moe SCHEDULER_TRACE_RETENTION=events
export SCHEDULER_PROBE_OTHER_H800=1 SCHEDULER_FREEZE_STARTUP_GC=1 SCHEDULER_COMPLETE_FIRST_CYCLE=0
export SCHEDULER_BATCH_FROZEN_SAMPLING=1 SCHEDULER_USE_COMMITTED_PREFIX=1 SCHEDULER_USE_LOGIT_EXTREMA=1
export SCHEDULER_USE_PREFILL_KV_ONLY=1 SCHEDULER_USE_HOST_EDITS=1 SCHEDULER_USE_READ_OWNERSHIP=1
export SCHEDULER_USE_SETWISE_SLOT_CHECKS=1 SCHEDULER_USE_SHARED_QUOTE_MENU=1 SCHEDULER_USE_PRICE_SOLVER=1
export SCHEDULER_PAIRED_COUNTED_MENU=1 SCHEDULER_NUMERIC_MENU_COLUMNS=1 SCHEDULER_NUMERIC_JOINT_MENU=1
export SCHEDULER_NUMERIC_EOS_MENU=1 SCHEDULER_BATCHED_QUOTE=1 SCHEDULER_BRACKET_PRICE=1
export SCHEDULER_NATIVE_BUDGET_VALIDATOR=1 SCHEDULER_PACKED_PAID_HEAD=1 SCHEDULER_COMPACT_DECODER_AUDIT=1
export SCHEDULER_UNIQUE_PROMPT_OWNERSHIP=1 SCHEDULER_TUNE_PREFILL_MOE=1 SCHEDULER_PROFILE_PREFILL=0
export SCHEDULER_DEFER_LAST_PROMPT_CHECK=1 SCHEDULER_HOST_KV_LEASES=1
export SCHEDULER_COMPACT_PRIVATE_OWNERSHIP=1 SCHEDULER_COMPACT_OWNERSHIP_AB=1
export SCHEDULER_PRIVATE_SLOT_PREFIX=1 SCHEDULER_PRIVATE_SLOT_PREFIX_AB=1
export SCHEDULER_FIXED_REQUEST_COUNT="${MIXEDQ_SPEED_REQUEST_COUNT:-2048}"
if [[ "$SCHEDULER_FIXED_REQUEST_COUNT" != 2048 && "$run" != *smoke* ]]; then
  printf 'Nonstandard request count requires a smoke run name\n' >&2
  exit 2
fi
lane="$root/$run-h$GPU"
mkdir "$lane"
trap 'rc=$?; printf "%s\n" "$rc" > "$lane/exit"' EXIT
failed=0
for n in "$@"; do
  # Keep the 256-request control target and scale it linearly across the sweep.
  export SCHEDULER_PRICE_ROW_TARGET=$((n * 2320 / 256)) RESULT_DIR="$lane/b$n"
  rc=0
  bash tools/mixedq_h800_screen.sh "$n" || rc=$?
  printf '%s\n' "$rc" > "$lane/b$n.exit"
  if [[ $rc == 92 ]]; then exit 92; fi
  if [[ $rc != 0 ]]; then failed=1; fi
done
exit "$failed"
