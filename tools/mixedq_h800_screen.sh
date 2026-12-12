#!/usr/bin/env bash
# Run on n164 in a foreground shell. Only an explicitly authorized holder may be handed off.
set -euo pipefail
: "${MIXEDQ_PY:?path to dedicated Python}" "${RESULT_DIR:?fresh run directory}" "${GPU:?physical GPU index}"
[[ "$GPU" == 0 || "$GPU" == 4 ]]
mkdir "$RESULT_DIR"
RESULT_DIR=$(cd "$RESULT_DIR" && pwd)
cd "$(dirname "$0")/.."
entry=${MIXEDQ_ENTRY:-tools.mixedq_attention_smoke}
if [[ $entry == experiments.sdar-serving.mixedq_model_smoke ||
      ( $entry == tools.mixedq_timedb_profile && ${1:-} == sdar ) ]]; then
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    "$MIXEDQ_PY" -B -m experiments.sdar-serving.profile_preflight \
    --checkpoint "${CHECKPOINT:?}" --checkout "${SGLANG_CHECKOUT:?}" --inputs "${TIMEDB_INPUT_MANIFEST:?}" \
    --plugin-root "${SDAR_PLUGIN_ROOT:?}" --upstream "${SDAR_UPSTREAM_MODEL:?}" > "$RESULT_DIR/preflight.json"
fi
if [[ $entry == tools.mixedq_llada_sampler_probe ]]; then
  : "${CHECKPOINT:?model checkpoint}"
  [[ -r "$CHECKPOINT/config.json" && $# == 1 && $1 == sample ]]
  "$MIXEDQ_PY" -c 'import torch'
fi
if [[ $entry == tools.mixedq_flowblock_speed ]]; then
  : "${FLOWBLOCK_SOURCE:?clean upstream checkout}" "${CHECKPOINT:?model checkpoint}" \
    "${WORKLOAD_CORPUS:?serving workload corpus}"
  [[ $# == 1 && $1 =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
  [[ -r "$CHECKPOINT/config.json" && -r "$WORKLOAD_CORPUS" ]]
  CUDA_VISIBLE_DEVICES="" "$MIXEDQ_PY" -m "$entry" --source "$FLOWBLOCK_SOURCE" --check \
    >"$RESULT_DIR/preflight.log" 2>&1
fi
if [[ $entry == tools.mixedq_flowblock_sdar_reference ]]; then
  : "${CHECKPOINT:?model checkpoint}" "${WORKLOAD_CORPUS:?serving workload corpus}"
  [[ $# == 1 && $1 =~ ^[1-9][0-9]*$ ]]
  [[ -r "$CHECKPOINT/config.json" && -r "$WORKLOAD_CORPUS" ]]
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    "$MIXEDQ_PY" -m "$entry" --check >"$RESULT_DIR/preflight.log" 2>&1
fi
if [[ $entry == tools.mixedq_flowblock_srt ]]; then
  : "${CHECKPOINT:?model checkpoint}" "${WORKLOAD_CORPUS:?serving workload corpus}" "${SGLANG_CHECKOUT:?patched checkout}"
  [[ $# == 2 && $1 =~ ^(llada|sdar)$ && $2 =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
  [[ -r "$CHECKPOINT/config.json" && -r "$WORKLOAD_CORPUS" ]]
  if [[ "$1" == sdar && "$2" == 256 ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    printf 'PYTORCH_CUDA_ALLOC_CONF=%s\n' "$PYTORCH_CUDA_ALLOC_CONF" >"$RESULT_DIR/pytorch-allocator.txt"
  fi
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    "$MIXEDQ_PY" -m "$entry" --model "$1" --checkout "$SGLANG_CHECKOUT" \
    --checkpoint "$CHECKPOINT" --check >"$RESULT_DIR/preflight.log" 2>&1
fi
if [[ $entry == release.quality_recovery_20261211.llada ]]; then
  : "${CHECKPOINT:?model checkpoint}" "${WORKLOAD_CORPUS:?serving workload corpus}" "${SGLANG_CHECKOUT:?patched checkout}"
  : "${SCHEDULER_NATIVE_PRICE_LIB:?compiled price library}" "${SCHEDULER_QUOTE_EXTENSION:?compiled quote extension}"
  [[ $# == 1 && $1 =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
  [[ -r "$CHECKPOINT/config.json" && -r "$WORKLOAD_CORPUS" ]]
  sha256sum "$SCHEDULER_NATIVE_PRICE_LIB" "$SCHEDULER_QUOTE_EXTENSION" >"$RESULT_DIR/libraries.sha256"
fi
if [[ $entry == tools.mixedq_ar_speed ]]; then
  : "${CHECKPOINT:?model checkpoint}" "${WORKLOAD_CORPUS:?serving workload corpus}"
  [[ $# == 1 && $1 =~ ^(16|32|64|128|256)$ ]]
  [[ -r "$CHECKPOINT/config.json" && -r "$WORKLOAD_CORPUS" ]]
  "$MIXEDQ_PY" -m "$entry" --help >"$RESULT_DIR/preflight.log" 2>&1
fi
if [[ $entry == tests.test_mixedq_device_prefix ]]; then
  [[ $# == 0 ]]
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$MIXEDQ_PY" -c \
    'import torch, triton; from bdlm_serving.runtime.mixedq_device_prefix import DevicePrefixCache'
fi
if [[ $entry == tools.mixedq_decoder_grid ]]; then
  : "${CHECKPOINT:?model checkpoint}" "${SGLANG_CHECKOUT:?pinned SGLang checkout}"
  if [[ " $* " == *" gemma "* && ${SGLANG_EXTERNAL_MODEL_PACKAGE:-} != integrations.sglang ]]; then
    echo "Gemma decoder grid requires SGLANG_EXTERNAL_MODEL_PACKAGE=integrations.sglang" >&2
    exit 2
  fi
fi
if [[ $entry == tools.mixedq_decoder_grid ]] &&
   [[ ${DECODER_COMPARE_LLADA_OPTIMUS:-} == 1 || ( -n ${DECODER_MATCH_AT:-} && " $* " == *" gemma "* &&
     ${DECODER_GEMMA_FULL_BUCKETS:-} != 1 ) ]]; then
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$MIXEDQ_PY" -c '
from bdlm_serving.runtime.mixedq_optimus import audit_optimus_source

audit = audit_optimus_source()
if not audit.native_ready:
    raise SystemExit("Optimus preflight failed: " + "; ".join(audit.blockers))
print(audit.commit)
' > "$RESULT_DIR/optimus.commit"
fi
if [[ $entry == tools.mixedq_scheduler_smoke && ${WORKLOAD_FIXED90:-} == 1 ]]; then
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$MIXEDQ_PY" -c '
import sys
from pathlib import Path
from bdlm_serving.evaluation.frozen90 import load_tasks

load_tasks(Path(sys.argv[1]))
' "${WORKLOAD_CORPUS:?}"
fi
if [[ $entry == tools.mixedq_moe_width && " $* " == *" --flashinfer-cutedsl "* ]]; then
  : "${MOE_WIDTH_CUTEDSL_SITE:?isolated CuTe DSL site-packages}"
  [[ -z ${MOE_WIDTH_FLASHINFER_AOT:-} ]]
  [[ -d "$MOE_WIDTH_CUTEDSL_SITE/nvidia_cutlass_dsl/dsl_packages/cutlass" ]]
  export PATH="/data1/project_data/gx-loopep-20261119/fastenv/bin:$PATH"
  command -v ninja
  moe_cuda_home=${MOE_WIDTH_CUTEDSL_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}
  [[ -x "$moe_cuda_home/bin/nvcc" && -r "$moe_cuda_home/include/cuda_fp4.h" ]] ||
    { echo "CuTe DSL MoE needs nvcc and CUDA FP4 headers (CUDA 12.8 or later)" >&2; exit 2; }
fi
holder=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU")
pids() { nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits; }
holder_ctl() { env -u PYTHONPATH -u PYTHONHOME "$holder" "$@"; }
holder_sample() {
  holder_ctl status "$GPU" | "$MIXEDQ_PY" -c '
import json,sys,time
x=json.load(sys.stdin)
if isinstance(x,list): x,=x
if not x["running"] or x["phase"] != "running":
    sys.exit(1)
h=x["heartbeat"]
if (h["pid"] != x["pid"] or h["gpu_uuid"] != sys.argv[1]
        or x["instance"]["gpu_uuid"] != sys.argv[1] or h["phase"] != "running"
        or not 0 <= time.time()-h["updated_at"] <= 15):
    sys.exit(1)
print(x["pid"], h["iterations"])' "$uuid"
}
sample=$(holder_sample)
read -r owner _ <<< "$sample"
[[ "$(pids)" == "$owner" ]] || { echo "device has other processes"; exit 1; }
restore() {
  local remaining sample pid first second attempt pass rc remaining_pid
  local log="$RESULT_DIR/holder-restore.log"
  for pass in 1 2; do
    for ((attempt=0; attempt<60; attempt++)); do
      if remaining=$(pids 2>>"$log"); then
        [[ -z "$remaining" ]] && break
        if sample=$(holder_sample 2>>"$log") && [[ "${sample%% *}" == "$remaining" ]]; then
          break
        fi
      else
        remaining=unknown
      fi
      sleep 0.5
    done
    if [[ -z "$remaining" ]]; then
      rc=0
      holder_ctl start "$GPU" --timeout 90 >>"$log" 2>&1 || rc=$?
      printf 'holder start attempt %s returned %s\n' "$pass" "$rc" >>"$log"
      if ((rc != 0 && pass == 1)) && remaining=$(pids 2>>"$log") && [[ -z "$remaining" ]]; then
        continue
      fi
    else
      printf 'holder recovery attempt %s saw GPU PIDs: %s\n' "$pass" "$remaining" >>"$log"
    fi
    pid=
    for ((attempt=0; attempt<40; attempt++)); do
      if sample=$(holder_sample 2>>"$log") && remaining=$(pids 2>>"$log"); then
        read -r remaining_pid second <<< "$sample"
        if [[ "$remaining" == "$remaining_pid" ]]; then
          if [[ "$remaining_pid" == "$pid" && "$second" -gt "$first" ]]; then
            echo "restored holder $pid $uuid (iterations $first -> $second)"
            return 0
          fi
          pid=$remaining_pid
          first=$second
        fi
      fi
      sleep 0.5
    done
  done
  echo "GPU holder could not be verified after restore: $uuid (see $log)"
  return 1
}
trap 'rc=$?; trap - EXIT; restore || exit 92; exit "$rc"' EXIT
trap 'exit 130' HUP INT TERM
holder_ctl stop "$GPU" >"$RESULT_DIR/holder-release.log" 2>&1
for ((attempt=0; attempt<24; attempt++)); do
  remaining=$(pids)
  [[ -z "$remaining" ]] && break
  [[ "$remaining" == "$owner" ]] || { echo "unexpected PID after release: $remaining"; exit 1; }
  sleep 0.25
done
[[ -z "$remaining" ]] || { echo "known holder PID still visible"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" MAX_JOBS=3
export PATH="$(dirname "$MIXEDQ_PY"):$CUDA_HOME/bin:$PATH"
printf '%s\n' "$uuid" > "$RESULT_DIR/gpu.uuid"
if [[ $entry == tools.mixedq_flowblock_speed ]]; then
  sha256sum tools/mixedq_flowblock_speed.py tools/mixedq_scheduler32.py \
    bdlm_serving/methods/flowblock/profiles.py >"$RESULT_DIR/code.sha256"
  # vLLM's NVML index translation requires a numeric CUDA device selector.
  export CUDA_VISIBLE_DEVICES="$GPU" FLOWBLOCK_GPU_UUID="$uuid"
  flowblock_probe_flags=()
  [[ ${FLOWBLOCK_M2T_PROBE:-0} == 0 ]] || flowblock_probe_flags+=(--m2t-probe)
  [[ ${FLOWBLOCK_DELIVERY_PROBE:-0} == 0 ]] || flowblock_probe_flags+=(--delivery-probe)
  [[ ${FLOWBLOCK_QUALITY_OUTPUT:-0} == 0 ]] || flowblock_probe_flags+=(--quality-output)
  if [[ -n ${FLOWBLOCK_WARMUP_COUNT:-} ]]; then
    flowblock_probe_flags+=(--warmup-count "$FLOWBLOCK_WARMUP_COUNT")
  fi
  timeout --kill-after=10s "${BACKEND_TIMEOUT:-2700}s" "$MIXEDQ_PY" -u -m "$entry" \
    --source "$FLOWBLOCK_SOURCE" --checkpoint "$CHECKPOINT" --corpus "$WORKLOAD_CORPUS" \
    --batch-size "$1" --request-count "${FLOWBLOCK_REQUEST_COUNT:-2048}" \
    --out "$RESULT_DIR/static" "${flowblock_probe_flags[@]}" >"$RESULT_DIR/flowblock.log" 2>&1
  exit 0
fi
if [[ $entry == tools.mixedq_flowblock_sdar_reference ]]; then
  sha256sum tools/mixedq_flowblock_sdar_reference.py bdlm_serving/methods/flowblock/{control,profiles}.py \
    >"$RESULT_DIR/code.sha256"
  flow_sdar_flags=()
  [[ ${FLOWBLOCK_QUALITY_OUTPUT:-0} == 0 ]] || flow_sdar_flags+=(--quality-output)
  timeout --kill-after=10s "${BACKEND_TIMEOUT:-2700}s" "$MIXEDQ_PY" -u -m "$entry" \
    --checkpoint "$CHECKPOINT" --corpus "$WORKLOAD_CORPUS" --batch-size "$1" \
    --request-count "${FLOWBLOCK_REQUEST_COUNT:-32}" --out "$RESULT_DIR/static" "${flow_sdar_flags[@]}" \
    >"$RESULT_DIR/flowblock.log" 2>&1
  exit 0
fi
if [[ $entry == tools.mixedq_flowblock_srt ]]; then
  sha256sum tools/mixedq_flowblock_srt.py bdlm_serving/methods/flowblock/{w2,profiles}.py \
    >"$RESULT_DIR/code.sha256"
  flow_args=()
  if [[ -n ${FLOWBLOCK_REQUEST_COUNT:-} ]]; then
    flow_args+=(--request-count "$FLOWBLOCK_REQUEST_COUNT")
  fi
  if [[ -n ${FLOWBLOCK_MAX_TOTAL_TOKENS:-} ]]; then
    flow_args+=(--max-total-tokens "$FLOWBLOCK_MAX_TOTAL_TOKENS")
  fi
  if [[ -n ${FLOWBLOCK_WARMUP_COUNT:-} ]]; then
    flow_args+=(--warmup-count "$FLOWBLOCK_WARMUP_COUNT")
  fi
  timeout --kill-after=10s "${BACKEND_TIMEOUT:-2700}s" "$MIXEDQ_PY" -u -m "$entry" \
    --model "$1" --checkpoint "$CHECKPOINT" --checkout "$SGLANG_CHECKOUT" \
    --corpus "$WORKLOAD_CORPUS" --batch-size "$2" --out "$RESULT_DIR/fifo" \
    --mem-fraction-static "${FLOWBLOCK_MEMORY_FRACTION:-.80}" "${flow_args[@]}" \
    >"$RESULT_DIR/flowblock.log" 2>&1
  exit 0
fi
if [[ $entry == release.quality_recovery_20261211.llada ]]; then
  sha256sum release/quality_recovery_20261211/llada.py release/benchmark_queue.py \
    >"$RESULT_DIR/code.sha256"
  timeout --kill-after=10s "${BACKEND_TIMEOUT:-7200}s" "$MIXEDQ_PY" -u -m "$entry" \
    --manifest "$WORKLOAD_CORPUS" --checkpoint "$CHECKPOINT" --sglang-checkout "$SGLANG_CHECKOUT" \
    --gpu "$uuid" --batch "$1" --output "$RESULT_DIR/fifo" \
    --price-library "$SCHEDULER_NATIVE_PRICE_LIB" --quote-extension "$SCHEDULER_QUOTE_EXTENSION" \
    >"$RESULT_DIR/mixedq.log" 2>&1
  exit 0
fi
if [[ $entry == tools.mixedq_ar_speed ]]; then
  sha256sum tools/mixedq_ar_speed.py >"$RESULT_DIR/code.sha256"
  timeout --kill-after=10s "${BACKEND_TIMEOUT:-2700}s" "$MIXEDQ_PY" -u -m "$entry" \
    --checkpoint "$CHECKPOINT" --corpus "$WORKLOAD_CORPUS" --batch-size "$1" \
    --request-count "${AR_REQUEST_COUNT:-2048}" --out "$RESULT_DIR/ar" >"$RESULT_DIR/ar.log" 2>&1
  exit 0
fi
if [[ $entry == tests.test_mixedq_device_prefix ]]; then
  sha256sum tests/test_mixedq_device_prefix.py \
    bdlm_serving/runtime/mixedq_{device_prefix,compact_ownership,host_kv,ownership_kernel,private_layout}.py \
    > "$RESULT_DIR/code.sha256"
  timeout --kill-after=10s 180s "$MIXEDQ_PY" tests/test_mixedq_device_prefix.py \
    > "$RESULT_DIR/device-prefix.log" 2>&1
  exit 0
fi
if [[ $entry == tools.mixedq_moe_width ]]; then
  : "${MOE_WIDTH_ROOT:?pinned runtime root}" "${CHECKPOINT:?model checkpoint}"
  [[ $# -gt 0 ]]
  sglang="$MOE_WIDTH_ROOT/sglang-llada-prefill-kv-1204-v1"
  optimus="$MOE_WIDTH_ROOT/optimus-t2t-ibs-7343a37-calibration-1204-v3"
  table="$MOE_WIDTH_ROOT/llada-moe-http-h4-1796235548/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H800_PCIe.json"
  deps=/data1/project_data/gx-loopep-20261119/fastenv
  mkdir "$RESULT_DIR/exchange"
  sha256sum tools/mixedq_moe_width.py "$table" "$optimus/upstream.commit" \
    "$optimus/engine/lmdeploy/pytorch/kernels/cuda/fused_moe.py" \
    > "$RESULT_DIR/code.sha256"
  if [[ -n ${MOE_WIDTH_FLASHINFER_AOT:-} ]]; then
    sha256sum "$MOE_WIDTH_FLASHINFER_AOT/flashinfer_jit_cache/jit_cache/fused_moe_90/fused_moe_90.so" \
      >> "$RESULT_DIR/code.sha256"
  fi
  moe_extra_path=${MOE_WIDTH_FLASHINFER_AOT:-}
  if [[ -n ${MOE_WIDTH_CUTEDSL_SITE:-} ]]; then
    [[ -z $moe_extra_path ]]
    dsl="$MOE_WIDTH_CUTEDSL_SITE/nvidia_cutlass_dsl/dsl_packages"
    [[ -d "$dsl/cutlass" ]]
    sha256sum "$MOE_WIDTH_CUTEDSL_SITE/flashinfer/fused_moe/cute_dsl/sm90_fused_moe.py" \
      "$MOE_WIDTH_CUTEDSL_SITE"/nvidia_cutlass_dsl_libs_cu12-*.dist-info/RECORD \
      >> "$RESULT_DIR/code.sha256"
    moe_extra_path="$MOE_WIDTH_CUTEDSL_SITE:$dsl"
  fi
  common=(--checkpoint "$CHECKPOINT" --exchange "$RESULT_DIR/exchange")
  PYTHONPATH="$PWD:$optimus/engine:$optimus" timeout --kill-after=10s 600s \
    "$MOE_WIDTH_ROOT/optimus-native-venv-7343a37-1204/bin/python" \
    -B -m "$entry" --backend optimus "${common[@]}" "$@" \
    >"$RESULT_DIR/optimus.jsonl" 2>"$RESULT_DIR/optimus.log"
  CUDA_HOME="${moe_cuda_home:-$CUDA_HOME}" PATH="${moe_cuda_home:+$moe_cuda_home/bin:}$PATH" \
    PYTHONPATH="$PWD:$sglang/python${moe_extra_path:+:$moe_extra_path}:$deps/lib/python3.12/site-packages" \
    timeout --kill-after=10s 600s \
    "$MIXEDQ_PY" -B -m "$entry" --backend sglang --sglang-table "$table" --matrix \
    "${common[@]}" "$@" >"$RESULT_DIR/sglang.jsonl" 2>"$RESULT_DIR/sglang.log"
  exit 0
fi
case "$entry" in
  experiments.sdar-serving.mixedq_model_smoke) ;;
  experiments.gemma-serving.mixedq_cli|experiments.gemma-serving.native_cli) ;;
  tools.mixedq_llada_sampler_probe) ;;
  tools.mixedq_gemma_load_grid|tools.mixedq_gemma_packed_check|tools.mixedq_gemma_decision_audit|tools.mixedq_gemma_wave_replay|tools.mixedq_workload|tools.mixedq_scheduler_smoke|tools.mixedq_decoder_grid|tools.mixedq_attention_path|integrations.sglang.gemma_runner_probe) ;;
  tools.mixedq_attention_smoke|tools.mixedq_srt_layer|tools.mixedq_llada_runner|tools.mixedq_precision|tools.mixedq_request_smoke|tools.mixedq_optimus_error|tools.mixedq_uniform_forward|tools.mixedq_gemma_reference|tools.mixedq_gemma_operator_replay|tools.mixedq_gemma_capacity|tools.mixedq_llada_hf_reference|tools.mixedq_llada_decision_audit|tools.mixedq_device_roof|tools.mixedq_shape_grid|tools.mixedq_timedb_profile|tools.mixedq_scheduler32|tools.mixedq_scheduler32_native|tools.mixedq_optimus_native) ;;
  *) exit 2 ;;
esac
sha256sum "${entry//./\/}.py" bdlm_serving/runtime/mixedq*.py > "$RESULT_DIR/code.sha256"
if [[ $entry == experiments.sdar-serving.mixedq_model_smoke ||
      ( $entry == tools.mixedq_timedb_profile && ${1:-} == sdar ) ]]; then
  sha256sum experiments/sdar-serving/{srt_wave,timedb_case,atlas_sampler,atlas_sampler_backend,mixedq_model_smoke}.py \
    "$SDAR_PLUGIN_ROOT"/mixedq_sdar_models/{__init__,sdar,qknorm}.py \
    "$TIMEDB_INPUT_MANIFEST" >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == experiments.gemma-serving.* ]]; then
  sha256sum experiments/gemma-serving/{fifo_contract,native_fifo}.py \
    integrations/sglang/{gemma_runner,gemma_entry,gemma_expert_groups}.py >> "$RESULT_DIR/code.sha256"
  if [[ $entry == experiments.gemma-serving.native_cli ]]; then
    sha256sum experiments/gemma-serving/native_{acceptance,request,sglang,projection,slots}.py >> "$RESULT_DIR/code.sha256"
  else
    sha256sum experiments/gemma-serving/mixedq_{fifo,policy,quotes}.py \
      integrations/sglang/{gemma_cohort,gemma_fixed}.py >> "$RESULT_DIR/code.sha256"
  fi
fi
if [[ $entry == tools.mixedq_scheduler32 && -n ${SCHEDULER_SAME_STATE_REPLAY_ROUNDS:-} ]]; then
  sha256sum tools/mixedq_budget_replay.py >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_scheduler32 && -n ${SCHEDULER_NATIVE_PRICE_LIB:-} ]]; then
  sha256sum bdlm_serving/runtime/mixedq_price_candidates.cc "$SCHEDULER_NATIVE_PRICE_LIB" >> "$RESULT_DIR/code.sha256"
  if [[ -n ${SCHEDULER_M2T_GAIN_TABLE:-} ]]; then
    sha256sum "$SCHEDULER_M2T_GAIN_TABLE" >> "$RESULT_DIR/code.sha256"
  fi
fi
if [[ $entry == tools.mixedq_scheduler32 && -n ${SCHEDULER_NATIVE_QUOTE_LIB:-} ]]; then
  sha256sum bdlm_serving/runtime/mixedq_quote_state.cc "$SCHEDULER_NATIVE_QUOTE_LIB" >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_scheduler32 && -n ${SCHEDULER_NATIVE_LIVE_QUOTE_LIB:-} ]]; then
  sha256sum bdlm_serving/runtime/mixedq_quote_state.cc "$SCHEDULER_NATIVE_LIVE_QUOTE_LIB" >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_scheduler32 && -n ${SCHEDULER_NATIVE_NUMERIC_MENU_LIB:-} ]]; then
  sha256sum bdlm_serving/runtime/mixedq_quote_state.cc "$SCHEDULER_NATIVE_NUMERIC_MENU_LIB" >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_timedb_profile ]]; then
  sha256sum tools/{mixedq_llada_runner,mixedq_gemma_wave_replay,mixedq_gemma_decision_audit,mixedq_timedb_spread}.py \
    integrations/sglang/{*.patch,gemma_cohort.py,gemma_entry.py,gemma_expert_groups.py,gemma_fixed.py,gemma_runner.py} \
    >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_scheduler32 ]]; then
  sha256sum tools/{mixedq_llada_runner,mixedq_llada_timedb_replay,mixedq_tail_attribution}.py bdlm_serving/methods/t2t/mud_response.py \
    bdlm_serving/evaluation/response_extension.py benchmarks/response_extension/manifest.json \
    experiments/t2t/serving_slots/ordered_p/{llada_open32,llada_fixed_request,llada_v5_2b,llada_fixed_eos,llada_combined_request}.py \
    >> "$RESULT_DIR/code.sha256"
fi
if [[ ${SCHEDULER_PAIRED_PREFILL_KV:-0} == 1 || ${BDLM_MIXEDQ_LLADA_PREFILL_KV_ONLY:-0} == 1 ||
      ${SCHEDULER_USE_PREFILL_KV_ONLY:-0} == 1 ]]; then
  sha256sum integrations/sglang/0008-bdlm-llada-prefill-kv-only.patch \
    "${SGLANG_CHECKOUT:?}/python/sglang/srt/models/llada2.py" >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_scheduler32_native ]]; then
  sha256sum tools/{mixedq_scheduler32,mixedq_llada_hf_reference}.py bdlm_serving/runtime/{serial,batch}.py \
    bdlm_serving/evaluation/response_extension.py benchmarks/response_extension/manifest.json \
    >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_decoder_grid && ${DECODER_COMPARE_KV_PARTITION:-} == 1 ]]; then
  sha256sum tools/mixedq_attention_path.py tools/mixedq_gemma_load_grid.py >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_decoder_grid && -n ${DECODER_ANCHOR_HISTOGRAMS:-} ]]; then
  sha256sum tools/mixedq_shape_grid.py >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_attention_path ]]; then
  sha256sum tools/mixedq_gemma_load_grid.py >> "$RESULT_DIR/code.sha256"
  if [[ -n ${ATTENTION_PATH_BASELINE:-} ]]; then
    sha256sum "${ATTENTION_PATH_BASELINE//./\/}.py" >> "$RESULT_DIR/code.sha256"
  fi
fi
if [[ -n ${WORKLOAD_PROFILE:-} || ${WORKLOAD_FIXED90:-} == 1 ]]; then
  sha256sum tools/mixedq_live_workload.py bdlm_serving/evaluation/response_extension.py >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_scheduler_smoke ]]; then
  sha256sum integrations/sglang/0003-bdlm-mixedq-scheduler.patch >> "$RESULT_DIR/code.sha256"
  if [[ ${SCHEDULER_FAMILY:-llada21} == gemma ]]; then
    sha256sum integrations/sglang/0004-bdlm-gemma-service.patch \
      integrations/sglang/{gemma_cohort,gemma_entry,gemma_expert_groups,gemma_fixed,gemma_runner,gemma_scheduler}.py \
      experiments/t2t/serving_slots/ordered_p/gemma_combined_request.py \
      >> "$RESULT_DIR/code.sha256"
    if [[ ${BDLM_MIXEDQ_GEMMA_EXPERTS:-} == sglang_fused_tanh ]]; then
      sha256sum integrations/sglang/0005-bdlm-gemma-moe-tanh.patch \
        "${SGLANG_CHECKOUT:?}/python/sglang/srt/layers/moe/fused_moe_triton/fused_moe.py" >> "$RESULT_DIR/code.sha256"
    fi
    if [[ ${BDLM_MIXEDQ_GEMMA_INDEX_POOL:-} == 1 ]]; then
      sha256sum integrations/sglang/{0007-bdlm-gemma-slot-index-pool.patch,gemma_slot_index_pool.py} \
        "${SGLANG_CHECKOUT:?}/python/sglang/srt/model_executor/model_runner.py" >> "$RESULT_DIR/code.sha256"
    fi
  fi
  if [[ ${WORKLOAD_FIXED90:-} == 1 ]]; then
    sha256sum tools/mixedq_frozen_eval.py bdlm_serving/evaluation/{frozen90,scoring}.py >> "$RESULT_DIR/code.sha256"
  fi
fi
if [[ $entry == tools.mixedq_decoder_grid && " $* " == *" gemma "* ]]; then
  sha256sum integrations/sglang/{gemma_entry,gemma_runner,gemma_expert_groups}.py >> "$RESULT_DIR/code.sha256"
  if [[ ${DECODER_COMPARE_GEMMA_MOE:-} == 1 || ${DECODER_GEMMA_EXPERTS:-} == sglang_fused_tanh ]]; then
    sha256sum integrations/sglang/0005-bdlm-gemma-moe-tanh.patch \
      "${SGLANG_CHECKOUT:?}/python/sglang/srt/layers/moe/fused_moe_triton/fused_moe.py" >> "$RESULT_DIR/code.sha256"
  fi
fi
if [[ ${ATTENTION_PATH_FULL_COMPACT:-} == 1 || ${DECODER_GEMMA_FULL_COMPACT:-} == 1 ||
      ${GEMMA_FULL_BACKEND:-} == sglang_triton_compact ]]; then
  sha256sum integrations/sglang/0006-bdlm-gemma-compact-q-tiles.patch \
    "${SGLANG_CHECKOUT:?}/python/sglang/srt/layers/attention/triton_ops/extend_attention.py" >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == tools.mixedq_gemma_reference && " $* " == *" registered-projection"* ]]; then
  sha256sum integrations/sglang/gemma_entry.py \
    experiments/t2t/serving_slots/{gemma_strict_project,gemma_wave_kv}.py >> "$RESULT_DIR/code.sha256"
fi
if [[ $entry == integrations.sglang.gemma_runner_probe ]]; then
  sha256sum integrations/sglang/{gemma_entry,gemma_runner,gemma_fixed}.py \
    tools/mixedq_gemma_packed_fixture.py \
    experiments/t2t/serving_slots/ordered_p/{gemma_combined_request,gemma_stock_open_parent_experts}.py >> "$RESULT_DIR/code.sha256"
  if [[ " $* " == *" cohort-"* || " $* " == *" dynamic-reference "* || " $* " == *" dynamic-promotion "* ]]; then
    sha256sum integrations/sglang/{gemma_cohort,gemma_expert_groups}.py \
      experiments/t2t/serving_slots/ordered_p/gemma_combined_request.py >> "$RESULT_DIR/code.sha256"
  fi
  if [[ " $* " == *" cohort-fixed90 "* ]]; then
    sha256sum tools/mixedq_frozen_eval.py bdlm_serving/evaluation/{frozen90,scoring}.py >> "$RESULT_DIR/code.sha256"
  fi
  if [[ " $* " == *" cohort-profile "* || " $* " == *" cohort-allocations "* ]]; then
    sha256sum integrations/sglang/gemma_profile.py >> "$RESULT_DIR/code.sha256"
  fi
  if [[ " $* " == *" first-event "* ]]; then
    sha256sum integrations/sglang/gemma_first_event.py >> "$RESULT_DIR/code.sha256"
  fi
fi
failed=0
for backend in "$@"; do
  args=("$backend" --out "$RESULT_DIR/$backend.json")
  if [[ $entry == experiments.sdar-serving.mixedq_model_smoke ]]; then
    args=(--checkpoint "$CHECKPOINT" --checkout "$SGLANG_CHECKOUT" --output "$RESULT_DIR/$backend.json" --execute)
  elif [[ $entry == experiments.gemma-serving.native_cli ]]; then
    args=(--checkpoint "$CHECKPOINT" --sglang-checkout "$SGLANG_CHECKOUT" --corpus "$WORKLOAD_CORPUS"
          --batch-size "$backend" --mode fifo --out "$RESULT_DIR/fifo" --memory-mode v4)
  fi
  if [[ $entry == tools.mixedq_srt_layer && ${SRT_LAYER_REUSE_READ_OWNERSHIP:-0} == 1 ]]; then
    args+=(--reuse-read-ownership)
  fi
  if [[ $entry == tools.mixedq_decoder_grid ]]; then
    decoder_rounds=3
    if [[ -n ${DECODER_PROFILE_TRACE:-} || -n ${DECODER_UNIFORM_Q:-} || -n ${DECODER_OPTIMUS_SHAPES:-} ]]; then decoder_rounds=1; fi
    args=("$backend" --checkpoint "${CHECKPOINT:?}" --checkout "${SGLANG_CHECKOUT:?}"
          --prefix "${DECODER_PREFIX:-512}" --suite "${DECODER_SUITE:-short}"
          --seed "${DECODER_SEED:-20261202}"
          --rounds "${DECODER_ROUNDS:-$decoder_rounds}"
          --max-rows "${DECODER_MAX_ROWS:-8192}" --warmup "${DECODER_WARMUP:-2}"
          --repeats "${DECODER_REPEATS:-6}" --out "$RESULT_DIR/$backend.jsonl")
    if [[ -n ${DECODER_ONLY:-} ]]; then
      read -r -a selected <<< "$DECODER_ONLY"
      args+=(--only "${selected[@]}")
    fi
    if [[ ${DECODER_NVTX_FORWARD:-} == 1 ]]; then args+=(--nvtx-forward); fi
    if [[ ${DECODER_COMPARE_GEMMA_PLAN_VALIDATION:-} == 1 ]]; then
      args+=(--compare-gemma-plan-validation)
    fi
    if [[ ${DECODER_COMPARE_GEMMA_ENCODER_REQUIREMENTS:-} == 1 ]]; then
      args+=(--compare-gemma-encoder-requirements)
    fi
    if [[ ${DECODER_COMPARE_GEMMA_COMBINED_HOST:-} == 1 ]]; then
      args+=(--compare-gemma-combined-host)
    fi
    if [[ ${DECODER_PROFILE_GEMMA_COMBINED_HOST:-} == 1 ]]; then
      args+=(--profile-gemma-combined-host)
    fi
    if [[ ${DECODER_COMPARE_LLADA_OPTIMUS:-} == 1 ]]; then
      args+=(--compare-llada-optimus)
    fi
    if [[ -n ${DECODER_UNIFORM_Q:-} ]]; then
      read -r -a tiers <<< "$DECODER_UNIFORM_Q"
      read -r -a counts <<< "${DECODER_BATCH_SIZES:?}"
      args+=(--uniform-q "${tiers[@]}" --batch-sizes "${counts[@]}")
      if [[ ${DECODER_UNIFORM_SERIAL_AUDIT:-} == 1 ]]; then args+=(--uniform-serial-audit); fi
      if [[ ${DECODER_SERIAL_LAYER_AUDIT:-} == 1 ]]; then args+=(--serial-layer-audit); fi
      if [[ ${DECODER_COMPARE_KV_PARTITION:-} == 1 ]]; then args+=(--compare-kv-partition); fi
      if [[ ${DECODER_GEMMA_LOGIT_STORAGE:-} == 1 || ${DECODER_GEMMA_LOGIT_STORAGE:-} == shared ]]; then
        if [[ $DECODER_GEMMA_LOGIT_STORAGE == shared ]]; then
          args+=(--gemma-logit-storage shared)
        else
          args+=(--gemma-logit-storage)
        fi
        if [[ ${DECODER_GEMMA_HEAD_REPLAY:-} == 1 ]]; then args+=(--gemma-head-replay); fi
        if [[ -n ${DECODER_GEMMA_EXPERTS:-} ]]; then
          args+=(--profile-gemma-experts "$DECODER_GEMMA_EXPERTS")
        fi
      fi
      if [[ -n ${DECODER_UNIFORM_BACKEND:-} ]]; then args+=(--uniform-backend "$DECODER_UNIFORM_BACKEND"); fi
    fi
    if [[ -n ${DECODER_MATCH_AT:-} ]]; then
      read -r -a anchors <<< "$DECODER_MATCH_AT"
      args+=(--match-at "${anchors[@]}")
      if [[ -n ${DECODER_ANCHOR_PREFIX_TRACE:-} ]]; then
        args+=(--anchor-prefix-trace "$DECODER_ANCHOR_PREFIX_TRACE")
      fi
      if [[ -n ${DECODER_ANCHOR_HISTOGRAMS:-} ]]; then
        args+=(--anchor-histograms "$DECODER_ANCHOR_HISTOGRAMS")
      fi
      if [[ -n ${ATTENTION_PATH_BASELINE:-} || ${DECODER_GEMMA_FULL_BUCKETS:-} == 1 ||
            ${DECODER_GEMMA_FULL_COMPACT:-} == 1 ]]; then
        args+=(--moe-sliding-backend "${GEMMA_SLIDING_BACKEND:-sgl_fa3}")
        if [[ ${DECODER_GEMMA_FULL_COMPACT:-} == 1 ]]; then
          args+=(--gemma-full-compact)
        elif [[ ${DECODER_GEMMA_FULL_BUCKETS:-} == 1 ]]; then
          args+=(--gemma-full-buckets)
        else
          args+=(--compare-attention-metadata "$ATTENTION_PATH_BASELINE")
        fi
      fi
      if [[ -n ${DECODER_GEMMA_EXPERTS:-} ]]; then
        args+=(--profile-gemma-experts "$DECODER_GEMMA_EXPERTS")
      fi
    fi
    if [[ -n ${DECODER_OPTIMUS_SHAPES:-} ]]; then args+=(--optimus-shapes "$DECODER_OPTIMUS_SHAPES"); fi
    if [[ -n ${DECODER_FIXED_ADDRESS_GRAPH:-} ]]; then
      args+=(--compare-fixed-address-graph "$DECODER_FIXED_ADDRESS_GRAPH")
    fi
    if [[ -n ${DECODER_PROFILE_TRACE:-} ]]; then
      args+=(--profile-trace "$DECODER_PROFILE_TRACE")
      if [[ -n ${DECODER_TRACE_TURNS:-} ]]; then
        read -r -a turns <<< "$DECODER_TRACE_TURNS"
        args+=(--trace-turns "${turns[@]}")
      elif [[ -n ${DECODER_TRACE_CROSS_N:-} ]]; then
        read -r -a cells <<< "$DECODER_TRACE_CROSS_N"
        args+=(--profile-cross-n "${cells[@]}")
      else
        read -r -a counts <<< "${DECODER_BATCH_SIZES:?}"
        args+=(--batch-sizes "${counts[@]}" --shape-draws "${DECODER_SHAPE_DRAWS:-3}")
      fi
      if [[ ${DECODER_GEMMA_LOGIT_STORAGE:-} == shared ]]; then
        args+=(--gemma-logit-storage shared)
      fi
      if [[ ${DECODER_COMPARE_PLAN_REUSE:-} == 1 ]]; then
        args+=(--compare-plan-reuse)
      fi
      if [[ -n ${ATTENTION_PATH_BASELINE:-} ]]; then
        args+=(--compare-attention-metadata "$ATTENTION_PATH_BASELINE")
      fi
      if [[ ${DECODER_COMPARE_GEMMA_MOE:-} == 1 ]]; then
        args+=(--compare-gemma-moe --moe-sliding-backend "${GEMMA_SLIDING_BACKEND:-flashinfer_fa2}")
      fi
      if [[ -n ${DECODER_GEMMA_EXPERTS:-} ]]; then
        args+=(--profile-gemma-experts "$DECODER_GEMMA_EXPERTS")
      fi
      if [[ ${DECODER_GEMMA_MOE_LAYER_CHECK:-} == 1 ]]; then
        args+=(--gemma-moe-layer-check)
      fi
      if [[ ${DECODER_PROFILE_LLADA_MOE:-} == 1 ]]; then
        args+=(--profile-llada-moe)
      fi
    fi
    if [[ -n ${DECODER_LLADA_MOE_CONFIG:-} ]]; then
      args+=(--llada-moe-config "$DECODER_LLADA_MOE_CONFIG")
    fi
    if [[ -n ${DECODER_LLADA_MOE_REFERENCE_CONFIG:-} ]]; then
      args+=(--llada-moe-reference-config "$DECODER_LLADA_MOE_REFERENCE_CONFIG")
    fi
  elif [[ $entry == tools.mixedq_workload ]]; then
    args=("${WORKLOAD_GEOMETRY:?}" --arm "${WORKLOAD_ARM:?}" --layer "${WORKLOAD_LAYER:?}"
          --gpu-replay "$RESULT_DIR/$backend.json")
  elif [[ $entry == tools.mixedq_scheduler_smoke ]]; then
    args=("${backend%%:*}" --checkpoint "${CHECKPOINT:?}" --checkout "${SGLANG_CHECKOUT:?}"
          --family "${SCHEDULER_FAMILY:-llada21}" --out "$RESULT_DIR/$backend.json")
    if [[ ${SCHEDULER_FAMILY:-llada21} == gemma && -n ${GEMMA_FULL_BACKEND:-} ]]; then
      args+=(--gemma-full-backend "$GEMMA_FULL_BACKEND")
    fi
    case "$backend" in
      *:budget-fixed) args+=(--budget-check fixed) ;;
      *:budget-external) args+=(--budget-check external) ;;
      *:budget-dynamic) args+=(--budget-check dynamic) ;;
      *:*) args+=(--llada-plan "${backend#*:}") ;;
    esac
    if [[ ${SCHEDULER_QUEUE_CHECK:-0} == 1 ]]; then args+=(--queue-check); fi
    if [[ -n ${WORKLOAD_PROFILE:-} ]]; then
      args+=(--profile "$WORKLOAD_PROFILE" --frozen-corpus "${WORKLOAD_CORPUS:?}"
             --extension-corpus "${WORKLOAD_EXTENSION:?}" --max-active "${WORKLOAD_ACTIVE:-16}"
             --kv-slots "${WORKLOAD_KV_SLOTS:-32768}")
      if [[ -n ${WORKLOAD_LIMIT:-} ]]; then args+=(--limit "$WORKLOAD_LIMIT"); fi
      if [[ -n ${WORKLOAD_START:-} ]]; then args+=(--workload-start "$WORKLOAD_START"); fi
      if [[ -n ${WORKLOAD_INTERVAL_MS:-} ]]; then args+=(--interval-ms "$WORKLOAD_INTERVAL_MS"); fi
    fi
    if [[ ${WORKLOAD_FIXED90:-} == 1 ]]; then
      args+=(--fixed90 --frozen-corpus "${WORKLOAD_CORPUS:?}" --max-active "${WORKLOAD_ACTIVE:-16}"
             --kv-slots "${WORKLOAD_KV_SLOTS:-32768}")
      if [[ -n ${GEMMA_FIXED_TIERS:-} ]]; then
        read -r -a fixed <<< "$GEMMA_FIXED_TIERS"
        args+=(--fixed-tiers "${fixed[@]}")
      fi
    fi
  elif [[ $entry == tools.mixedq_attention_path ]]; then
    args=("$backend" --prefix "${GRID_PREFIX:-512}" --out "$RESULT_DIR/$backend.jsonl")
    if [[ ${ATTENTION_PATH_KV_PARTITION:-} == 1 ]]; then args+=(--kv-partition-invariance); fi
    if [[ ${ATTENTION_PATH_MATCHED:-} == 1 ]]; then args+=(--matched); fi
    if [[ ${ATTENTION_PATH_OPTIMUS_PHASES:-} == 1 ]]; then args+=(--optimus-phases); fi
    if [[ ${ATTENTION_PATH_FULL_BUCKETS:-} == 1 ]]; then args+=(--full-buckets); fi
    if [[ ${ATTENTION_PATH_FULL_COMPACT:-} == 1 ]]; then args+=(--full-compact); fi
    if [[ ${ATTENTION_PATH_INCLUDE_OPTIMUS:-} == 1 ]]; then args+=(--include-optimus); fi
    if [[ -n ${ATTENTION_PATH_BASELINE:-} ]]; then
      args+=(--baseline-module "$ATTENTION_PATH_BASELINE")
    fi
  elif [[ $entry == tools.mixedq_gemma_load_grid && $backend == *:capacity:* ]]; then
    args=("${backend%%:*}" --capacity-backend "${backend##*:}" --prefix "${GRID_PREFIX:?}"
          --out "$RESULT_DIR/$backend.json")
    if [[ -n ${GRID_TIERS:-} ]]; then
      read -r -a tiers <<< "$GRID_TIERS"
      args+=(--tier "${tiers[@]}")
    fi
    if [[ -n ${GRID_BATCHES:-} ]]; then
      read -r -a batches <<< "$GRID_BATCHES"
      args+=(--batch "${batches[@]}")
    fi
  elif [[ $entry == tools.mixedq_gemma_load_grid && $backend == *:paired ]]; then
    args=("${backend%%:*}" --paired --prefix "${GRID_PREFIX:?}" --out "$RESULT_DIR/$backend.json")
  elif [[ $entry == tools.mixedq_gemma_load_grid && $backend == *:* ]]; then
    args=("${backend%%:*}" --candidate "${backend#*:}" --out "$RESULT_DIR/$backend.json")
  elif [[ $entry == integrations.sglang.gemma_runner_probe ]]; then
    args=(--case "$backend" --checkpoint "${CHECKPOINT:?}" --sglang-checkout "${SGLANG_CHECKOUT:?}"
          --out "$RESULT_DIR/$backend.json")
    if [[ -n ${GEMMA_SLIDING_BACKEND:-} ]]; then args+=(--sliding-backend "$GEMMA_SLIDING_BACKEND"); fi
    if [[ -n ${GEMMA_FULL_BACKEND:-} ]]; then args+=(--full-backend "$GEMMA_FULL_BACKEND"); fi
    if [[ $backend == cohort-workload ]]; then
      args+=(--workload-corpus "${WORKLOAD_CORPUS:?}")
      if [[ -n ${WORKLOAD_PROFILE:-} ]]; then
        args+=(--workload-extension "${WORKLOAD_EXTENSION:?}" --workload-profile "$WORKLOAD_PROFILE"
               --workload-active "${WORKLOAD_ACTIVE:-4}")
        if [[ -n ${WORKLOAD_LIMIT:-} ]]; then args+=(--workload-limit "$WORKLOAD_LIMIT"); fi
        if [[ -n ${WORKLOAD_INTERVAL_MS:-} ]]; then args+=(--workload-interval-ms "$WORKLOAD_INTERVAL_MS"); fi
      fi
    fi
    if [[ $backend == cohort-fixed90 ]]; then
      read -r -a fixed <<< "${GEMMA_FIXED_TIERS:?}"
      args+=(--workload-corpus "${WORKLOAD_CORPUS:?}" --workload-active "${WORKLOAD_ACTIVE:-6}"
             --fixed-tiers "${fixed[@]}")
    fi
  elif [[ $entry == tools.mixedq_precision || $entry == tools.mixedq_request_smoke ]]; then
    args=(--checkpoint "${CHECKPOINT:?}" --sglang-checkout "${SGLANG_CHECKOUT:?}" --out "$RESULT_DIR/$backend.json")
    if [[ $entry == tools.mixedq_precision && $backend != precision ]]; then
      args+=(--mode "$backend")
    fi
    if [[ $entry == tools.mixedq_request_smoke ]]; then
      case "$backend" in
        direct) ;;
        transport) args+=(--schedule-transport) ;;
        transport-v1) args+=(--schedule-transport --frozen-five) ;;
        transport-v1-unified) args+=(--schedule-transport --frozen-five --backend flashinfer_unified) ;;
        transport-v1-fa2) args+=(--schedule-transport --frozen-five --backend flashinfer_fa2) ;;
        transport-v1-ut) args+=(--schedule-transport --frozen-five --prefill-backend flashinfer_unified) ;;
        transport-v1-tu) args+=(--schedule-transport --frozen-five --prefill-backend sglang_triton --backend flashinfer_unified) ;;
        transport-v1-edges) args+=(--schedule-transport --frozen-edges) ;;
        transport-paired) args+=(--schedule-transport --compare-backend flashinfer_unified) ;;
        transport-paired-fa2) args+=(--schedule-transport --backend flashinfer_fa2 --compare-backend flashinfer_unified) ;;
        dynamic-fa2-fa3)
          args+=(--workload-corpus "${WORKLOAD_CORPUS:?}" --max-new-tokens 512
                 --prefill-backend sglang_triton --backend flashinfer_fa2 --compare-backend sgl_fa3 --repeats 2) ;;
        dynamic-fa2-plan|dynamic-fa3-plan)
          route=flashinfer_fa2
          if [[ $backend == dynamic-fa3-plan ]]; then route=sgl_fa3; fi
          args+=(--workload-corpus "${WORKLOAD_CORPUS:?}" --max-new-tokens 512
                 --prefill-backend sglang_triton --backend "$route" --compare-schedule-plan) ;;
        dynamic-fa3-vector)
          args+=(--workload-corpus "${WORKLOAD_CORPUS:?}" --max-new-tokens 512
                 --prefill-backend sglang_triton --backend sgl_fa3 --compare-external-vector) ;;
        *) exit 2 ;;
      esac
    fi
  elif [[ $entry == tools.mixedq_shape_grid ]]; then
    args=(run "${GRID_MANIFEST:?}" --backend "$backend" --prefix "${GRID_PREFIX:?}"
          --lane "${GRID_LANE:?}" --region "${GRID_REGION:?}"
          --out "$RESULT_DIR/$backend.jsonl")
    if [[ -n ${GRID_PAIR_IDS:-} ]]; then
      read -r -a pairs <<< "$GRID_PAIR_IDS"
      for pair in "${pairs[@]}"; do args+=(--pair-id "$pair"); done
    else
      args+=(--limit "${GRID_LIMIT:?}")
    fi
  elif [[ $entry == tools.mixedq_optimus_native ]]; then
    args=(--source "${OPTIMUS_NATIVE_SOURCE:?}" --checkpoint "${CHECKPOINT:?}"
          --out "$RESULT_DIR/$backend")
    if [[ $backend == t2t ]]; then
      args+=(--qualify-t2t "${OPTIMUS_T2T_CHUNK:-8}")
    elif [[ $backend == elastic ]]; then
      args+=(--elastic-corpus "${WORKLOAD_CORPUS:?}" --elastic-concurrency "${OPTIMUS_ELASTIC_N:?}"
             --elastic-prefill-rows "${OPTIMUS_PREFILL_ROWS:-8192}"
             --cohort "${SCHEDULER_COHORT:-extension90}" --seed "${SCHEDULER_SEED:-20261204}")
      if [[ -n ${OPTIMUS_FIFO_BACKLOG:-} ]]; then args+=(--elastic-backlog "$OPTIMUS_FIFO_BACKLOG"); fi
      if [[ ${OPTIMUS_ADMISSION_TRACE:-0} == 1 ]]; then args+=(--elastic-admission-trace); fi
      if [[ ${OPTIMUS_FORWARD_PROFILE:-0} == 1 ]]; then args+=(--elastic-forward-profile); fi
      if [[ ${OPTIMUS_PLANNER_PROFILE:-0} == 1 ]]; then args+=(--elastic-planner-profile); fi
      if [[ -n ${OPTIMUS_STEADY_WINDOWS:-} ]]; then args+=(--elastic-steady-windows "$OPTIMUS_STEADY_WINDOWS"); fi
      if [[ -n ${OPTIMUS_REQUEST_COUNT:-} ]]; then args+=(--elastic-request-count "$OPTIMUS_REQUEST_COUNT"); fi
      if [[ -n ${OPTIMUS_FRAMEWORK_SHAPE_ROUNDS:-} ]]; then
        read -r -a framework_shape_rounds <<< "$OPTIMUS_FRAMEWORK_SHAPE_ROUNDS"
        args+=(--framework-shape-rounds "${framework_shape_rounds[@]}")
      fi
    else
      read -r -a optimus_chunks <<< "${OPTIMUS_CHUNKS:?}"
      args+=(--chunks "${optimus_chunks[@]}")
      if [[ ${OPTIMUS_PROFILE_T2T:-0} == 1 ]]; then args+=(--profile-t2t); fi
      if [[ $backend == unmask ]]; then
        args+=(--unmask-dataset "${OPTIMUS_UNMASK_DATASET:?}" --unmask-count "${OPTIMUS_UNMASK_COUNT:-90}"
               --unmask-concurrency "${OPTIMUS_UNMASK_CONCURRENCY:-32}")
      else
        [[ $backend == forward ]]
        read -r -a optimus_batches <<< "${OPTIMUS_BATCHES:?}"
        args+=(--batches "${optimus_batches[@]}" --output-length "${OPTIMUS_OUTPUT_LENGTH:-512}"
               --repeats "${OPTIMUS_REPEATS:-2}")
      fi
    fi
  elif [[ $entry == tools.mixedq_scheduler32 ]]; then
    args=(--count "$backend" --checkpoint "${CHECKPOINT:?}" --checkout "${SGLANG_CHECKOUT:?}"
          --corpus "${WORKLOAD_CORPUS:?}" --atlas "${SCHEDULER_TPF_ATLAS:?}"
          --timedb "${SCHEDULER_TIMEDB:?}" --out "$RESULT_DIR/n$backend")
    args+=(--cohort "${SCHEDULER_COHORT:-frozen90}" --seed "${SCHEDULER_SEED:-20261203}")
    if [[ -n ${SCHEDULER_PHASE_REPLAY:-} ]]; then args+=(--phase-replay "$SCHEDULER_PHASE_REPLAY/n$backend"); fi
    if [[ -n ${SCHEDULER_PHASE_MANIFEST:-} ]]; then args+=(--phase-probe-manifest "$SCHEDULER_PHASE_MANIFEST/n$backend.json"); fi
    if [[ -n ${SCHEDULER_PROBE_ROUNDS:-} ]]; then
      read -r -a probe_rounds <<< "$SCHEDULER_PROBE_ROUNDS"
      args+=(--probe-rounds "${probe_rounds[@]}")
    fi
    if [[ -n ${SCHEDULER_MIXED_PREFILL_PROBE_ROUNDS:-} ]]; then
      read -r -a mixed_rounds <<< "$SCHEDULER_MIXED_PREFILL_PROBE_ROUNDS"
      args+=(--mixed-prefill-probe-rounds "${mixed_rounds[@]}")
    fi
    if [[ -n ${SCHEDULER_TRACE_MIXED_LAYERS:-} ]]; then
      args+=(--trace-mixed-layers "$SCHEDULER_TRACE_MIXED_LAYERS")
    fi
    if [[ ${SCHEDULER_PROBE_OTHER_H800:-0} == 1 ]]; then args+=(--probe-other-h800); fi
    if [[ ${SCHEDULER_DEFER_PROBE_GEN2:-0} == 1 ]]; then args+=(--defer-probe-gen2); fi
    if [[ -n ${SCHEDULER_CLOSING_TIMEDB:-} ]]; then args+=(--closing-timedb "$SCHEDULER_CLOSING_TIMEDB"); fi
    if [[ -n ${SCHEDULER_PRIOR_CLOSING_TIMEDB:-} ]]; then args+=(--prior-closing-timedb "$SCHEDULER_PRIOR_CLOSING_TIMEDB"); fi
    if [[ -n ${SCHEDULER_CLOSING_PREFIX_COST:-} ]]; then args+=(--closing-prefix-cost "$SCHEDULER_CLOSING_PREFIX_COST"); fi
    if [[ ${SCHEDULER_PAIRED_CLOSING:-0} == 1 ]]; then args+=(--paired-closing); fi
    if [[ ${SCHEDULER_PROFILE_HOST:-0} == 1 ]]; then args+=(--profile-host); fi
    if [[ ${SCHEDULER_PAIRED_GC:-0} == 1 ]]; then args+=(--paired-gc); fi
    if [[ ${SCHEDULER_PAIRED_FIXED_BLOCK:-0} == 1 ]]; then args+=(--paired-fixed-block); fi
    if [[ ${SCHEDULER_PAIRED_PREVIEW:-0} == 1 ]]; then args+=(--paired-preview); fi
    if [[ ${SCHEDULER_PAIRED_LIGHT_FIXED:-0} == 1 ]]; then args+=(--paired-light-fixed); fi
    if [[ ${SCHEDULER_PAIRED_SAMPLING:-0} == 1 ]]; then args+=(--paired-sampling); fi
    if [[ ${SCHEDULER_PAIRED_SOLVER:-0} == 1 ]]; then args+=(--paired-solver); fi
    if [[ ${SCHEDULER_PAIRED_RESIDENT_METADATA:-0} == 1 ]]; then args+=(--paired-resident-metadata); fi
    if [[ ${SCHEDULER_PAIRED_COMMITTED_PREFIX:-0} == 1 ]]; then args+=(--paired-committed-prefix); fi
    if [[ ${SCHEDULER_PAIRED_LOGIT_CHECK:-0} == 1 ]]; then args+=(--paired-logit-check); fi
    if [[ ${SCHEDULER_PAIRED_HEAD_CLOSE:-0} == 1 ]]; then args+=(--paired-head-close); fi
    if [[ ${SCHEDULER_USE_LOGIT_EXTREMA:-0} == 1 ]]; then args+=(--use-logit-extrema); fi
    if [[ ${SCHEDULER_AUDIT_TAIL_DELIVERY:-0} == 1 ]]; then args+=(--audit-tail-delivery); fi
    if [[ ${SCHEDULER_PAIRED_PREFILL_KV:-0} == 1 ]]; then args+=(--paired-prefill-kv); fi
    if [[ ${SCHEDULER_PAIRED_LIVE_PREFILL:-0} == 1 ]]; then args+=(--paired-live-prefill); fi
    if [[ -n ${SCHEDULER_PAIRED_PREFILL_ATTENTION:-} ]]; then
      args+=(--paired-prefill-attention "$SCHEDULER_PAIRED_PREFILL_ATTENTION")
    fi
    if [[ ${SCHEDULER_PAIRED_PREFILL_WIDTH:-0} == 1 ]]; then
      read -r -a widths <<< "${SCHEDULER_PREFILL_WIDTHS:-16 32}"
      args+=(--paired-prefill-width "${widths[@]}")
    fi
    if [[ ${SCHEDULER_PROFILE_PREFILL:-0} == 1 ]]; then args+=(--profile-prefill); fi
    if [[ ${SCHEDULER_COMPLETE_FIRST_CYCLE:-0} == 1 ]]; then args+=(--complete-first-cycle); fi
    if [[ -n ${SCHEDULER_FIXED_REQUEST_COUNT:-} ]]; then args+=(--fixed-request-count "$SCHEDULER_FIXED_REQUEST_COUNT"); fi
    if [[ -n ${SCHEDULER_STEADY_WINDOWS:-} ]]; then args+=(--steady-windows "$SCHEDULER_STEADY_WINDOWS"); fi
    if [[ ${SCHEDULER_REVERSE_QUALITY_ORDER:-0} == 1 ]]; then args+=(--reverse-quality-order); fi
    if [[ -n ${SCHEDULER_DECODER_MOE_ARM:-} ]]; then args+=(--decoder-moe-arm "$SCHEDULER_DECODER_MOE_ARM"); fi
    if [[ ${SCHEDULER_FREEZE_STARTUP_GC:-0} == 1 ]]; then args+=(--freeze-startup-gc); fi
    if [[ -n ${SCHEDULER_TRACE_RETENTION:-} ]]; then args+=(--trace-retention "$SCHEDULER_TRACE_RETENTION"); fi
    if [[ ${SCHEDULER_PAIRED_REQUEST_METADATA:-0} == 1 ]]; then args+=(--paired-request-metadata); fi
    if [[ ${SCHEDULER_PAIRED_HOST_EDITS:-0} == 1 ]]; then args+=(--paired-host-edits); fi
    if [[ ${SCHEDULER_PAIRED_READ_OWNERSHIP:-0} == 1 ]]; then args+=(--paired-read-ownership); fi
    if [[ ${SCHEDULER_PAIRED_QUOTE_MENU:-0} == 1 ]]; then args+=(--paired-quote-menu); fi
    if [[ ${SCHEDULER_PAIRED_QUOTE_USAGE:-0} == 1 ]]; then args+=(--paired-quote-usage); fi
    if [[ ${SCHEDULER_PAIRED_MENU_REUSE:-0} == 1 ]]; then args+=(--paired-menu-reuse); fi
    if [[ ${SCHEDULER_PAIRED_PROJECTION_PREFIX:-0} == 1 ]]; then args+=(--paired-projection-prefix); fi
    if [[ ${SCHEDULER_PAIRED_PROJECTION_ROWS:-0} == 1 ]]; then args+=(--paired-projection-rows); fi
    if [[ ${SCHEDULER_PAIRED_PAID_PREFIX:-0} == 1 ]]; then args+=(--paired-paid-prefix); fi
    if [[ ${SCHEDULER_PAIRED_DIRECT_TRANSPORT:-0} == 1 ]]; then args+=(--paired-direct-transport); fi
    if [[ ${SCHEDULER_PAIRED_READ_PREFIX:-0} == 1 ]]; then args+=(--paired-read-prefix); fi
    if [[ ${SCHEDULER_PAIRED_BATCH_PLANNER:-0} == 1 ]]; then args+=(--paired-batch-planner); fi
    if [[ -n ${SCHEDULER_NATIVE_PRICE_LIB:-} ]]; then
      if [[ ${SCHEDULER_PAIRED_COUNTED_MENU:-0} == 1 ]]; then
        args+=(--paired-counted-menu "$SCHEDULER_NATIVE_PRICE_LIB")
      else
        args+=(--paired-native-planner "$SCHEDULER_NATIVE_PRICE_LIB")
      fi
    fi
    if [[ -n ${SCHEDULER_M2T_GAIN_TABLE:-} ]]; then
      args+=(--paired-gain-table "$SCHEDULER_M2T_GAIN_TABLE")
    fi
    if [[ ${SCHEDULER_PAIRED_ORDERED_BUDGET:-0} == 1 ]]; then args+=(--paired-ordered-budget); fi
    if [[ ${SCHEDULER_PAIRED_COMPACT_STATE:-0} == 1 ]]; then args+=(--paired-compact-state); fi
    if [[ ${SCHEDULER_PAIRED_SLOT_ENTRIES:-0} == 1 ]]; then args+=(--paired-slot-entries); fi
    if [[ ${SCHEDULER_PAIRED_COMBINED_PLAN:-0} == 1 ]]; then args+=(--paired-combined-plan); fi
    if [[ ${SCHEDULER_PAIRED_SAMPLED_LOGITS:-0} == 1 ]]; then args+=(--paired-sampled-logits); fi
    if [[ ${SCHEDULER_PAIRED_PRIVATE_LAYOUT:-0} == 1 ]]; then args+=(--paired-private-layout); fi
    if [[ ${SCHEDULER_PAIRED_BATCH_UPLOADS:-0} == 1 ]]; then args+=(--paired-batch-uploads); fi
    if [[ ${SCHEDULER_PAIRED_PREWRITE_HEAD:-0} == 1 ]]; then args+=(--paired-prewrite-head); fi
    if [[ ${SCHEDULER_PAIRED_PREFIX_LEDGER:-0} == 1 ]]; then args+=(--paired-prefix-ledger); fi
    if [[ ${SCHEDULER_PAIRED_DEVICE_OWNERSHIP:-0} == 1 ]]; then args+=(--paired-device-ownership); fi
    if [[ ${SCHEDULER_PAIRED_GROUPED_PRICE:-0} == 1 ]]; then args+=(--paired-grouped-price); fi
    if [[ -n ${SCHEDULER_NATIVE_QUOTE_LIB:-} ]]; then args+=(--paired-native-quotes "$SCHEDULER_NATIVE_QUOTE_LIB"); fi
    if [[ -n ${SCHEDULER_NATIVE_LIVE_QUOTE_LIB:-} ]]; then
      args+=(--native-live-quotes "$SCHEDULER_NATIVE_LIVE_QUOTE_LIB")
    fi
    if [[ -n ${SCHEDULER_NATIVE_NUMERIC_MENU_LIB:-} ]]; then
      args+=(--native-numeric-menus "$SCHEDULER_NATIVE_NUMERIC_MENU_LIB")
    fi
    if [[ ${SCHEDULER_NUMERIC_MENU_COLUMNS:-0} == 1 ]]; then args+=(--numeric-menu-columns); fi
    if [[ ${SCHEDULER_PROFILE_NUMERIC_QUOTES:-0} == 1 ]]; then args+=(--profile-numeric-quotes); fi
    if [[ ${SCHEDULER_PROFILE_NUMERIC_PRICE:-0} == 1 ]]; then args+=(--profile-numeric-price); fi
    if [[ ${SCHEDULER_NUMERIC_JOINT_MENU:-0} == 1 ]]; then args+=(--numeric-joint-menu); fi
    if [[ ${SCHEDULER_NUMERIC_EOS_MENU:-0} == 1 ]]; then args+=(--numeric-eos-menu); fi
    if [[ ${SCHEDULER_BATCHED_QUOTE:-0} == 1 ]]; then args+=(--batched-quote); fi
    if [[ ${SCHEDULER_BRACKET_PRICE:-0} == 1 ]]; then args+=(--bracket-price); fi
    if [[ ${SCHEDULER_NATIVE_BUDGET_VALIDATOR:-0} == 1 ]]; then args+=(--native-budget-validator); fi
    if [[ ${SCHEDULER_PACKED_PAID_HEAD:-0} == 1 ]]; then args+=(--packed-paid-head); fi
    if [[ ${SCHEDULER_COMPACT_DECODER_AUDIT:-0} == 1 ]]; then args+=(--compact-decoder-audit); fi
    if [[ ${SCHEDULER_BATCH_KV_RECLAIMS:-0} == 1 ]]; then args+=(--batch-kv-reclaims); fi
    if [[ ${SCHEDULER_UNIQUE_PROMPT_OWNERSHIP:-0} == 1 ]]; then args+=(--unique-prompt-ownership); fi
    if [[ ${SCHEDULER_TUNE_PREFILL_MOE:-0} == 1 ]]; then args+=(--tune-prefill-moe); fi
    if [[ ${SCHEDULER_PAIRED_ORDINARY_CHOICE:-0} == 1 ]]; then args+=(--paired-ordinary-choice); fi
    if [[ ${SCHEDULER_PAIRED_TERMINAL_DEBT_COUNTS:-0} == 1 ]]; then args+=(--paired-terminal-debt-counts); fi
    if [[ ${SCHEDULER_PAIRED_JOINT_CHOICE:-0} == 1 ]]; then args+=(--paired-joint-choice); fi
    if [[ ${SCHEDULER_PAIRED_UNIQUE_PRICE_VECTORS:-0} == 1 ]]; then args+=(--paired-unique-price-vectors); fi
    if [[ -n ${SCHEDULER_PAIRED_DECODER_MOE_CONFIG:-} ]]; then
      args+=(--paired-decoder-moe-config "$SCHEDULER_PAIRED_DECODER_MOE_CONFIG")
    fi
    if [[ ${SCHEDULER_USE_SHARED_QUOTE_MENU:-0} == 1 ]]; then args+=(--use-shared-quote-menu); fi
    if [[ ${SCHEDULER_PAIRED_PRICE_SOLVER:-0} == 1 ]]; then args+=(--paired-price-solver); fi
    if [[ ${SCHEDULER_PAIRED_KV_LEASES:-0} == 1 ]]; then args+=(--paired-kv-leases); fi
    if [[ ${SCHEDULER_PAIRED_TRANSPORT_CHECKS:-0} == 1 ]]; then args+=(--paired-transport-checks); fi
    if [[ ${SCHEDULER_PAIRED_SLOT_CHECKS:-0} == 1 ]]; then args+=(--paired-slot-checks); fi
    if [[ ${SCHEDULER_USE_SETWISE_SLOT_CHECKS:-0} == 1 ]]; then args+=(--use-setwise-slot-checks); fi
    if [[ ${SCHEDULER_USE_PRICE_SOLVER:-0} == 1 ]]; then args+=(--use-price-solver); fi
    if [[ -n ${SCHEDULER_PRICE_ROW_TARGET:-} ]]; then args+=(--price-row-target "$SCHEDULER_PRICE_ROW_TARGET"); fi
    if [[ -n ${SCHEDULER_STAGE_BIAS:-} ]]; then args+=(--stage-bias "$SCHEDULER_STAGE_BIAS"); fi
    if [[ -n ${SCHEDULER_NUMERIC_SOLVER:-} ]]; then args+=(--numeric-solver "$SCHEDULER_NUMERIC_SOLVER"); fi
    if [[ ${SCHEDULER_SAME_STATE_PROBE:-0} == 1 ]]; then args+=(--same-state-probe); fi
    if [[ -n ${SCHEDULER_SAME_STATE_REPLAY_ROUNDS:-} ]]; then
      read -r -a replay_rounds <<< "$SCHEDULER_SAME_STATE_REPLAY_ROUNDS"
      args+=(--same-state-replay-rounds "${replay_rounds[@]}")
    fi
    if [[ ${SCHEDULER_USE_READ_OWNERSHIP:-0} == 1 ]]; then args+=(--use-read-ownership); fi
    if [[ ${SCHEDULER_USE_HOST_EDITS:-0} == 1 ]]; then args+=(--use-host-edits); fi
    if [[ ${SCHEDULER_PAIRED_EARLY_SPAWN:-0} == 1 ]]; then args+=(--paired-early-spawn); fi
    if [[ -n ${SCHEDULER_EARLY_SPAWN_ROW_TARGET:-} ]]; then
      args+=(--early-spawn-row-target "$SCHEDULER_EARLY_SPAWN_ROW_TARGET")
    fi
    if [[ ${SCHEDULER_USE_PREFILL_KV_ONLY:-0} == 1 ]]; then args+=(--use-prefill-kv-only); fi
    if [[ ${SCHEDULER_BATCH_FROZEN_SAMPLING:-0} == 1 ]]; then args+=(--batch-frozen-sampling); fi
    if [[ ${SCHEDULER_USE_COMMITTED_PREFIX:-0} == 1 ]]; then args+=(--use-committed-prefix); fi
    if [[ -n ${SCHEDULER_ROW_CAP_SWEEP:-} ]]; then
      read -r -a row_targets <<< "$SCHEDULER_ROW_CAP_SWEEP"
      args+=(--row-cap-sweep "${row_targets[@]}")
    fi
  elif [[ $entry == tools.mixedq_scheduler32_native ]]; then
    args=(--count "$backend" --checkpoint "${CHECKPOINT:?}" --corpus "${WORKLOAD_CORPUS:?}"
          --out "$RESULT_DIR/n$backend")
    args+=(--cohort "${SCHEDULER_COHORT:-frozen90}" --seed "${SCHEDULER_SEED:-20261203}")
  elif [[ $entry == tools.mixedq_timedb_profile ]]; then
    read -r source_digest _ < <(sha256sum "$RESULT_DIR/code.sha256")
    args=("$backend" --checkpoint "${CHECKPOINT:?}" --checkout "${SGLANG_CHECKOUT:?}"
          --out "$RESULT_DIR/profile" --project-sources "$source_digest"
          --suite "${TIMEDB_SUITE:-smoke}" --seed "${TIMEDB_SEED:-20261203}"
          --case-limit "${TIMEDB_CASE_LIMIT:-100}" --prompt-length "${TIMEDB_PROMPT_LENGTH:-32}"
          --warmup "${TIMEDB_WARMUP:-3}" --repeats "${TIMEDB_REPEATS:-10}")
    if [[ -n ${TIMEDB_INPUT_MANIFEST:-} ]]; then args+=(--input-manifest "$TIMEDB_INPUT_MANIFEST"); fi
    if [[ -n ${TIMEDB_SHAPE_MANIFEST:-} ]]; then args+=(--shape-manifest "$TIMEDB_SHAPE_MANIFEST"); fi
    if [[ ${TIMEDB_DETAIL:-0} == 1 ]]; then args+=(--profile-detail); fi
    if [[ ${TIMEDB_NSYS:-0} == 1 ]]; then args+=(--nsys-capture); fi
    if [[ -n ${TIMEDB_LOGIT_WORKSPACE_ROWS:-} ]]; then args+=(--logit-workspace-rows "$TIMEDB_LOGIT_WORKSPACE_ROWS"); fi
    if [[ -n ${TIMEDB_CONDITIONING_WORKSPACE_ROWS:-} ]]; then
      args+=(--conditioning-workspace-rows "$TIMEDB_CONDITIONING_WORKSPACE_ROWS")
    fi
    if [[ -n ${TIMEDB_SNAPSHOT_STORAGE:-} ]]; then args+=(--snapshot-storage "$TIMEDB_SNAPSHOT_STORAGE"); fi
    if [[ -n ${TIMEDB_CONDITIONING_CHUNK_ROWS:-} ]]; then args+=(--conditioning-chunk-rows "$TIMEDB_CONDITIONING_CHUNK_ROWS"); fi
    if [[ -n ${TIMEDB_PER_BATCH_CASE_LIMIT:-} ]]; then args+=(--per-batch-case-limit "$TIMEDB_PER_BATCH_CASE_LIMIT"); fi
    if [[ -n ${TIMEDB_PRIOR_PROFILE:-} ]]; then args+=(--prior-profile "$TIMEDB_PRIOR_PROFILE"); fi
    if [[ ${TIMEDB_DENSE:-0} == 1 ]]; then args+=(--dense); fi
    if [[ ${TIMEDB_SETTLE_GEMMA_HEAD:-0} == 1 ]]; then args+=(--settle-gemma-head); fi
    if [[ ${TIMEDB_REUSE_COHORT:-0} == 1 ]]; then args+=(--reuse-cohort); fi
    if [[ ${TIMEDB_SDAR_FIRST_OPEN:-0} == 1 ]]; then args+=(--sdar-first-open); fi
    if [[ ${TIMEDB_SDAR_STAGGERED_OPEN:-0} == 1 ]]; then args+=(--sdar-staggered-open); fi
    if [[ -n ${TIMEDB_PROFILE_ROW_LIMIT:-} ]]; then args+=(--profile-row-limit "$TIMEDB_PROFILE_ROW_LIMIT"); fi
    if [[ -n ${TIMEDB_HIGH_LOAD_ABORT_MS:-} ]]; then args+=(--high-load-abort-ms "$TIMEDB_HIGH_LOAD_ABORT_MS"); fi
    if [[ -n ${TIMEDB_PREPARE_BATCH:-} ]]; then args+=(--prepare-batch "$TIMEDB_PREPARE_BATCH"); fi
    if [[ -n ${TIMEDB_REQUEST_COUNTS:-} ]]; then
      read -r -a request_counts <<< "$TIMEDB_REQUEST_COUNTS"
      args+=(--requests "${request_counts[@]}")
    fi
  elif [[ $entry == tools.mixedq_gemma_wave_replay ]]; then
    [[ "$backend" == waves ]]
    args=(--checkpoint "${CHECKPOINT:?}" --checkout "${SGLANG_CHECKOUT:?}"
          --corpus "${WORKLOAD_CORPUS:?}" --waves "${GEMMA_REPLAY_WAVES:-32}" --cohorts "${GEMMA_REPLAY_COHORTS:-2}"
          --out "$RESULT_DIR/$backend.jsonl")
    if [[ ${GEMMA_REPLAY_BALANCED_ORDER:-0} == 1 ]]; then args+=(--balanced-order); fi
    if [[ ${GEMMA_REPLAY_BOTH_ORDERS:-0} == 1 ]]; then args+=(--both-orders); fi
    if [[ -n ${GEMMA_REPLAY_MEASURE_EVERY:-} ]]; then args+=(--measure-every "$GEMMA_REPLAY_MEASURE_EVERY"); fi
  elif [[ $entry == tools.mixedq_gemma_decision_audit ]]; then
    [[ "$backend" == decision ]]
    read -r -a counts <<< "${DECISION_AUDIT_COUNTS:-4 8}"
    args=(--checkpoint "${CHECKPOINT:?}" --checkout "${SGLANG_CHECKOUT:?}"
          --corpus "${WORKLOAD_CORPUS:?}" --counts "${counts[@]}" --waves "${DECISION_AUDIT_WAVES:-16}"
          --out "$RESULT_DIR/$backend.json")
  elif [[ $entry == tools.mixedq_llada_sampler_probe ]]; then
    [[ "$backend" == sample ]]
    args=(--checkpoint "${CHECKPOINT:?}" --out "$RESULT_DIR/$backend.json")
  elif [[ $entry == tools.mixedq_llada_decision_audit ]]; then
    args=("$backend" --checkpoint "${CHECKPOINT:?}" --out "$RESULT_DIR/$backend.json")
    case "$backend" in
      capture)
        read -r -a counts <<< "${DECISION_AUDIT_COUNTS:-128 416}"
        args+=(--sglang-checkout "${SGLANG_CHECKOUT:?}" --corpus "${WORKLOAD_CORPUS:?}"
              --counts "${counts[@]}" --waves "${DECISION_AUDIT_WAVES:-2}");;
      compare) args+=(--capture "${DECISION_AUDIT_CAPTURE:-$RESULT_DIR/capture.json}");;
      prefill-width)
        args+=(--sglang-checkout "${SGLANG_CHECKOUT:?}" --corpus "${WORKLOAD_CORPUS:?}"
               --window "${DECISION_AUDIT_WINDOW:?}");;
      *) exit 2;;
    esac
  elif [[ $entry == tools.mixedq_llada_hf_reference ]]; then
    case "$backend" in
      hf) args=(hf --checkpoint "${CHECKPOINT:?}" --out "$RESULT_DIR/hf.pt");;
      generate) args=(generate --checkpoint "${CHECKPOINT:?}" --out "$RESULT_DIR/generate.json");;
      five) args=(five --checkpoint "${CHECKPOINT:?}" --out "$RESULT_DIR/five.json");;
      native)
        args=(sglang --checkpoint "${CHECKPOINT:?}" --sglang-checkout "${SGLANG_CHECKOUT:?}"
              --backend "$backend" --out "$RESULT_DIR/$backend.pt");;
      *) exit 2;;
    esac
  elif [[ $entry == tools.mixedq_llada_runner ]]; then
    args=(--checkpoint "${CHECKPOINT:?}" --sglang-checkout "${SGLANG_CHECKOUT:?}")
    if [[ $backend == paired || $backend == paired-speed ]]; then
      args+=(--benchmark --timings "$RESULT_DIR/$backend.json")
      if [[ $backend == paired-speed ]]; then args+=(--speed-first); fi
    else
      args+=(--backend "$backend")
    fi
  fi
  profiler=()
  if [[ $entry == tools.mixedq_timedb_profile && ${TIMEDB_NSYS:-0} == 1 ]]; then
    profiler=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx,osrt --cuda-memory-usage=true
              --capture-range=cudaProfilerApi --capture-range-end=stop -o "$RESULT_DIR/$backend")
  fi
  if [[ $entry == integrations.sglang.gemma_runner_probe && $backend == cohort-profile ]]; then
    profiler=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx
              --capture-range=cudaProfilerApi --capture-range-end=stop
              -o "$RESULT_DIR/$backend")
  fi
  if [[ $entry == tools.mixedq_decoder_grid && ${DECODER_NVTX_FORWARD:-} == 1 ]]; then
    profiler=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx,osrt
              --capture-range=cudaProfilerApi --capture-range-end=stop
              -o "$RESULT_DIR/forward")
  fi
  if [[ $entry == tools.mixedq_scheduler32 && ${SCHEDULER_NSYS_WAVES:-0} != 0 ]]; then
    if [[ ${SCHEDULER_GPU_TRACE_BACKEND:-nsys} == torch ]]; then
      export SCHEDULER_TORCH_TRACE="$RESULT_DIR/scheduler.chrome.json"
    else
      profiler=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx,osrt
                --capture-range=cudaProfilerApi --capture-range-end=stop
                -o "$RESULT_DIR/scheduler")
    fi
  fi
  if timeout --kill-after=10s "${BACKEND_TIMEOUT:-180}s" "${profiler[@]}" "$MIXEDQ_PY" -m "$entry" \
      "${args[@]}" >"$RESULT_DIR/$backend.log" 2>&1; then
    printf '%s ok\n' "$backend"
  else
    rc=$?
    printf '%s failed rc=%s\n' "$backend" "$rc"
    failed=1
  fi
done
exit "$failed"
