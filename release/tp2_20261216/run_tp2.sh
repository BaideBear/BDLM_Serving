#!/usr/bin/env bash
# One TP2 configuration on the n164 NVLink pair (physical GPUs 0 and 4).
#
#   run_tp2.sh MODEL ARM BATCH OUTDIR
#     MODEL  sdar8b | sdar30b | llada20 | llada21
#     ARM    mixedq | native
#
# Both holders are released and restored by one transaction (experiments/sdar-serving/tp2_handoff.py),
# so the gap between holding and using the cards is a single stop/start pair. The workload inherits
# CUDA_VISIBLE_DEVICES=UUID0,UUID4 and MIXEDQ_TP_DEVICES. TP2_SMOKE=1 shortens the queues.
#
# The dependency stack is runtime/mixedq-srt-1201/deps-1216 (torch 2.9.1+cu128, flashinfer 0.5.3,
# sgl-kernel 0.3.19, transformers 4.57.1), the same pinned set the deleted fastenv provided.
set -euo pipefail
umask 077
model=${1:?model} arm=${2:?arm} batch=${3:?batch} out=${4:?fresh absolute output directory}
[[ "$out" == /* && ! -e "$out" && "$batch" =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
code=$(cd "$(dirname "$0")/../.." && pwd)
cluster=/data1/project_data/gx-erqw-20261123
runtime=$cluster/runtime/mixedq-srt-1201
checkout=${TP2_SGLANG_CHECKOUT:-$runtime/sglang-llada-prefill-kv-1204-v1}
deps=$runtime/deps-1216/site-packages
deps_path="$deps:$deps/nvidia_cutlass_dsl/python_packages"
native=$runtime/sglang-upstream-native-059-v1
holder=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
manifest=${TP2_MANIFEST:-$cluster/runtime/sharegpt-serving-v1/input/manifest.json}
export CUDA_HOME=/usr/local/cuda
# deps-1216/ninja is the build tool the flashinfer JIT invokes; the stack has no scripts dir.
export PATH="$runtime/venv/bin:$CUDA_HOME/bin:$runtime/deps-1216:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SGLANG_FLASHINFER_WORKSPACE_SIZE="${TP2_WORKSPACE:-2147483648}"
# Piecewise MLP graphs win when the dynamic Q rows are small.  At BS64 and
# above the padded graph buckets are compute-bound and regress throughput, so
# the registered main sweep enables them only through BS8 for the MoE models.
# The dense SDAR-8B profile measured no gain and remains eager.
if (( batch <= 8 )) && [[ "$model" != sdar8b ]]; then
    export SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q="${SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q:-256}"
else
    export SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q="${SCHEDULER_MIXEDQ_MLP_GRAPH_MAX_Q:-0}"
fi
timeout_s=${TP2_TIMEOUT:-14400}
cd "$code"
sha256sum --check --quiet compiled-cpu/checksums.sha256
unset SGLANG_EXTERNAL_MODEL_PACKAGE MIXEDQ_TP_SIZE MIXEDQ_MEASUREMENT_COUNT BDLM_QUALITY_SPEED_QUEUE
unset BDLM_FIXED_Q_ARM LLADA_RELEASE_FIXED_ARM LLADA_RELEASE_PROFILE LLADA20_TPF_INPUTS
unset LLADA_MIXEDQ_MASK_THRESHOLD LLADA_MIXEDQ_EDIT_THRESHOLD
unset SDAR_EXPERIMENT_SOFT_Q_TARGET LLADA_EXPERIMENT_SOFT_Q_TARGET SDAR_MEM_FRACTION_STATIC
unset SDAR_ALLOW_CAPACITY_OVERFLOW SDAR_BS256_KV_POOL SDAR_CALIBRATED_TIME SDAR_CALIBRATED_GAINS
export MIXEDQ_TP_DEVICES="GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb,GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"
uuid0=${MIXEDQ_TP_DEVICES%%,*}

case "$model" in
    sdar8b) checkpoint=$cluster/models/SDAR-8B-Chat-b32 ;;
    sdar30b) checkpoint=$cluster/models/SDAR-30B-A3B-Chat-b32 ;;
    llada20) checkpoint=${LLADA_CHECKPOINT:-/data0/gx/models/LLaDA2.0-mini} ;;
    llada21) checkpoint=${LLADA_CHECKPOINT:-/data1/model/LLaDA2.1-mini} ;;
    *) exit 2 ;;
esac
[[ -r "$checkpoint/config.json" ]]

# Main-table queues: 256 measured requests up to BS8 and 1,024 from BS16, generation cap 512.
if [[ "${TP2_SMOKE:-0}" == 1 ]]; then
    measured=$(( batch < 16 ? 4 * batch : 2 * batch ))
    warmup_mixedq=$(( batch < 16 ? batch : 2 * batch ))
    warmup_native=$(( batch < 16 ? 2 * batch : 2 * batch ))
else
    if (( batch < 16 )); then measured=256; else measured=1024; fi
    if (( batch <= 64 )); then warmup_mixedq=$(( 4 * batch )); else warmup_mixedq=256; fi
    if (( batch < 16 )); then warmup_native=64; elif (( batch <= 128 )); then warmup_native=256; else warmup_native=512; fi
fi
# LLaDA Mixed-Q reads the measured count from its own entry; the SDAR and native LLaDA
# queues take it from MIXEDQ_MEASUREMENT_COUNT below BS16.
if (( batch < 16 )) || [[ "${TP2_SMOKE:-0}" == 1 && $model == sdar* ]]; then
    export MIXEDQ_MEASUREMENT_COUNT=$measured
elif [[ "${TP2_SMOKE:-0}" == 1 ]]; then
    export MIXEDQ_MEASUREMENT_COUNT=$measured
fi

case "$model:$arm" in
    sdar*:mixedq)
        package=$runtime/sdar-mixedq-model-v3
        export PYTHONPATH="$code:$(dirname "$manifest"):$package:$checkout/python:$deps_path"
        export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models MIXEDQ_TP_SIZE=2
        export SDAR_ROOT="$cluster" SDAR_RUNTIME="$runtime" SDAR_MIXEDQ_SOURCE="$code"
        export SDAR_SINGLE_BLOCK=1 SDAR_RIGHT_KV_REFRESH=0 BDLM_KV_READ_POLICY=clean SDAR_PAIRED_FIFO_KV_POOL=1
        export SDAR_HEADROOM_PERCENT=0 SDAR_GC_OFF=1 SDAR_FAST_VALIDATE=1 SDAR_LAZY_QUOTE=1 SDAR_PLAN_DP=0
        export SCHEDULER_SDAR_FAST=1 SCHEDULER_SDAR_BATCH_SAMPLE=1
        export SDAR_COMPACT_PREFIX_FA2=1 SDAR_PACKED_DECODER_CHECK=1 SCHEDULER_RECORD_Q64_COUNTS=1
        # build_queue validates alternate BS>=16 warmups only when the override
        # is present in the environment (4*BS through BS64, 256 above).
        export MIXEDQ_WARMUP_COUNT=$warmup_mixedq
        # The archived SDAR main curve is open: the soft row cap sits at the physical limit.
        export SDAR_EXPERIMENT_SOFT_Q_TARGET="${SDAR_ROW_TARGET:-8192}"
        : "${SDAR_TIMING:?}" "${SDAR_TIMING_SHA256:?}" "${SDAR_GAINS:?}" "${SDAR_GAINS_SHA256:?}" "${SDAR_ATLAS_SHA256:?}"
        export SDAR_TIMING SDAR_TIMING_SHA256 SDAR_GAINS SDAR_GAINS_SHA256 SDAR_ATLAS_SHA256
        child=$runtime/venv/bin/python
        args=(-B -u -m release.sdar_gsm.cli --mode run --arm mixedq --tensor-parallel-size 2 --allow-gpu
              --gpu 0 --output "$out/sdar-gsm" --workload "$manifest" --checkpoint "$checkpoint"
              --checkout "$checkout" --batch "$batch" --cap 512 --headroom-percent 0
              --paired-fifo-kv-pool --warmup-count "$warmup_mixedq" --gpu-memory-gb 80
              --mem-fraction-static "${TP2_MEM_FRACTION:-0.80}"
              --timing "$SDAR_TIMING" --timing-sha256 "$SDAR_TIMING_SHA256"
              --gains "$SDAR_GAINS" --gains-sha256 "$SDAR_GAINS_SHA256" --atlas-sha256 "$SDAR_ATLAS_SHA256")
        ;;
    sdar*:native)
        export PYTHONPATH="$code:$(dirname "$manifest"):$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$deps_path"
        export SDAR_ROOT="$cluster" SDAR_RUNTIME="$runtime" SDAR_NATIVE_SOURCE="$code"
        export BDLM_KV_READ_POLICY=clean SDAR_PAIRED_FIFO_KV_POOL=1
        # The native runner pins 256 by default and accepts 512 at BS256 only
        # when the override is present in the environment as well as the CLI.
        export MIXEDQ_WARMUP_COUNT=$warmup_native
        # Rank 0 of the engine records decode CUDA events around every physical forward.
        export SDAR_NATIVE_STAGE_LEDGER="$out/sdar-gsm/native-stage-ledger.jsonl"
        if [[ -x $native/gcc10/usr/bin/g++-10 ]]; then
            export CXX="$native/gcc10/usr/bin/g++-10" CC="$native/gcc10/usr/bin/gcc-10"
            export NVCC_CCBIN="$CXX"
        fi
        child=$native/bootstrap/bin/python
        args=(-B -u -m release.sdar_gsm.cli --mode run --arm native --tensor-parallel-size 2 --allow-gpu
              --gpu 0 --output "$out/sdar-gsm" --workload "$manifest" --checkpoint "$checkpoint"
              --sglang-root "$native/site/sglang" --batch "$batch" --cap 512
              --warmup-count "$warmup_native" --gpu-memory-gb 80
              --mem-fraction-static "${TP2_MEM_FRACTION:-0.80}" --paired-fifo-kv-pool)
        ;;
    llada21:mixedq|llada20:mixedq)
        export PYTHONPATH="$code:$checkout/python:$deps_path"
        export MIXEDQ_TP_SIZE=2
        export MIXEDQ_WARMUP_COUNT=$warmup_mixedq
        # The closing table was measured on TP1 and has no TP2 counterpart.
        # The paired MoE config is retained by default, as in the passed BS64 smoke.
        export LLADA_TP2_SKIP_MOE_CONFIG="${LLADA_TP2_SKIP_MOE_CONFIG:-0}"
        export LLADA_TP2_SKIP_CLOSING="${LLADA_TP2_SKIP_CLOSING:-1}"
        # Main-table LLaDA 2.1: decode 0.85 / T2T 0.50, 0% time margin, soft Q cap off.
        export LLADA_MIXEDQ_MASK_THRESHOLD="${LLADA_THRESHOLD:-0.85}" BDLM_2B_HEAD_MASK_GATE="${LLADA_HEAD_GATE:-0}"
        export BDLM_ABLATION_HEADROOM_PERCENT=0 LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP=1 SCHEDULER_RECORD_Q64_COUNTS=1
        export SCHEDULER_PRICE_TIME_HEADROOM=1.00
        if [[ "$model" == llada20 ]]; then
            export LLADA_PROFILE=llada20
            export LLADA_TPF_INPUTS="${LLADA_TPF_INPUTS:-/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/llada-threshold-sweep-20261212.8VvvgL/llada20/atlas180}"
        fi
        export SCHEDULER_NATIVE_KV_LEDGER=1 SCHEDULER_SPLIT_PRIVATE_READ_PREFIX=1 SCHEDULER_BOUNDED_PREFIX_SCAN=1
        export SCHEDULER_PREFIX_ALIAS_INDEX=1 SCHEDULER_TYPED_KV_PREFIX=1 SCHEDULER_NATIVE_PAID_SPAN=1
        export SCHEDULER_SET_ACTIVE_VISIBILITY=1 SCHEDULER_PARTITIONED_PAID_KEYS=1
        export SCHEDULER_HOST_SCORE_ONLY_SETTLEMENT=1 SCHEDULER_PACKED_DECODER_READBACK=1
        export SCHEDULER_HOST_FA2_METADATA="${SCHEDULER_HOST_FA2_METADATA:-1}"
        export BACKEND_TIMEOUT=14400
        export SCHEDULER_NATIVE_PRICE_LIB="$code/compiled-cpu/libmixedq_price.so"
        export SCHEDULER_QUOTE_EXTENSION="$code/compiled-cpu/_mixedq_quote_state.so"
        child=$runtime/venv/bin/python
        args=(-u -m release.quality_recovery_20261211.llada --manifest "$manifest" --checkpoint "$checkpoint"
              --sglang-checkout "$checkout" --output "$out/fifo" --gpu "$uuid0" --batch "$batch"
              --price-library "$SCHEDULER_NATIVE_PRICE_LIB" --quote-extension "$SCHEDULER_QUOTE_EXTENSION")
        if [[ -n "${LLADA_PROFILE:-}" ]]; then
            : "${LLADA_TPF_INPUTS:?LLADA_TPF_INPUTS is required with LLADA_PROFILE}"
            args+=(--llada-profile "$LLADA_PROFILE" --tpf-inputs "$LLADA_TPF_INPUTS")
        fi
        ;;
    llada21:native|llada20:native)
        export PYTHONPATH="$code:$native/site:$native/site/nvidia_cutlass_dsl/dsl_packages:$deps_path"
        export LLADA_GSM_REQUIRE_PHASE_GATE=1
        # The LLaDA native queue warms up with max(256, 2*BS) requests; the main table used
        # 64 below BS16, which the queue builder takes from this variable.
        if (( batch < 16 )); then export MIXEDQ_WARMUP_COUNT=$warmup_native; fi
        child=$native/bootstrap/bin/python
        args=(-B -u -m release.llada_gsm.cli --mode run --arm native --tensor-parallel-size 2 --allow-gpu
              --gpu 0 --gpu-uuid "$uuid0" --workload "$manifest" --checkpoint "$checkpoint"
              --batch "$batch" --output "$out/native-gsm"
              --mem-fraction-static "${TP2_LLADA_NATIVE_MEM_FRACTION:-0.85}")
        ;;
    *) echo "unknown model/arm $model/$arm" >&2; exit 2 ;;
esac

printf '%s START tp2 %s %s BS%s out=%s measured=%s\n' "$(date -Is)" "$model" "$arm" "$batch" "$out" "$measured"
rc=0
if [[ "${TP2_IN_HANDOFF:-0}" == 1 ]]; then
    timeout --signal=TERM "${TP2_RUN_TIMEOUT:-$timeout_s}" \
        "$child" "${args[@]}" >"$out.launch.log" 2>&1 || rc=$?
else
    "$runtime/venv/bin/python" -m release.phase_gate measure -- \
        "$holder" -B -u -m experiments.sdar-serving.tp2_handoff \
        --python "$child" --run-dir "$out/holder" --timeout "$timeout_s" --execute -- "${args[@]}" \
        >"$out.launch.log" 2>&1 || rc=$?
fi
if [[ "$rc" -eq 0 && "$arm" == mixedq ]]; then
    "$runtime/venv/bin/python" - "$out" "$model" <<'PY' >> "$out.launch.log" 2>&1
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
model = sys.argv[2]
if model.startswith("sdar"):
    receipt = json.loads((out / "sdar-gsm" / "receipt.json").read_text())
    if receipt.get("headroom_percent") != 0:
        raise SystemExit(f"SDAR time headroom is {receipt.get('headroom_percent')!r}, expected 0")
else:
    summaries = sorted((out / "fifo").rglob("summary.json"))
    if not summaries:
        raise SystemExit("LLaDA Mixed-Q run produced no summary.json")
    checked = 0
    for path in summaries:
        summary_payload = json.loads(path.read_text())
        if "time_headroom" not in summary_payload:
            continue
        checked += 1
        headroom = summary_payload["time_headroom"]
        if headroom != 1.0:
            raise SystemExit(
                f"LLaDA time headroom is {headroom!r} in {path}, expected 1.0 (0%)"
            )
    if checked == 0:
        raise SystemExit("LLaDA Mixed-Q summaries lack time_headroom")
PY
    audit_rc=$?
    if [[ "$audit_rc" -ne 0 ]]; then
        echo "$(date -Is) zero-headroom audit failed" >> "$out.launch.log"
        rc=$audit_rc
    fi
fi
printf '%s\n' "$rc" >"$out.exit"
printf '%s END   tp2 %s %s BS%s rc=%s\n' "$(date -Is)" "$model" "$arm" "$batch" "$rc"
exit "$rc"
