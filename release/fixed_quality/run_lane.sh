#!/usr/bin/env bash
# n164 only; the registered per-card holder wrappers own GPU handoff and restore.
set -euo pipefail
umask 077
root=${1:?staging directory}
model=${2:?llada or sdar}
gpu=${3:?physical 0 or 4}
[[ "$root" = /* && "$model" =~ ^(llada|sdar)$ && "$gpu" =~ ^(0|4)$ ]]
shift 3
datasets=(gsm8k humaneval mbpp ifeval)
if (($#)); then
    [[ "$1" == --datasets && $# -ge 2 ]]
    shift
    datasets=("$@")
    for ds in "${datasets[@]}"; do
        [[ "$ds" =~ ^(gsm8k|humaneval|mbpp|ifeval)$ ]]
    done
fi
runtime=$(dirname "$root")
sdar_root=$(dirname "$runtime")
common=$runtime/mixedq-srt-1201
deps=/data1/project_data/gx-loopep-20261119/fastenv
py=$common/venv/bin/python
export PATH="$common/venv/bin:$deps/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SDAR_ROOT="$sdar_root" SDAR_RUNTIME="$common" SDAR_PAIRED_FIFO_KV_POOL=1
export SGLANG_FLASHINFER_WORKSPACE_SIZE=$((2 << 30))
export LLADA_GSM_MIXEDQ_CODE_ROOT="$runtime/realbench-llada-mbpp-sealed-XH6BAY4x/edge-r2"
export LLADA_GSM_FIFO_KV_POOL=1
export PYTHONPATH="$deps/lib/python3.12/site-packages"
manifest_dir=$runtime/other-eval-sdar-LIk9JJFs/manifests
archive=$root/control/release/fixed_quality

run_cell() {
    local dataset=$1 arm=$2 dest workload
    dest=$root/runs/$model/$dataset/$arm
    workload=$manifest_dir/$dataset.json
    if [[ "$dataset" == gsm8k ]]; then
        workload=$runtime/gsm8k-release-inputs-20261207-kf356bf1/manifest.json
    fi
    mkdir -p "$(dirname "$dest")"
    if [[ -s "$dest.verified.json" ]]; then
        "$py" "$archive/verify_cell.py" "$model" "$arm" "$workload" "$dest"
        return
    fi
    if [[ -e "$dest" ]]; then
        echo "Preserving unfinished cell $dest; inspect it before resuming" >&2
        return 1
    fi
    printf '%s starting %s/%s/%s GPU%s\n' "$(date -Is)" "$model" "$dataset" "$arm" "$gpu"
    if [[ "$model" == sdar ]]; then
        GSM_WORKLOAD="$workload" BDLM_FIXED_Q_ARM="$arm" bash \
            "$root/sdar/release/sdar_gsm/run_lane.sh" mixedq "$gpu" "$dest" 64 \
            >"$dest.launch.log" 2>&1
    else
        BDLM_FIXED_Q_ARM="$arm" bash "$root/llada/release/llada_gsm/run.sh" \
            --arm mixedq --gpu "$gpu" --batch 64 --workload "$workload" \
            --checkpoint /data0/ysy/models/LLaDA2.1-mini --output "$dest" \
            >"$dest.launch.log" 2>&1
    fi
    "$py" "$archive/verify_cell.py" "$model" "$arm" "$workload" "$dest"
    printf '%s verified %s/%s/%s\n' "$(date -Is)" "$model" "$dataset" "$arm"
}

# Exercise the joint path, then its pure-B control before scheduling the remainder.
for ds in "${datasets[@]}"; do
    if [[ "$ds" == humaneval ]]; then
        run_cell humaneval q32-2b
        run_cell humaneval q32
        break
    fi
done
for ds in "${datasets[@]}"; do
    for arm in q4 q8 q16 q32 q32-2b; do
        if [[ "$ds" == humaneval && "$arm" == q32* ]]; then continue; fi
        run_cell "$ds" "$arm"
    done
done
