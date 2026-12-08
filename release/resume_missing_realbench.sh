#!/usr/bin/env bash
# Run the confirmed-capacity gaps after this card's SDAR profiling lease.
set -euo pipefail
umask 077
gpu=${1:?0 or 4}
out=${2:?staging directory}
handoff=${3:?previous profiling handoff receipt}
[[ $gpu == 0 || $gpu == 4 ]]
runtime_root=$(dirname "$out")
export SDAR_ROOT="$(dirname "$runtime_root")"
export SDAR_RUNTIME="$runtime_root/mixedq-srt-1201"
deps=/data1/project_data/gx-loopep-20261119/fastenv
export PATH="$SDAR_RUNTIME/venv/bin:$deps/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SDAR_PAIRED_FIFO_KV_POOL=1
export SGLANG_FLASHINFER_WORKSPACE_SIZE=$((2 << 30))
manifests="$runtime_root/other-eval-sdar-LIk9JJFs/manifests"

python -B - "$handoff" "$gpu" <<'PY'
import json
from pathlib import Path
import sys
import time

receipt = Path(sys.argv[1])
ends = time.monotonic() + 2000
while time.monotonic() < ends:
    row = json.loads(receipt.read_text())
    if row.get("gpu") != int(sys.argv[2]):
        raise SystemExit("previous handoff used a different card")
    if row.get("holder_restored") and row.get("ok") is True and row.get("exit_code") == 0:
        break
    if row.get("ok") is False:
        raise SystemExit("previous profiling handoff failed; do not take over the card")
    time.sleep(15)
else:
    raise SystemExit("previous profiling handoff has not completed")
PY

sdar() {
    local task=$1 arm=$2 bs=$3
    local dest="$out/$task-$arm-bs$bs"
    if GSM_WORKLOAD="$manifests/$task.json" bash \
        "$out/sdar-code/release/sdar_gsm/run_lane.sh" "$arm" "$gpu" "$dest" "$bs" \
        >"$dest.log" 2>&1; then
        printf '%s complete under GPU %s\n' "$dest" "$gpu"
    else
        printf '%s failed; original diagnostic retained\n' "$dest" >&2
        python -B - "$dest/bs$bs/handoff.json" <<'PY'
import json
from pathlib import Path
import sys

if json.loads(Path(sys.argv[1]).read_text()).get("holder_restored") is not True:
    raise SystemExit("GPU holder restoration was not verified")
PY
    fi
}

if [[ $gpu == 0 ]]; then
    sdar ifeval mixedq 64
    sdar mbpp native 128
    sdar ifeval mixedq 256
else
    sdar mbpp mixedq 128
    sdar ifeval mixedq 128
    export LLADA_GSM_MIXEDQ_CODE_ROOT="$runtime_root/gsm8k-sdar-sealed-LilkHfAL/llada-edge-r2"
    export LLADA_GSM_FIFO_KV_POOL=1
    export PYTHONPATH="$deps/lib/python3.12/site-packages"
    bash "$out/llada-code/release/llada_gsm/run.sh" --arm mixedq --gpu "$gpu" --batch 256 \
        --workload "$manifests/mbpp.json" --checkpoint /data0/ysy/models/LLaDA2.1-mini \
        --output "$out/llada-mbpp-mixedq-bs256" >"$out/llada-mbpp-mixedq-bs256.log" 2>&1
fi
