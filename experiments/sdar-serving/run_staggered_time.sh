#!/usr/bin/env bash
# GPU ROOT RUNTIME OUTPUT; run after the same device's baseline handoff.
set -euo pipefail
gpu=${1:?}; root=${2:?}; d=${3:?}; out=${4:?}
[[ $gpu =~ ^(0|4)$ && $out == /* && ! -e $out ]]
if [[ -n ${SDAR_AFTER_HANDOFF:-} ]]; then
    python3 - "$SDAR_AFTER_HANDOFF" "$gpu" <<'PY'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1])
deadline = time.monotonic() + 86400
while time.monotonic() < deadline:
    if p.exists():
        j = json.loads(p.read_bytes())
        if "ok" in j:
            assert j["gpu"] == int(sys.argv[2]) and j["holder_restored"]
            if not j["ok"]:
                text = (p.parent/"run.log").read_text(errors="replace").lower()
                assert "cuda out of memory" in text or "torch.outofmemoryerror" in text
            break
    time.sleep(5)
else:
    raise SystemExit("baseline did not finalize")
PY
fi
cd "$(dirname "$0")/../.."
export GPU="$gpu" RESULT_DIR="$out" MIXEDQ_PY="$d/venv/bin/python"
export CHECKPOINT="$root/models/SDAR-8B-Chat-b32" SGLANG_CHECKOUT="$d/sglang-llada-prefill-kv-1204-v1"
export SDAR_PLUGIN_ROOT="$d/sdar-mixedq-model-v2" SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
export SDAR_UPSTREAM_MODEL="$d/sglang-upstream-native-059-v1/site/sglang/srt/models/sdar.py"
export TIMEDB_INPUT_MANIFEST="$d/sdar-timedb-reg1207/inputs-v1/input_manifest.jsonl"
export CUDA_HOME=/usr/local/cuda TIMEDB_SUITE=spread MIXEDQ_ENTRY=tools.mixedq_timedb_profile
export TIMEDB_SDAR_FIRST_OPEN=1 TIMEDB_SDAR_STAGGERED_OPEN=1 TIMEDB_REQUEST_COUNTS="16 256"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TIMEDB_PER_BATCH_CASE_LIMIT=200 BACKEND_TIMEOUT=21600
export PATH="$d/venv/bin:$CUDA_HOME/bin:/data1/project_data/gx-loopep-20261119/fastenv/bin:$PATH"
export PYTHONPATH="$PWD:$SDAR_PLUGIN_ROOT:$SGLANG_CHECKOUT/python:/data1/project_data/gx-loopep-20261119/fastenv/lib/python3.12/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec bash tools/mixedq_h800_screen.sh sdar
