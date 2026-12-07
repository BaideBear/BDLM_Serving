#!/usr/bin/env bash
# Run successive native/uniform SDAR shards using the guarded n164 environment.
set -euo pipefail
: "${SDAR_ATLAS_SOURCE:?set the staged source directory}"
: "${SDAR_RUNTIME:?set the qualified SGLang runtime directory}"
: "${SDAR_ROOT:?set the experiment root}"
first=${1:?first index}; last=${2:?last index}; width=${3:?shard size}; gpu=${4:?physical GPU}
for n in "$first" "$last" "$width" "$gpu"; do [[ $n =~ ^(0|[1-9][0-9]*)$ ]]; done
(( first <= last && last < 180 && width > 0 ))
[[ $gpu == 0 || $gpu == 4 ]]
cd "$SDAR_ATLAS_SOURCE"
D=$SDAR_RUNTIME
export CUDA_HOME=/usr/local/cuda
export PATH="$D/venv/bin:$CUDA_HOME/bin:/data1/project_data/gx-loopep-20261119/fastenv/bin:$PATH"
export PYTHONPATH="$PWD:$D/sdar-mixedq-model-v2:$D/sglang-llada-prefill-kv-1204-v1/python:/data1/project_data/gx-loopep-20261119/fastenv/lib/python3.12/site-packages"
export SGLANG_EXTERNAL_MODEL_PACKAGE=mixedq_sdar_models
unset CXX LD_LIBRARY_PATH
holder_python=/data1/project_data/gx-megrez-20261122/dbo-v0112/venv/bin/python
for (( i=first; i<=last; i+=width )); do
    end=$((i+width-1)); if (( end>last )); then end=$last; fi
    printf -v shard 'sdar-sglang-atlas-native-uniform-%03d-%03d-gpu%d' "$i" "$end" "$gpu"
    run="$D/$shard"
    # Never overwrite or automatically retry a partial run.
    if [[ ! -e $run ]]; then
        mapfile -t indices < <(seq "$i" "$end")
        "$holder_python" -B -u -m experiments.sdar-serving.gpu_handoff sglang-atlas \
          --gpu "$gpu" --python "$D/venv/bin/python" --run-dir "$run" --timeout 7200 --execute -- \
          --original "$SDAR_ROOT/runtime/t2t-native-1125/prefix90/samples.json" \
          --extension "$SDAR_ROOT/runtime/response-extension-20261201/samples.json" \
          --checkpoint "$SDAR_ROOT/models/SDAR-8B-Chat-b32" --checkout "$D/sglang-llada-prefill-kv-1204-v1" \
          --indices "${indices[@]}" --paths native uniform
    fi
    "$D/venv/bin/python" - "$run" "$i" "$end" "$gpu" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
lo, hi, gpu = map(int, sys.argv[2:])
h = json.loads((root/"handoff.json").read_text())
m = json.loads((root/"atlas/manifest.json").read_text())
expected = [[i, p] for i in range(lo, hi+1) for p in ("native", "uniform")]
if not (h["gpu"] == gpu and h["ok"] and h["exit_code"] == 0 and h["holder_restored"]
        and not h["restoration_required"] and m["gpu_executed"] and m["status"] == "complete"
        and sorted(m["completed_trajectories"]) == expected):
    sys.exit(f"unqualified shard: {root}")
print(f"completed {root.name}: {len(expected)} trajectories", flush=True)
PY
done
