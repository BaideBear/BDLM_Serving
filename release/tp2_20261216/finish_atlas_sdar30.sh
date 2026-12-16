#!/usr/bin/env bash
# Seal a complete SDAR-30B TP2 atlas into an attribution receipt, export the
# estimator input and materialise the M2T gain table.
set -euo pipefail
S=${1:?tp2 stage directory}
shift
code=$(cd "$(dirname "$0")/../.." && pwd)
R=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
PY=$R/venv/bin/python
export PYTHONPATH="$code:$R/sglang-llada-prefill-kv-1204-v1/python:$R/deps-1216/site-packages:$R/deps-1216/site-packages/nvidia_cutlass_dsl/python_packages"
cd "$code"
if (($#)); then
    SHARDS=("$@")
else
    SHARDS=("$S/atlas/sdar30b-tp2-v3/atlas")
fi
for shard in "${SHARDS[@]}"; do
    test -s "$shard/manifest.json"
done
"$PY" - "$S" "${SHARDS[@]}" <<'PY'
import json, sys
from pathlib import Path
from hashlib import sha256
S = Path(sys.argv[1]); shards = [Path(x) for x in sys.argv[2:]]
entries = []
code = None
for shard in shards:
    m = json.loads((shard / "manifest.json").read_text())
    assert m["schema"] == "sdar-sglang-atlas-qualification-v1" and m["backend"] == "SGLang ModelRunner"
    assert m["status"] == "complete", (shard, m.get("status"), m.get("error"))
    paths = m.get("paths") or m.get("requested_paths")
    total = len(m["requested_indices"]) * len(paths)
    assert len(m["completed_trajectories"]) == total, (shard, len(m["completed_trajectories"]), total)
    if code is None:
        code = m["code_sha256"]
    assert m["code_sha256"] == code, "code changed between shards"
    for i, path in m["completed_trajectories"]:
        f = shard / f"{i:03d}-{path}.jsonl"
        assert f.exists()
        entries.append(dict(index=int(i), path=path,
                            file=str(f.relative_to(S / "atlas")), code_sha256=code))
pairs = {(e["index"], e["path"]) for e in entries}
assert pairs == {(i, p) for i in range(180) for p in ("native", "uniform")} and len(entries) == 360, len(entries)
entries.sort(key=lambda e: (e["index"], e["path"]))
blob = json.dumps(dict(entries=entries), separators=(",", ":"), sort_keys=True).encode()
out = S / "atlas" / "attribution-sdar30.json"
out.write_bytes(blob)
print("attribution", out, "entries", len(entries), "sha256", sha256(blob).hexdigest())
PY
attr_sha=$("$PY" -c "import sys;from hashlib import sha256;print(sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$S/atlas/attribution-sdar30.json")
config_sha=$("$PY" -c "import sys;from hashlib import sha256;print(sha256(open(sys.argv[1],'rb').read()).hexdigest())" /data1/project_data/gx-erqw-20261123/models/SDAR-30B-A3B-Chat-b32/config.json)
rm -f "$S/atlas/response-sdar30.json" "$S/atlas/gains-sdar30.npz"
# The stock FlowBlock W2 path has no SDAR MoE adapter, so the 30B atlas has native and
# uniform trajectories only (360 = 180 inputs times two paths).
index=$("$PY" -m experiments.sdar-serving.atlas_export --out "$S/atlas/response-sdar30.json" \
    --attribution "$S/atlas/attribution-sdar30.json" --config-sha256 "$config_sha" \
    --attribution-sha256 "$attr_sha" --paths native uniform | tail -1)
echo "index_sha256 $index"
"$PY" -m bdlm_serving.runtime.mixedq_gain_table "$S/atlas/response-sdar30.json" "$S/atlas/gains-sdar30.npz" \
    --model sdar --index-sha256 "$index"
"$PY" - "$S/atlas/response-sdar30.json" "$S/atlas/gains-sdar30.npz" "$index" <<'PY'
import sys
from hashlib import sha256
from pathlib import Path
import numpy as np
resp, gains, index = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
data = np.load(gains, allow_pickle=False)
print("response sha256", sha256(resp.read_bytes()).hexdigest())
print("gains sha256", sha256(gains.read_bytes()).hexdigest(), "atlas_sha256", str(data["atlas_sha256"]), "model", str(data["model"]), "offers", tuple(data["offers"]), "shape", data["gains"].shape, "finite", int(np.isfinite(data["gains"]).sum()), "of", data["gains"].size)
assert str(data["atlas_sha256"]) == sha256(resp.read_bytes()).hexdigest()
PY
echo "index_sha256=$index"
