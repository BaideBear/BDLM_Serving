#!/usr/bin/env bash
# Run one SDAR lane. A failed guard, failed export, or short formal queue stops it.
set -euo pipefail
umask 077
arm=${1:?native|mixedq}
gpu=${2:?0|4}
dest=${3:?new absolute lane directory}
shift 3
[[ $arm == native || $arm == mixedq ]]
[[ $gpu =~ ^(0|4)$ && $dest == /* && $# -gt 0 ]]
src=$(cd "$(dirname "$0")/../.." && pwd)
export SDAR_ROOT=${SDAR_ROOT:-/data1/project_data/gx-erqw-20261123}
export SDAR_RUNTIME=${SDAR_RUNTIME:-$SDAR_ROOT/runtime/mixedq-srt-1201}
export SDAR_NATIVE_SOURCE=$src SDAR_MIXEDQ_SOURCE=$src
export SDAR_GAINS=$src/release/inputs/sdar/gains.npz
export SDAR_TIMING=$src/release/inputs/sdar/time.json
export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
export PYTORCH_ALLOC_CONF=expandable_segments:True
: "${GSM_WORKLOAD:?set GSM_WORKLOAD to the pinned manifest.json}"
export PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}"
unique=$("$SDAR_RUNTIME/venv/bin/python" - "$GSM_WORKLOAD" <<'PY'
import hashlib, json, sys
from pathlib import Path
path = Path(sys.argv[1])
data = path.read_bytes()
if hashlib.sha256(data).hexdigest() == "ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67":
    print(1319)
else:
    from release.eval_manifest import checked
    raw = json.loads(data)
    if not checked(path, raw): raise ValueError("unknown formal workload")
    print(raw["count"])
PY
)
mkdir "$dest"
for bs in "$@"; do
    [[ $bs =~ ^(1|2|4|8|16|32|64|128|256)$ ]]
    run=$dest/bs$bs
    if ! bash "$src/release/sdar_gsm/run_gsm_$arm.sh" "$gpu" "$bs" "$run"; then
        python3 - "$run" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
r = json.loads((p/"sdar-gsm"/"receipt.json").read_text())
h = json.loads((p/"handoff.json").read_text())
if not (r["status"] == "failed" and "OutOfMemoryError" in r.get("error","") and h.get("holder_restored")):
    raise SystemExit("not a terminal OOM with restored holder")
print(f"{p.name}: OOM; no retry")
PY
        continue
    fi
    python3 - "$run" "$bs" "$unique" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
bs = int(sys.argv[2])
handoff = json.loads((run / "handoff.json").read_text())
r = json.loads((run / "sdar-gsm" / "receipt.json").read_text())
from release.benchmark_queue import measurement_count
expected = measurement_count(int(sys.argv[3]), bs)
if not (handoff.get("exit_code") == 0 and handoff.get("holder_restored")
        and r["status"] == "complete" and r["outputs_exported"] and r["batch"] == bs
        and r["summary"]["measurement"]["completed_requests"] == expected
        and r["summary"]["warmup"]["completed_requests"] == 256):
    raise SystemExit("incomplete measurement or GPU handoff; lane stopped")
PY
done
