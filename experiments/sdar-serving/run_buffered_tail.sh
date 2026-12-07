#!/usr/bin/env bash
# Continue a finite, already-started BS16 buffered matrix on the same device.
set -euo pipefail
arm=${1:?native or opt}; gpu=${2:?physical GPU}; smoke=${3:?qualification directory}
d=${SDAR_RUNTIME:?}
case "$arm" in
    native) src=${SDAR_NATIVE_SOURCE:?}; cmd=run_native_smoke.sh ;;
    opt) src=${SDAR_OPTIMUS_SOURCE:?}; cmd=run_optimus_smoke.sh ;;
    *) exit 2 ;;
esac
prev=$d/sdar-$arm-buffer16-bs16-r1
for bs in 32 64 128 256; do
    python3 - "$prev" "$arm" <<'PY'
import json, sys, time
from pathlib import Path
p, arm = Path(sys.argv[1]), sys.argv[2]
deadline = time.monotonic() + 86400
while time.monotonic() < deadline:
    j = json.loads((p / "handoff.json").read_text())
    if "ok" in j:
        break
    time.sleep(10)
else:
    raise SystemExit("previous handoff not finalized")
assert j.get("holder_restored") is True
if not j["ok"]:
    log = (p / "run.log").read_text(errors="replace").lower()
    if "cuda out of memory" in log or "torch.outofmemoryerror" in log:
        print("OOM (no retry):", p, flush=True)
        sys.exit(0)
    raise SystemExit("previous run failed: " + str(p))
if arm == "native":
    r = json.loads((p / "native/result.json").read_text())
    assert r["measurement"]["completed_requests"] == 2048
    assert max(map(int, r["measurement"]["decoder_occupancy_histogram"])) <= r["run"]["engine_limit"]
else:
    r = json.loads((p / "optimus.json").read_text())
    assert len(r["physical_ledger"]["requests"]) == 2048
    assert max(w["active"] for w in r["phase"]["waves"]) <= r["engine_limit"]
PY
    prev=$d/sdar-$arm-buffer$bs-bs$bs-r1
    [[ ! -e $prev ]]
    SDAR_CLIENT_BACKLOG=$bs bash "$src/experiments/sdar-serving/$cmd" \
        "$gpu" "$prev" "$smoke" "$bs" || {
        [[ -s $prev/handoff.json && -s $prev/run.log ]] &&
            grep -Eiq 'CUDA out of memory|torch.OutOfMemoryError' "$prev/run.log" || exit 1
        echo "OOM (no retry): $prev"
    }
done
