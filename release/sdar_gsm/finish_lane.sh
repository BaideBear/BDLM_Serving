#!/usr/bin/env bash
# Continue one already-running registered lane, without competing for its GPU.
set -euo pipefail
umask 077
arm=${1:?native|mixedq}; gpu=${2:?0|4}; lane=${3:?absolute existing lane}; pid=${4:?lane pid}
[[ $arm == native || $arm == mixedq ]]
[[ $gpu =~ ^(0|4)$ && $pid =~ ^[0-9]+$ && $lane == /* && -d $lane && ! -e $lane/bs256 ]]
src=$(cd "$(dirname "$0")/../.." && pwd)
python3 - "$pid" "$arm" "$gpu" "$lane" <<'PY'
from pathlib import Path
import sys
cmd = Path(f"/proc/{sys.argv[1]}/cmdline").read_bytes().decode().split("\0")
arm, gpu, lane = sys.argv[2:]
assert cmd[1:] == ["release/sdar_gsm/run_lane.sh", arm, gpu, lane, "16", "32", "64", "128", ""], cmd
PY
tail --pid="$pid" -f /dev/null
python3 - "$lane" "$arm" <<'PY'
import json, sys
from pathlib import Path
for bs in (16, 32, 64, 128):
    run = Path(sys.argv[1], f"bs{bs}")
    handoff = json.loads((run / "handoff.json").read_bytes())
    r = json.loads((run / "sdar-gsm/receipt.json").read_bytes())
    assert handoff["ok"] and handoff["holder_restored"] and handoff["exit_code"] == 0
    assert r["status"] == "complete" and r["arm"] == sys.argv[2] and r["batch"] == bs
    assert r["outputs_exported"] and r["summary"]["measurement"]["completed_requests"] == ((1319+bs-1)//bs)*bs
    assert r["summary"]["warmup"]["completed_requests"] == 256
PY
export SDAR_NATIVE_SOURCE="$src" SDAR_MIXEDQ_SOURCE="$src"
export SDAR_GAINS="$src/release/inputs/sdar/gains.npz" SDAR_TIMING="$src/release/inputs/sdar/time.json"
export SDAR_GAINS_SHA256=8cb321ec98edb3083f3fb00140016888525bdd01f6d7ba60d93186ca06f8950c
export SDAR_TIMING_SHA256=70b088e921e8c92926a954fdd63d7ba5048e3c4b1b096e5c608991509dde25e3
export SDAR_ATLAS_SHA256=766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947
export PYTORCH_ALLOC_CONF=expandable_segments:True
exec bash "$src/release/sdar_gsm/run_gsm_bs256_pool.sh" "$arm" "$gpu" 320000 "$lane/bs256"
