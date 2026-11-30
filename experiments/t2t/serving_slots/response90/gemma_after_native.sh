#!/usr/bin/env bash
# Start stock W2 on the same physical card after a verified full native shard.
set -euo pipefail
umask 077
parent=${1:?native output root}
supervisor=${2:?native supervisor pid}
source_root=${3:?isolated source root}
manifest_digest=${4:?expected source manifest digest}
out=${5:?fresh W2 output root}
gpu=${6:?physical GPU}
base=/data1/project_data/gx-erqw-20261123
[[ $gpu == 0 || $gpu == 4 ]]
[[ $parent == "$base"/results/response90-gemma-prod-* && $(realpath "$parent") == "$parent" ]]
[[ $source_root == "$base"/runtime/response90-gemma-formal-* ]]
[[ $out == "$base"/results/response90-gemma-prod-* && ! -e $out ]]
[[ $supervisor =~ ^[0-9]+$ && $manifest_digest =~ ^[a-f0-9]{64}$ ]]
if [[ ! -e $parent/launcher.exit ]]; then
  grep -Fxq -- "$parent" < <(tr '\0' '\n' <"/proc/$supervisor/cmdline")
  start=$(awk '{print $22}' "/proc/$supervisor/stat")
  while [[ ! -f $parent/launcher.exit ]]; do
    [[ -r /proc/$supervisor/stat ]] && [[ $(awk '{print $22}' "/proc/$supervisor/stat") == "$start" ]] || exit 75
    sleep 10
  done
fi
[[ $(cat "$parent/launcher.exit") == 0 && ! -e $parent/INVALIDATED.json ]]
[[ -s $parent/holder-returned.txt ]]
python3 - "$parent/raw" "$gpu" <<'PY'
import json
import pathlib
import sys
r = pathlib.Path(sys.argv[1])
m = json.loads((r/"manifest.json").read_bytes())
assert m["complete"] and not m["failures"] and m["paths"] == ["native"]
assert m["identity"]["gpu"] == int(sys.argv[2])
assert sorted(t["index"] for t in m["tasks"]) == list(range(90))
for task in m["tasks"]:
    i = task["index"]
    file = r/"paths"/f"task-{i:03d}-native.jsonl"
    with file.open("rb") as f:
        header = json.loads(next(f))
        last = json.loads(next(reversed(f.readlines())))
    assert header["task"]["task_id"] == task["task_id"] and header["task"]["seed"] == task["seed"]
    assert last["kind"] == "terminal" and last["reason"] in ("eos", "cap")
    if i == 0:
        assert last["stock_replay"]["match"]
PY
exec bash "$source_root/experiments/t2t/serving_slots/response90/gemma_formal.sh" \
  "$source_root" "$out" "$manifest_digest" "$(cat "$parent/holder-returned.txt")" "$gpu" ALL flow_w2
