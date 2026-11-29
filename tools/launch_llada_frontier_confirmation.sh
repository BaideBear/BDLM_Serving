#!/usr/bin/env bash
# Stream a registered shard to an available A800; retain raw output on the archive host.
set -euo pipefail
card=${1:?expected A1 or A3}
case $card in
    A1) idx=1; uuid=GPU-861c9b5d-1e73-2550-f832-b73988bc64ff ;;
    A3) idx=3; uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c ;;
    *) exit 64 ;;
esac
n=(ssh -o BatchMode=yes "${ARCHIVE_HOST:?}")
a=(ssh -o BatchMode=yes -S "${A800_SSH_SOCKET:?}" "${A800_HOST:?}")
base=${BDLM_ARCHIVE_ROOT:?}
screen=$base/results/llada-q4-frontier-admission-a3-six-v1/attempt-9Qlf07yN
out=$base/results/llada-q4-frontier-admission-confirm84-v1/$card
src=$base/runtime/formal90-7a38ffc/src
py=$base/runtime/venv/bin/python
here=$(cd "$(dirname "$0")" && pwd)
umask 077
"${n[@]}" -n "set -eu; mkdir -p -m700 '$base/results/llada-q4-frontier-admission-confirm84-v1'; mkdir -m700 '$out';
    cd '$screen'; sha256sum --quiet -c inputs.sha256; test \"\$(cat pipeline.status)\" = '0 0 0';
    cp frontier_window.py runtime.sha256 '$out'"
"${n[@]}" "umask 077; tee '$out/llada_frontier_threshold.py' >/dev/null" < "$here/llada_frontier_threshold.py"
"${n[@]}" "$py - '$screen' '$out' '$idx' '$uuid' '$src'" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
scr,out = map(Path,sys.argv[1:3])
idx,uuid,src = sys.argv[3:]
read = lambda p: json.loads(p.read_bytes())
digest = lambda p: sha256(p.read_bytes()).hexdigest()
s = read(scr/"verified-summary.json")
assert s["pairs"] == 6 and digest(scr/"progress.ndjson") == s["raw_sha256"] == "f76d0a69ea5d9bd9571a5eb3a83d58ee60212e3c35413519845d0fd7bf8bf0db"
c = read(scr/"registration.json")
assert c["offer"] == 4 and c["frontier_width"] == 4 and c["editing"] == .5 and c["arms"] == {"control":.9,"treatment":.8}
ids = [i for i in range(90) if i not in c["indices"]][{"1":0,"3":1}[idx]::2]
assert len(ids) == 42 and digest(out/"runtime.sha256") == c["runtime_manifest_sha256"] and src == c["runtime"]
c.update(schema="frontier-m2t-confirm84",wave="confirm84",indices=ids,board="A800:"+idx,gpu=uuid,
         parent_screen_sha256=digest(scr/"verified-summary.json"), probe_sha256=digest(out/"llada_frontier_threshold.py"),
         order="alternating within this shard; control first on its first index")
(out/"registration.json").write_text(json.dumps(c,indent=2,sort_keys=True)+"\n")
PY
"${n[@]}" -n "cd '$out' && sha256sum registration.json llada_frontier_threshold.py frontier_window.py runtime.sha256 > inputs.sha256"
w=$("${a[@]}" -n 'umask 077; mktemp -d /dev/shm/llada-q4-confirm.XXXXXXXX')
[[ $w == /dev/shm/llada-q4-confirm.* ]]
trap '"${a[@]}" -n "rm -rf -- $w"' EXIT
"${n[@]}" -n "cd '$src' && tar --exclude='__pycache__' -cf - bdlm_serving benchmarks experiments tools" |
    "${a[@]}" "cd '$w' && tar -xf -"
"${n[@]}" -n "cd '$out' && tar -cf - llada_frontier_threshold.py registration.json frontier_window.py runtime.sha256 inputs.sha256" |
    "${a[@]}" "cd '$w' && tar -xf -"
run='
set -euo pipefail
cd "$W"
sha256sum --quiet -c inputs.sha256
sha256sum --quiet -c runtime.sha256
exec 9>>"/dev/shm/gpu-a${IDX}.lock"; flock -n 9 || exit 75
for i in 1 2 3; do
  read -r uuid used util < <(nvidia-smi -i "$IDX" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ,)
  [[ "$uuid" == "$GPU" && "$used" -le 4 && "$util" == 0 ]]
  [[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
  [[ "$i" == 3 ]] || sleep 1
done
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$W:/gs/env/fixed-baseline-deps" BDLM_LLADA_REFERENCE=/dev/shm/llada-refs/llada21
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export TMPDIR=/tmp HF_HOME="$W/hf" TRITON_CACHE_DIR="$W/triton" XDG_CACHE_HOME="$W/xdg"
printf "worker_pid=%s GPU=%s\n" "$$" "$GPU" >&2
exec /gs/env/venv-llada/bin/python -Bu llada_frontier_threshold.py --checkpoint /gs/models/LLaDA2.1-mini --samples /gs/code/samples.json
'
set +e
"${a[@]}" -n "W='$w' IDX='$idx' GPU='$uuid' bash -c $(printf '%q' "$run")" \
    2> >("${n[@]}" "umask 077; tee '$out/worker.stderr' >/dev/null") |
    tee /dev/null | "${n[@]}" "umask 077; tee '$out/progress.ndjson' >/dev/null"
st=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "umask 077; printf '%s\n' '${st[*]}' > '$out/pipeline.status'"
[[ ${st[*]} == '0 0 0' ]]
"${n[@]}" -n "cd '$out' && sha256sum --quiet -c inputs.sha256 && '$py' -B llada_frontier_threshold.py --audit '$out'"
