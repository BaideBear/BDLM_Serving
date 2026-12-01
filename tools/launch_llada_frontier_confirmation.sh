#!/usr/bin/env bash
# Stream a registered shard to an available A800; retain raw output on the archive host.
set -euo pipefail
if [[ ${1:-} != --snapshot ]]; then
    umask 077
    private=$(mktemp -d "${TMPDIR:-/tmp}/bdlm-frontier-launch.XXXXXXXX")
    trap 'rm -f "$private/launcher.sh" "$private/llada_frontier_threshold.py"; rmdir "$private"' EXIT
    cp "$0" "$private/launcher.sh"
    cp "$(dirname "$0")/llada_frontier_threshold.py" "$private/"
    bash "$private/launcher.sh" --snapshot "$@"
    exit $?
fi
shift
card=${1:?expected an assigned board}
mode=${2:-default}
resume=false
if [[ $mode == resume-midpoint84 ]]; then
    [[ $card == A1 || $card == A3 ]] || exit 64
    mode=midpoint84
    resume=true
fi
[[ $mode == default || $mode == midpoint84 || $mode == q8-midpoint-six || $mode == q8-midpoint84 ]] || exit 64
case $card in
    A0) idx=0; uuid=GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1 ;;
    A1) idx=1; uuid=GPU-861c9b5d-1e73-2550-f832-b73988bc64ff ;;
    A3) idx=3; uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c ;;
    *) exit 64 ;;
esac
n=(ssh -o BatchMode=yes "${ARCHIVE_HOST:?}")
a=(ssh -o BatchMode=yes -S "${A800_SSH_SOCKET:?}" "${A800_HOST:?}")
base=${BDLM_ARCHIVE_ROOT:?}
screen=$base/results/llada-q4-frontier-admission-a3-six-v1/attempt-9Qlf07yN
out=$base/results/llada-q4-frontier-admission-confirm84-v1/$card
threshold=.8
if [[ $card == A0 ]]; then
    out=$base/results/llada-q16-frontier-admission085-a0-six-v1/run
    threshold=.85
fi
if [[ $mode == midpoint84 ]]; then
    threshold=.85
    screen=$base/results/llada-q16-frontier-admission085-a0-six-v1/run
    out=$base/results/llada-q16-frontier-admission085-confirm84-v1/$card
fi
if [[ $mode == q8-midpoint-six ]]; then
    [[ $card == A1 ]] || exit 64
    threshold=.85
    out=$base/results/llada-q8-frontier-admission085-a1-six-v1/run
fi
if [[ $mode == q8-midpoint84 ]]; then
    [[ $card == A1 || $card == A3 ]] || exit 64
    threshold=.85
    screen=$base/results/llada-q8-frontier-admission085-a1-six-v1/run
    out=$base/results/llada-q8-frontier-admission085-confirm84-v1/$card
fi
src=$base/runtime/formal90-7a38ffc/src
py=$base/runtime/venv/bin/python
here=$(cd "$(dirname "$0")" && pwd)
umask 077
if [[ $resume == false ]]; then
"${n[@]}" -n "set -eu; mkdir -p -m700 '$(dirname "$out")'; mkdir -m700 '$out';
    cd '$screen'; sha256sum --quiet -c inputs.sha256; test \"\$(cat pipeline.status)\" = '0 0 0';
    cp frontier_window.py runtime.sha256 '$out'"
"${n[@]}" "umask 077; tee '$out/llada_frontier_threshold.py' >/dev/null" < "$here/llada_frontier_threshold.py"
"${n[@]}" "$py - '$screen' '$out' '$idx' '$uuid' '$src' '$mode'" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
scr,out = map(Path,sys.argv[1:3])
idx,uuid,src,mode = sys.argv[3:]
read = lambda p: json.loads(p.read_bytes())
digest = lambda p: sha256(p.read_bytes()).hexdigest()
s = read(scr/"verified-summary.json")
sha = {"midpoint84":"f70f658fc676674603b2350e9ccc189f6a45a6a6bcb725d1a75e03cdf00667b6",
       "q8-midpoint84":"30a22eb2d8a6f81d83da8fc4e563bc713ae131a46ad7b6930e71c71ac810721e"}.get(mode,"f76d0a69ea5d9bd9571a5eb3a83d58ee60212e3c35413519845d0fd7bf8bf0db")
assert s["pairs"] == 6 and digest(scr/"progress.ndjson") == s["raw_sha256"] == sha
c = read(scr/"registration.json")
q = {"midpoint84":16,"q8-midpoint84":8}.get(mode,4)
assert c["offer"] == c["frontier_width"] == q and c["editing"] == .5 and c["arms"] == {"control":.9,"treatment":.85 if q!=4 else .8}
assert digest(out/"runtime.sha256") == c["runtime_manifest_sha256"] and src == c["runtime"]
if mode=="q8-midpoint84":
    assert c["indices"] == [7,13,25,33,55,71]
    ids = [i for i in range(90) if i not in c["indices"]][{"1":0,"3":1}[idx]::2]
    c.update(schema="frontier-q8-midpoint-confirm84",wave="q8-midpoint84",indices=ids,
             parent_screen_sha256=digest(scr/"verified-summary.json"))
elif mode=="q8-midpoint-six":
    assert idx=="1" and c["indices"] == [7,13,25,33,55,71]
    c.update(schema="frontier-q8-midpoint-screen6",wave="six",offer=8,frontier_width=8,
             arms={"control":.9,"treatment":.85},expand=False,
             parent="fresh same-card Q8 .9; prior frozen H4 Q8 .9 vs .8 is historical only")
elif mode=="midpoint84":
    ids = [i for i in range(90) if i not in c["indices"]][{"0":0,"1":1,"3":2}[idx]::3]
    assert len(ids)==28
    c.update(schema="frontier-m2t-midpoint-confirm84",wave="midpoint84",indices=ids,
             parent_screen_sha256=digest(scr/"verified-summary.json"))
elif idx == "0":
    assert c["indices"] == [7,13,25,33,55,71]
    c.update(schema="frontier-m2t-midpoint-screen6", wave="six", offer=16, frontier_width=16,
             arms={"control":.9,"treatment":.85}, expand=False,
             parent="same-board Q16 0.9; earlier Q16 0.8 vs 0.9 in llada-q16-frontier-m2t08-h0-formal84-v1",
             interpretation="development screen; the frozen 90 is a reused benchmark")
else:
    ids = [i for i in range(90) if i not in c["indices"]][{"1":0,"3":1}[idx]::2]
    assert len(ids) == 42
    c.update(schema="frontier-m2t-confirm84",wave="confirm84",indices=ids,parent_screen_sha256=digest(scr/"verified-summary.json"))
c.update(board="A800:"+idx,gpu=uuid,probe_sha256=digest(out/"llada_frontier_threshold.py"),
         order="alternating within this shard; control first on its first index")
(out/"registration.json").write_text(json.dumps(c,indent=2,sort_keys=True)+"\n")
PY
"${n[@]}" -n "cd '$out' && sha256sum registration.json llada_frontier_threshold.py frontier_window.py runtime.sha256 > inputs.sha256"
if [[ $mode == midpoint84 && $card != A0 ]]; then
    # Wait only on the archive host. Do not hold an A800 lock, context or memory.
    predecessor=$base/results/llada-q4-frontier-admission-confirm84-v1/$card
    "${n[@]}" -n "set -eu
        while [ ! -s '$predecessor/pipeline.status' ]; do sleep 5; done
        test \"\$(cat '$predecessor/pipeline.status')\" = '0 0 0'
        for i in \$(seq 1 180); do test ! -s '$predecessor/verified-summary.json' || break; sleep 2; done
        '$py' -c \"import json; assert json.load(open('$predecessor/verified-summary.json'))['pairs'] == 42\""
fi
if [[ $mode == q8-midpoint-six ]]; then
    predecessor=$base/results/llada-q16-frontier-admission085-confirm84-v1/$card
    "${n[@]}" -n "set -eu
        until test -s '$predecessor/pipeline.status'; do sleep 4; done
        test \"\$(cat '$predecessor/pipeline.status')\" = '0 0 0'
        for i in \$(seq 1 180); do test ! -s '$predecessor/verified-summary.json' || break; sleep 2; done
        cd '$predecessor'; sha256sum --quiet -c inputs.sha256
        '$py' -c \"import json,hashlib,pathlib; d=json.load(open('verified-summary.json')); assert d['pairs']==28 and d['raw_sha256']==hashlib.sha256(pathlib.Path('progress.ndjson').read_bytes()).hexdigest()\""
fi
else
    # Reuse an untouched, pre-registered shard. The predecessor's content can be
    # checked even when its shell failed to preserve the original transport exit.
    prev=$base/results/llada-q4-frontier-admission-confirm84-v1/$card
    "${n[@]}" "$py - '$prev' '$out' '$idx' '$uuid'" <<'PY'
from hashlib import sha256
import json, sys
from pathlib import Path
p, dst = map(Path, sys.argv[1:3])
i, gpu = sys.argv[3:]
prior = json.loads((p/"registration.json").read_bytes())
replay = json.loads((p/"content-replay.json").read_bytes())
reg = json.loads((dst/"registration.json").read_bytes())
assert replay["ok"] is True and replay["problems"] == [] and replay["cases"] == 42
assert replay["registration_sha256"] == sha256((p/"registration.json").read_bytes()).hexdigest()
assert replay["case_indices"] == prior["indices"] and prior["gpu"] == reg["gpu"] == gpu
assert reg["wave"] == "midpoint84" and reg["offer"] == 16 and reg["arms"] == {"control":.9,"treatment":.85}
rest = [j for j in range(90) if j not in [7,13,25,33,55,71]]
assert reg["indices"] == rest[{"1":1,"3":2}[i]::3]
assert all(not (dst/name).exists() for name in ("progress.ndjson","pipeline.status","verified-summary.json"))
PY
    "${n[@]}" -n "set -eu; cd '$out'; sha256sum --quiet -c inputs.sha256; mkdir -m700 dispatch-after-content-replay"
fi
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
exec 8>>"/dev/shm/formal-7a38ffc-A${IDX}.lock"; flock -n 8 || exit 75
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
exec /gs/env/venv-llada/bin/python -Bu llada_frontier_threshold.py --candidate-admission "$THRESHOLD" --checkpoint /gs/models/LLaDA2.1-mini --samples /gs/code/samples.json
'
set +e
"${a[@]}" -n "W='$w' IDX='$idx' GPU='$uuid' THRESHOLD='$threshold' bash -c $(printf '%q' "$run")" \
    2> >("${n[@]}" "umask 077; tee '$out/worker.stderr' >/dev/null") |
    tee /dev/null | "${n[@]}" "umask 077; tee '$out/progress.ndjson' >/dev/null"
st=("${PIPESTATUS[@]}")
set -e
"${n[@]}" -n "umask 077; printf '%s\n' '${st[*]}' > '$out/pipeline.status'"
[[ ${st[*]} == '0 0 0' ]]
"${n[@]}" -n "cd '$out' && sha256sum --quiet -c inputs.sha256 && '$py' -B llada_frontier_threshold.py --candidate-admission '$threshold' --audit '$out'"
