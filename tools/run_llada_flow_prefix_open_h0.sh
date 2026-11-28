#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
trap 'printf "guard failure rc=%s line=%s: %s\n" "$?" "$LINENO" "$BASH_COMMAND" >&2' ERR
base=/data1/project_data/gx-erqw-20261123
rt=$base/runtime
card=0
uuid=GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb
lock=$rt/shared-formal-H0.lock
inode=66305:200303112
count=6
rank=
case ${BDLM_FLOW_OPEN_VARIANT:-half} in
    half)
        name=llada-flow-prefix-open-half-h0-six-v1
        runner=llada_flow_prefix_open_h0
        predecessor=gemma-q32-debt-rank-h0-six-v1
        ;;
    eos)
        name=llada-flow-eos-open-veto-h0-six-v1
        runner=llada_flow_eos_open_veto_h0
        predecessor=llada-flow-prefix-open-half-h0-six-v1
        ;;
    confirm-h0|confirm-h4)
        name=llada-flow-eos-open-veto-confirm90-v1
        runner=llada_flow_eos_confirm90
        predecessor=llada-flow-eos-open-veto-h0-six-v1
        count=42
        rank=0
        if [[ $BDLM_FLOW_OPEN_VARIANT == confirm-h4 ]]; then
            card=4
            rank=1
            uuid=GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e
            lock=$rt/gpu4-experiment.lock
            inode=66305:200295084
            predecessor=llada21-live-strict-fixed90-q16-h4-v1
        fi
        ;;
    *) exit 64 ;;
esac
src=$rt/$name
out=$base/results/$name
if [[ -n $rank ]]; then out=$out/rank-$rank; fi
prior=$base/results/$predecessor
py=$rt/venv/bin/python
hold=/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold
end=${1:?deadline}
export BDLM_FLOW_PREFIX_SOURCE=${2:?manifest digest}
export PYTHONPATH="$src:$rt/fixed-baseline-deps" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=$uuid PACKED_FULL_CACHE=0
export BDLM_LLADA_REFERENCE=$rt/t2t-native-1125/frozen90-native/llada21
cd "$src"
[[ $(sha256sum prefix-source.sha256 | cut -d ' ' -f1) == "$BDLM_FLOW_PREFIX_SOURCE" ]]
sha256sum --quiet -c prefix-source.sha256
args=(-Bu -m "tools.$runner")
extra=()
if [[ -n $rank ]]; then extra=(--plan "$src/plan84.json" --rank "$rank"); fi
if [[ -n $rank ]]; then
    CUDA_VISIBLE_DEVICES= "$py" "${args[@]}" check "${extra[@]}" --out "$out"
else
    CUDA_VISIBLE_DEVICES= "$py" "${args[@]}" check
fi
exec 9<>"$lock"
flock -n 9
[[ $(stat -Lc '%d:%i' "/proc/$$/fd/9") == "$inode" &&
   $(stat -Lc '%d:%i' "$lock") == "$inode" &&
   $(nvidia-smi -i "$card" --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
[[ -s $prior/complete.json ]]
(( $(date +%s) < end-300 ))

apps() { nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits | sort -n | xargs; }
ticks() {
    [[ $(stat -c %u "/proc/$1") == "$(id -u)" ]] || return 1
    sed -E 's/^.*\) //' "/proc/$1/stat" | cut -d ' ' -f20
}
holder() {
    "$hold" status "$card" 9>&- | "$py" -c '
import json, os, pathlib, sys
h, = json.load(sys.stdin)
i, hb = h["instance"], h["heartbeat"]
p = pathlib.Path("/proc") / str(h["pid"])
card = int(sys.argv[1])
assert h["running"] and h["phase"] == "running" and h["gpu"] == h["gpu_status"]["index"] == card
assert i["uid"] == p.stat().st_uid == os.getuid() and i["pid"] == h["pid"] == hb["pid"]
assert i["boot_id"] == pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert h["gpu_status"]["uuid"] == i["gpu_uuid"] == hb["gpu_uuid"] == os.environ["CUDA_VISIBLE_DEVICES"]
assert int((p/"stat").read_text().split(") ")[1].split()[19]) == i["start_ticks"]
argv = (p/"cmdline").read_bytes().split(b"\0")
assert argv[argv.index(b"_worker"):][:2] == [b"_worker", str(card).encode()] and i["token"].encode() in argv
print(i["pid"], i["start_ticks"], i["uid"], i["gpu_uuid"], i["boot_id"])' "$card" 9>&-
}
old=$(holder)
pid=${old%% *}
if [[ $card == 4 ]]; then
    release=${3:?Socrates Q16 returned handoff file}
    release_sha=${4:?Socrates Q16 returned handoff digest}
    [[ $release == "$prior"/attempt-*/handoff.ndjson && $(sha256sum "$release" | cut -d ' ' -f1) == "$release_sha" ]]
    "$py" -c '
import json,sys
completed, handoff, live = sys.argv[1:]
assert json.load(open(completed))["completed"] == 90
last = json.loads(open(handoff).read().splitlines()[-1])
assert last["phase"] == "returned"
assert live.split()[:4] == [str(last[k]) for k in ("pid","start_ticks","uid","gpu_uuid")]
' "$prior/complete.json" "$release" "$old"
else
    read -r prevworker prevticks prevuid <"$prior/worker.identity"
    [[ $old == "$(<"$prior/returned.identity")" &&
       $prevuid == "$(id -u)" && $(ticks "$prevworker" 2>/dev/null || true) != "$prevticks" ]]
fi
[[ $(apps) == "$pid" ]]
mkdir -m 700 "$out"
printf 'lock=%s inode=%s\nprior=%s\nholder=%s\nsupervisor=%s\n' \
    "$lock" "$(stat -Lc '%d:%i' "$lock")" "$prior" "$old" "$$" >"$out/handoff"
worker= worker_ticks= watchdog= released=0
same_worker() { [[ -n $worker && -n $worker_ticks && $(ticks "$worker" 2>/dev/null) == "$worker_ticks" ]]; }
stop_worker() {
    same_worker || return 0
    kill -TERM "$worker" || return 0
    for ((i=0;i<10;i++)); do
        same_worker || return 0
        sleep 1
    done
    if same_worker; then kill -KILL "$worker"; fi
}
restore() {
    rc=$?
    trap - EXIT ERR
    trap '' HUP INT TERM
    set +e
    if same_worker; then stop_worker; wait "$worker"; fi
    if [[ -n $watchdog ]]; then wait "$watchdog"; fi
    if ((released)); then
        active=$(apps) || exit 92
        if [[ -z $active ]]; then
            if ! "$hold" start "$card" --timeout 30 9>&- >"$out/holder-start.log" 2>&1; then
                grep -q 'timed out after 10 seconds' "$out/holder-start.log" || exit 92
                sleep 2
                active=$(apps) || exit 92
                if [[ -z $active ]]; then
                    "$hold" start "$card" --timeout 30 9>&- >"$out/holder-start-retry.log" 2>&1 || exit 92
                fi
            fi
        fi
    fi
    back=$(holder) || exit 92
    [[ $(apps) == "${back%% *}" ]] || exit 92
    printf '%s\n' "$back" >"$out/returned.identity"
    exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP
[[ $(holder) == "$old" && $(apps) == "$pid" ]]
released=1
"$hold" stop "$card" 9>&- >"$out/holder-stop.log" 2>&1
for ((i=0;i<10;i++)); do
    active=$(apps)
    [[ -n $active ]] || break
    [[ $active == "$pid" ]]
    sleep 1
done
if [[ -e /proc/$pid/stat ]]; then
    [[ $(ticks "$pid") == "$(cut -d ' ' -f2 <<<"$old")" ]]
    [[ $(sed -E 's/^.*\) //' "/proc/$pid/stat" | cut -d ' ' -f1) == Z ]]
fi
[[ -z $(apps) ]]
"$py" "${args[@]}" run "${extra[@]}" --out "$out" 9>&- >"$out/receipts.ndjson" 2>"$out/worker.log" &
worker=$!
worker_ticks=$(ticks "$worker")
printf '%s %s %s\n' "$worker" "$worker_ticks" "$(id -u)" >"$out/worker.identity"
(
    trap - EXIT ERR
    while same_worker; do
        if (( $(date +%s) >= end-60 )); then
            printf '%s %s\n' "$worker" "$worker_ticks" >"$out/time-limit"
            stop_worker
            break
        fi
        sleep 2
    done
) 9>&- &
watchdog=$!
while same_worker; do
    active=$(apps)
    if [[ $active == "$worker" ]]; then
        printf '%s %s\n' "$worker" "$worker_ticks" >"$out/gpu-observed.identity"
        break
    fi
    [[ -z $active ]]
    sleep 1
done
wait "$worker"
worker=
wait "$watchdog"
watchdog=
[[ -s $out/complete.json && -s $out/gpu-observed.identity && $(wc -l <"$out/receipts.ndjson") -eq $count ]]
