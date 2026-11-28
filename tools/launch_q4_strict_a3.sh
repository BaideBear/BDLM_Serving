#!/usr/bin/env bash
# Run one strict-Q4 fixed90 arm (six qualification or 84 complement) on A3.
#
# The bundle is built and sealed on n164 *before* this script runs, so the GPU
# side only unpacks, verifies, guards the board and streams. Nothing here
# changes sampling, the executor, the checkpoint or the scorer: the staged
# fixed90.py differs from the sealed Q4 full-block runner only in the strict
# mode literal, the registered case set and the completion counts.
set -euo pipefail

root=/data1/project_data/gx-erqw-20261123
uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c
executor=7c584c5426d77fad3eec4aa397c1f58a86b7ea093ccded2574ee8b76fa44c993
fingerprint=d4b48682fb49b315db221a96e288fb01ea20499f6aa4e4ef705ec9a2b328a918
hardcut='2026-11-29 09:20:00 +0800'

arm=${1:?six or comp}
id=${2:?fresh attempt ID}
case "$arm" in
    six)  lane=$root/results/llada21-live-strict-fixed90-q4-a3-v1-six
          runner_sha=77f400074e9e67656c1b45a0edc0a30b378b9605fd9f5a1a80511b08851c1d95
          transport_sha=1f97a55e1cf816bdce34ff3679b5d974ce6bec85d850719f0df8e5e68566bbe3
          budget=2700 ;;
    comp) lane=$root/results/llada21-live-strict-fixed90-q4-a3-v1-comp
          runner_sha=e17757e9ec9280a9eec72e264eb4bfcd53ef1398f2d3d72936b42684cd2467d8
          transport_sha=72650f75eaf6eabb79c80a365266b8a309d2487684fb3902a31c6a4b7b384dad
          budget=9000 ;;
    *) echo "arm must be six or comp" >&2; exit 64 ;;
esac
bundle=$lane/stage/bundle_$arm
attempt=$lane/$id
[[ $id =~ ^attempt-[0-9]{8}T[0-9]{6}Z-a3$ ]]

n=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 n164)
a=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -S "${A800_MUX:?}" n1)
here=$(cd -- "$(dirname -- "$0")" && pwd)
deadline=$(( $(date +%s) + budget ))

printf 'arm=%s attempt=%s runner=%s transport=%s\n' "$arm" "$attempt" "$runner_sha" "$transport_sha"

# --- n164: sealed bundle has to be the one we audited, and the sink is fresh.
"${n[@]}" "set -euo pipefail
cd '$bundle'
printf '%s  %s\n' '$runner_sha' fixed90.py '$transport_sha' transport.py \
  '$executor' src/experiments/t2t/serving_slots/llada_response_executor.py |
  sha256sum --check --quiet
sha256sum --check --quiet bundle.sha256
test ! -e '$attempt'
mkdir -p '$attempt/cases'
printf '%s  %s\n' '$runner_sha' fixed90.py '$transport_sha' transport.py >'$attempt/bundle-pins.sha256'
cp '$bundle/bundle.sha256' '$attempt/bundle.sha256'
cp '$lane/registration.json' '$attempt/campaign-registration.json'"
"${n[@]}" "umask 077; set -C; tee '$attempt/launch.sh' >/dev/null" < "$0"

# --- A3: unpack, verify, preflight on CPU, guard the board, stream.
set +e
{
    "${n[@]}" "cd '$bundle' && tar -cf - ." |
    "${a[@]}" "set -euo pipefail
umask 077
tmp=\$(mktemp -d /dev/shm/llada-strict-q4-$arm.XXXXXXXX)
w=\$tmp/run/bundle
release() {
    local rc=\$?
    trap - EXIT
    rm -rf -- \"\$tmp\"
    local g pids
    g=\$(nvidia-smi -i 3 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) || g=unknown
    pids=\$(nvidia-smi -i '$uuid' --query-compute-apps=pid --format=csv,noheader,nounits) || pids=unknown
    exec 9>&-
    printf 'RELEASE rc=%s gpu=%s compute_pids=%s time=%s\n' \"\$rc\" \"\$g\" \"\$pids\" \"\$(date -Is)\" >&2
    exit \"\$rc\"
}
trap release EXIT
trap 'exit 143' HUP INT TERM
mkdir -p \"\$w\" \"\$tmp/check/bundle\"
cd \"\$w\"
tar -xf -
sha256sum --check --quiet bundle.sha256
printf '%s  %s\n' '$runner_sha' fixed90.py '$transport_sha' transport.py \
  '$executor' src/experiments/t2t/serving_slots/llada_response_executor.py |
  sha256sum --check --quiet
hard=\$(date -d '$hardcut' +%s)
stop=$deadline
if ((stop > hard - 15)); then stop=\$((hard - 15)); fi
(cp -a . \"\$tmp/check/bundle/\"
 cd \"\$tmp/check/bundle\"
 export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
 export PYTHONPATH=\"\$PWD/src:/gs/env/fixed-baseline-deps\" BDLM_LLADA_REFERENCE=\"\$PWD/reference\"
 # TMPDIR must stay off /dev: the code-eval sandbox binds its temp folder into
 # bwrap, which is unresolvable for a /dev/shm source. This is the same
 # correction the sealed Q4 resume applied (TMPDIR=/tmp) after attempt
 # 20261128T163518Z-a3 died on its first humaneval case.
  export TMPDIR=/tmp
 /gs/env/venv-llada/bin/python -Bu transport.py --check --id '$id' \
    --cutoff \"\$stop\" --fingerprint '$fingerprint') >&2
(
 cd \"\$tmp/check/bundle\"
 export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
 export PYTHONPATH=\"\$PWD/src:/gs/env/fixed-baseline-deps\" TMPDIR=/tmp
 /gs/env/venv-llada/bin/python -B -c 'from bdlm_serving.evaluation.scoring import score
assert score(\"def f(): return 23\", {\"dataset\":\"humaneval\", \"source\":{\"entry_point\":\"f\",\"prompt\":\"\",\"test\":\"def check(f): assert f() == 23\"}})[\"correct\"]'
) >&2
printf 'BWRAP_SCORE_PREFLIGHT_OK\n' >&2
printf 'CPU_SOURCE_PREFLIGHT_OK\n' >&2
exec 9>>/dev/shm/gpu-a3.lock
flock -n 9
for j in 1 2; do
    g=\$(nvidia-smi -i 3 --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    pids=\$(nvidia-smi -i '$uuid' --query-compute-apps=pid --format=csv,noheader,nounits)
    printf 'A3 guard %s: %s compute_pids=%s\n' \"\$j\" \"\$g\" \"\$pids\" >&2
    [[ \$g == '$uuid, 0, 0' && -z \$pids ]] || exit 91
    if [[ \$j == 1 ]]; then sleep 1; fi
done
export CUDA_VISIBLE_DEVICES='$uuid' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=\"\$w/src:/gs/env/fixed-baseline-deps\" OMP_NUM_THREADS=2
export BDLM_LLADA_REFERENCE=\"\$w/reference\" TMPDIR=/tmp XDG_CACHE_HOME=\"\$w/xdg\" CUDA_CACHE_PATH=\"\$w/cuda\"
seconds=\$((stop-\$(date +%s)))
((seconds > 0))
timeout -k 10 \"\$seconds\" /gs/env/venv-llada/bin/python -Bu transport.py --id '$id' \
    --cutoff \"\$stop\" --fingerprint '$fingerprint'" |
    "${n[@]}" "umask 077; python3 -Bu '$bundle/transport.py' --receive '$attempt'"
    statuses=("${PIPESTATUS[@]}")
} 2> >("${n[@]}" "umask 077; set -C; tee '$attempt/worker.stderr' >/dev/null")
set -e
"${n[@]}" "umask 077; set -C; printf '%s\n' '${statuses[*]}' >'$attempt/pipeline.exit'"
printf 'attempt=%s pipeline=%s\n' "$attempt" "${statuses[*]}"
[[ ${statuses[*]} == "0 0 0" ]]
