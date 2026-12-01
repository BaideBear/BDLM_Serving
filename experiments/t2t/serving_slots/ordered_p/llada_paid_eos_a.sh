#!/usr/bin/env bash
# A800 A0-A3 paid-EOS Q4 gate launcher/relay.  Real tasks only, never a holder.
#
# Darwin side: deploy | check | preflight | archive-init | relay
# A800 side:   remote-check | cards | worker
#
# Large run traces go to the n164 archive only; nothing large is written here.
set -euo pipefail
umask 077

ready=${PAID_EOS_READY:-/dev/shm/llada-v5-2b-A0.ZNxuztGy}
archive_root=/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1
socket=${A800_SSH_SOCKET:-/tmp/gs-a800-c114aaaba8d6c568871380ca7246c8e0c96127dc}
sub=experiments/t2t/serving_slots/ordered_p
mod=experiments.t2t.serving_slots.ordered_p.llada_paid_eos_probe
files=(llada_paid_eos_a.sh llada_paid_eos_probe.py llada_fixed_request.py
       llada_fixed_eos.py llada_eos_frontier.py llada_successor_writes.py)
modformal=experiments.t2t.serving_slots.ordered_p.llada_paid_eos_formal
formal_sha=${PAID_EOS_FORMAL_SHA:-}
formal_cases=${PAID_EOS_FORMAL_CASES:-15}
formal_files=${PAID_EOS_FORMAL_FILES:-"llada_paid_eos_a.sh llada_paid_eos_formal.py llada_paid_eos_probe.py llada_fixed_request.py llada_fixed_eos.py llada_eos_frontier.py llada_successor_writes.py"}
modsmall=experiments.t2t.serving_slots.ordered_p.llada_paid_eos_small_formal
small_cases=${PAID_EOS_SMALL_CASES:-45}
small_files=${PAID_EOS_SMALL_FILES:-"llada_paid_eos_a.sh llada_paid_eos_small_formal.py llada_paid_eos_small_formal_compare.py llada_paid_eos_probe.py llada_fixed_request.py llada_fixed_eos.py llada_eos_frontier.py llada_successor_writes.py"}
a=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -S "$socket" A800-80g-2)
n=(ssh -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 n164)

die() { local rc=$1; shift; printf '%s\n' "$*" >&2; exit "$rc"; }

select_lane() {
    lane=$1
    case "$lane" in
        A0) idx=0; uuid=GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1 ;;
        A1) idx=1; uuid=GPU-861c9b5d-1e73-2550-f832-b73988bc64ff ;;
        A2) idx=2; uuid=GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5 ;;
        A3) idx=3; uuid=GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c ;;
        *) die 64 'expected A0, A1, A2 or A3' ;;
    esac
}
index_for_lane() {
    case "$lane" in
        A0) printf '0\n' ;; A1) printf '1\n' ;; A2) printf '30\n' ;; A3) printf '31\n' ;;
        *) die 64 "no frozen90 index for $lane" ;;
    esac
}
small_plan() {
    case "$lane" in
        A0) tier=Q8; half=0 ;; A1) tier=Q8; half=1 ;;
        A2) tier=Q16; half=0 ;; A3) tier=Q16; half=1 ;;
        *) die 64 "no small-tier plan for $lane" ;;
    esac
}
valid_stage() { [[ "$1" =~ ^/dev/shm/llada-paid-eos-a\.[A-Za-z0-9]+$ ]] || die 64 "Invalid stage: $1"; }
valid_archive() { [[ "$1" =~ ^$archive_root/llada-paid-eos-a\.[A-Za-z0-9]+$ ]] || die 64 "Invalid archive: $1"; }

lock_paths() {
    printf '%s\n' "/dev/shm/gpu-a${idx}.lock" "/dev/shm/formal-7a38ffc-${lane}.lock"
    case "$lane" in A0|A3) printf '%s\n' "/dev/shm/gemma-full-admission-a${idx}.lock" ;; esac
}
locks_ok() {
    local f
    while read -r f; do [[ -r "$f" ]] || die 72 "Missing lock for $lane: $f"; done < <(lock_paths)
}
binding() {
    [[ "$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)" == "$uuid" ]] ||
        die 72 "$lane UUID mismatch"
}
idle3() {
    local trial apps mem util
    for trial in 1 2 3; do
        apps=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) || return 1
        read -r mem util < <(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu \
            --format=csv,noheader,nounits | tr -d ,)
        [[ -z "$apps" && "$mem" =~ ^[0-9]+$ && "$mem" -le 4 && "$util" == 0 ]] || return 1
        [[ "$trial" == 3 ]] || sleep 1
    done
}

setup() {
    [[ "$(hostname -s)" == n1 && "$(stat -f -c %T "$stage")" == tmpfs &&
       -O "$stage" && ! -L "$stage" ]] || die 72 'Expected private A800 tmpfs stage'
    cd "$stage/source"
    sha256sum --quiet -c "$ready/source.sha256"
    sha256sum --quiet -c "$stage/overlay.sha256"
    py=/gs/env/venv-llada/bin/python
    old=/dev/shm/llada-q64-confirm-v1.vEMiNmZE
    samples=/gs/code/samples.json
    reference=/dev/shm/llada-refs/llada21
    frozen_p="$ready/frozen-p.json"
    ckpt=/gs/models/LLaDA2.1-mini
    export PYTHONPATH="$PWD:$old/deps:/dev/shm/llada-q64-confirm-torch29-v1:/gs/env/fixed-baseline-deps"
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export BDLM_LLADA_REFERENCE="$reference" PACKED_FULL_CACHE=0 CUDA_VISIBLE_DEVICES=
}
scratch_env() {
    local name=$1
    scratch=$(mktemp -d "/run/${stage##*/}.${name}.XXXXXXXX")
    trap 'rmdir -- "$scratch" 2>/dev/null || true' EXIT
    local c="$stage/cache-$name"
    mkdir -m 700 -p "$c"
    export TMPDIR="$scratch" TMP="$scratch" TEMP="$scratch"
    export HF_HOME="$c/hf" XDG_CACHE_HOME="$c/xdg" CUDA_CACHE_PATH="$c/cuda"
    export TRITON_CACHE_DIR="$c/triton" TORCHINDUCTOR_CACHE_DIR="$c/inductor"
}

require_formal() {
    local_sub=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    [[ -n "$formal_sha" ]] ||
        die 78 "awaiting PAID_EOS_FORMAL_SHA for the unified llada_paid_eos_formal"
    [[ -s "$local_sub/llada_paid_eos_formal.py" ]] ||
        die 66 "Missing $local_sub/llada_paid_eos_formal.py"
    local got
    got=$(sha256sum "$local_sub/llada_paid_eos_formal.py" | cut -d' ' -f1)
    [[ "$got" == "$formal_sha" ]] ||
        die 66 "Local formal sha $got != confirmed $formal_sha"
}

case "${1:-}" in
    deploy90|check90|remote-check90|worker90|relay90)
        die 78 "retired former runner; use deployformal/relayformal with a confirmed SHA"
        ;;
    deploy)
        local_sub=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
        for f in "${files[@]}"; do [[ -s "$local_sub/$f" ]] || die 66 "Missing $local_sub/$f"; done
        stage=$("${a[@]}" -n "set -eu; test \"\$(hostname -s)\" = n1; test \"\$(stat -f -c %T /dev/shm)\" = tmpfs; test -r '$ready/source.sha256'; umask 077; mktemp -d /dev/shm/llada-paid-eos-a.XXXXXXXX")
        valid_stage "$stage"
        printf 'Staged path: %s\n' "$stage" >&2
        tar -C "$local_sub" -cf - "${files[@]}" |
            "${a[@]}" "set -eu; umask 077; cp -as '$ready/source' '$stage/source'; cd '$stage/source/$sub'
                for f in ${files[*]}; do test ! -e \"\$f\" && test ! -L \"\$f\" || exit 73; done
                tar --keep-old-files -xf -
                cd '$stage/source'
                sha256sum ${files[*]/#/$sub/} > '$stage/overlay.sha256'"
        printf '%s\n' "$stage"
        ;;
    preflight)
        lanes=${2:-"A0 A1 A2 A3"}
        # No ssh -n here: -n would close the piped script's stdin.
        cat "${BASH_SOURCE[0]}" | "${a[@]}" "bash -s -- cards $lanes"
        ;;
    check)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        "${a[@]}" -n "bash '$stage/source/$sub/llada_paid_eos_a.sh' remote-check '$stage'"
        ;;
    remote-check)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        setup
        (cd "$ready/source" && sha256sum --quiet -c "$ready/source.sha256")
        sha256sum --quiet -c "$stage/overlay.sha256"
        "$py" -B - "$stage/source" <<'PY'
from pathlib import Path
import hashlib, sys
root = Path(sys.argv[1]); sub = root / "experiments/t2t/serving_slots/ordered_p"
pins = {"llada_fixed_eos.py":
        "ba7565fc03eeb96090ddd5ebc61d87ea40d2adee5dca65cdf54cc893191ff08e",
        "llada_eos_frontier.py":
        "3b6ca8f67db6c4cefd6b7b34014d30063b47e27770c04d8b1086fc2151d6c966"}
for name, want in pins.items():
    got = hashlib.sha256((sub / name).read_bytes()).hexdigest()
    assert got == want, (name, got)
print("PINS OK")
PY
        env CUDA_VISIBLE_DEVICES= "$py" -B - "$samples" "$reference" "$frozen_p" "$stage/source" <<'PY'
import sys
from pathlib import Path
import torch, transformers
root = Path(sys.argv[4])
sys.path.insert(0, str(root))
from bdlm_serving.evaluation import frozen90
from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_probe as probe
from experiments.t2t.serving_slots.ordered_p import llada_fixed_eos, llada_fixed_request
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b_run import freeze, FROZEN_P_SHA
samples, reference, frozen_p = map(Path, sys.argv[1:4])
tasks = frozen90.load_tasks(samples)
assert len(tasks) == 90
freeze(frozen_p, FROZEN_P_SHA)
for i in (0, 1, 30, 31):
    assert (reference / ("%02d-native32.json" % i)).is_file()
reg = probe.registration_for(root, 4, (0, 1, 30, 31), "A0")
assert not torch.cuda.is_initialized()
print("CPU IMPORTS OK", reg["source"])
PY
        for lane in A0 A1 A2 A3; do
            select_lane "$lane"; binding; locks_ok
            idle3 || die 75 "BUSY $lane"
            printf 'Ready %s idx=%s %s\n' "$lane" "$idx" "$uuid"
        done
        cat "$stage/overlay.sha256"
        ;;
    cards)
        shift
        lanes=("$@"); [ ${#lanes[@]} -eq 0 ] && lanes=(A0 A1 A2 A3)
        rows=()
        for lane in "${lanes[@]}"; do
            select_lane "$lane"; binding; locks_ok
            if idle3; then st=idle; else st=busy; fi
            rows+=("$(printf '{"lane":"%s","idx":%d,"uuid":"%s","status":"%s"}' \
                "$lane" "$idx" "$uuid" "$st")")
        done
        printf '{"kind":"cards","host":"%s","cards":[%s]}\n' \
            "$(hostname -s)" "$(IFS=,; echo "${rows[*]}")"
        ;;
    archive-init)
        "${n[@]}" -n "umask 077; mktemp -d '$archive_root/llada-paid-eos-a.XXXXXXXX'"
        ;;
    relay)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}; archive=${4:?n164 archive}
        valid_stage "$stage"; valid_archive "$archive"
        dir=$archive/$lane
        "${n[@]}" -n "umask 077; mkdir '$dir'"
        set +e
        "${a[@]}" -n "bash '$stage/source/$sub/llada_paid_eos_a.sh' worker '$lane' '$stage'" |
            "${n[@]}" "umask 077; set -C; cat > '$dir/stdout.jsonl'"
        status=("${PIPESTATUS[@]}")
        set -e
        "${n[@]}" -n "umask 077; set -C; printf '%s\n' '${status[*]}' > '$dir/exit'"
        [[ "${status[*]}" == '0 0' ]] || die 1 "$lane worker/relay exit: ${status[*]}"
        "${n[@]}" "python3 - '$dir/stdout.jsonl'" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1], "rb") if line.strip()]
kinds = [r["kind"] for r in rows]
gate = [r for r in rows if r["kind"] == "gate"]
assert kinds.count("preflight") == 1 and kinds.count("case") == 1, kinds
assert len(gate) == 1 and gate[0]["passed"] and gate[0]["cases"] == 1, gate
for r in (x for x in rows if x["kind"] == "case"):
    p = r["paid_eos"]
    print("%d F %d->%d Q %d->%d sigF %d settle %dF/%dQ stop %d N %d correct %s"
          % (r["index"], r["S"]["F"], p["F"], r["S"]["Q"], p["Q"],
             p["eos_signal_F"], p["eos_settle_F"], p["eos_settle_Q"],
             p["eos_stop"], r["N"], r["correct"]))
PY
        ;;
    worker)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}
        index=$(index_for_lane)
        valid_stage "$stage"; setup; scratch_env "$lane"
        env CUDA_VISIBLE_DEVICES= "$py" -B -m "$mod" preflight --lane "$lane" \
            --indices "$index" --offer 4 --samples "$samples" --reference "$reference" \
            --frozen-p "$frozen_p" --root "$stage/source" >/dev/null
        binding; locks_ok
        # Fixed fds 9/8/7: fd 10 is used by process substitution and cannot be
        # repurposed for a lock (flock then sees a pipe, not the lock file).
        mapfile -t lk < <(lock_paths)
        exec 9<"${lk[0]}"; flock -n 9 || { printf 'BUSY gpu-a%s\n' "$idx" >&2; exit 75; }
        exec 8<"${lk[1]}"; flock -n 8 || { printf 'BUSY formal-%s\n' "$lane" >&2; exit 75; }
        if [ "${#lk[@]}" -ge 3 ]; then
            exec 7<"${lk[2]}"; flock -n 7 || { printf 'BUSY full-admission-a%s\n' "$idx" >&2; exit 75; }
        fi
        idle3 || { printf 'BUSY %s\n' "$lane" >&2; exit 75; }
        export CUDA_VISIBLE_DEVICES="$uuid"
        printf 'START lane=%s gpu=%s idx=%s pid=%s utc=%s\n' \
            "$lane" "$uuid" "$idx" "$$" "$(date -u +%FT%TZ)" >&2
        exec "$py" -Bu -m "$mod" run --lane "$lane" --indices "$index" --offer 4 \
            --samples "$samples" --reference "$reference" --frozen-p "$frozen_p" \
            --checkpoint "$ckpt" --root "$stage/source"
        ;;
    deployformal)
        local_sub=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
        local_root=$(cd "$local_sub/../../../.." && pwd)
        require_formal
        read -r -a ff <<< "$formal_files"
        for f in "${ff[@]}"; do [[ -s "$local_sub/$f" ]] || die 66 "Missing $local_sub/$f"; done
        [[ -s "$local_root/tools/frozen90_six_shards.py" ]] || die 66 "Missing six-shard tool"
        six_sha=$(sha256sum "$local_root/tools/frozen90_six_shards.py" | cut -d' ' -f1)
        stage=$("${a[@]}" -n "set -eu; test \"\$(hostname -s)\" = n1; test \"\$(stat -f -c %T /dev/shm)\" = tmpfs; test -r '$ready/source.sha256'; umask 077; mktemp -d /dev/shm/llada-paid-eos-a.XXXXXXXX")
        valid_stage "$stage"
        printf 'Staged path: %s\n' "$stage" >&2
        tar -C "$local_sub" -cf - "${ff[@]}" |
            "${a[@]}" "set -eu; umask 077; cp -as '$ready/source' '$stage/source'; cd '$stage/source/$sub'
                for f in ${ff[*]}; do test ! -e \"\$f\" && test ! -L \"\$f\" || exit 73; done
                tar --keep-old-files -xf -"
        "${a[@]}" -n "set -eu; test \"\$(sha256sum '$stage/source/$sub/llada_paid_eos_formal.py' | cut -d' ' -f1)\" = '$formal_sha'; test \"\$(sha256sum '$stage/source/tools/frozen90_six_shards.py' | cut -d' ' -f1)\" = '$six_sha'"
        "${a[@]}" -n "set -eu; cd '$stage/source'; sha256sum ${ff[*]/#/$sub/} tools/frozen90_six_shards.py > '$stage/overlay.sha256'"
        printf '%s\n' "$stage"
        ;;
    checkformal)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        require_formal
        "${a[@]}" -n "PAID_EOS_FORMAL_SHA='$formal_sha' bash '$stage/source/$sub/llada_paid_eos_a.sh' remote-checkformal '$stage'"
        ;;
    remote-checkformal)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        : "${PAID_EOS_FORMAL_SHA:?awaiting confirmed formal SHA}"
        setup
        (cd "$ready/source" && sha256sum --quiet -c "$ready/source.sha256")
        sha256sum --quiet -c "$stage/overlay.sha256"
        got=$(sha256sum "$stage/source/$sub/llada_paid_eos_formal.py" | cut -d' ' -f1)
        [[ "$got" == "$PAID_EOS_FORMAL_SHA" ]] || die 66 "formal module sha $got != $PAID_EOS_FORMAL_SHA"
        env CUDA_VISIBLE_DEVICES= "$py" -B - "$samples" "$stage/source" <<'PY'
import importlib.util, json, sys
from pathlib import Path
import torch
samples, root = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("six", root / "tools/frozen90_six_shards.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rows = json.loads(samples.read_text())["samples"]
shards = m.split(rows)
owned = {b: shards[b] for b in ("A800:0", "A800:1", "A800:2", "A800:3")}
flat = [r["index"] for b in owned for r in owned[b]]
assert len(flat) == 60 and len(set(flat)) == 60
n164 = [r["index"] for b in ("n164:H0", "n164:H4") for r in shards[b]]
assert not (set(flat) & set(n164))
assert not torch.cuda.is_initialized()
for b in owned:
    print("SHARD", b, [r["index"] for r in owned[b]])
print("SHARDS OK")
PY
        env CUDA_VISIBLE_DEVICES= "$py" -B - "$stage/source" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import importlib
importlib.import_module("experiments.t2t.serving_slots.ordered_p.llada_paid_eos_formal")
print("FORMAL IMPORT OK")
PY
        for lane in A0 A1 A2 A3; do
            select_lane "$lane"; binding; locks_ok
            idle3 || die 75 "BUSY $lane"
            printf 'Ready %s idx=%s %s\n' "$lane" "$idx" "$uuid"
        done
        cat "$stage/overlay.sha256"
        ;;
    workerformal)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}
        valid_stage "$stage"
        : "${PAID_EOS_FORMAL_SHA:?awaiting confirmed formal SHA}"
        setup; scratch_env "$lane"
        got=$(sha256sum "$stage/source/$sub/llada_paid_eos_formal.py" | cut -d' ' -f1)
        [[ "$got" == "$PAID_EOS_FORMAL_SHA" ]] || die 66 "formal module sha drift"
        env CUDA_VISIBLE_DEVICES= "$py" -B -m "$modformal" preflight --lane "$lane" \
            --samples "$samples" --reference "$reference" --root "$stage/source" >/dev/null
        binding; locks_ok
        mapfile -t lk < <(lock_paths)
        exec 9<"${lk[0]}"; flock -n 9 || { printf 'BUSY gpu-a%s\n' "$idx" >&2; exit 75; }
        exec 8<"${lk[1]}"; flock -n 8 || { printf 'BUSY formal-%s\n' "$lane" >&2; exit 75; }
        if [ "${#lk[@]}" -ge 3 ]; then
            exec 7<"${lk[2]}"; flock -n 7 || { printf 'BUSY full-admission-a%s\n' "$idx" >&2; exit 75; }
        fi
        idle3 || { printf 'BUSY %s\n' "$lane" >&2; exit 75; }
        export CUDA_VISIBLE_DEVICES="$uuid"
        printf 'STARTFORMAL lane=%s gpu=%s idx=%s pid=%s utc=%s\n' \
            "$lane" "$uuid" "$idx" "$$" "$(date -u +%FT%TZ)" >&2
        exec "$py" -Bu -m "$modformal" run --lane "$lane" --samples "$samples" \
            --reference "$reference" --checkpoint "$ckpt" --root "$stage/source"
        ;;
    relayformal)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}; archive=${4:?n164 archive}
        valid_stage "$stage"; valid_archive "$archive"
        : "${PAID_EOS_FORMAL_SHA:?awaiting confirmed formal SHA}"
        dir=$archive/$lane
        "${n[@]}" -n "umask 077; mkdir '$dir'"
        set +e
        "${a[@]}" -n "PAID_EOS_FORMAL_SHA='$PAID_EOS_FORMAL_SHA' bash '$stage/source/$sub/llada_paid_eos_a.sh' workerformal '$lane' '$stage'" |
            "${n[@]}" "umask 077; set -C; cat > '$dir/stdout.jsonl'"
        status=("${PIPESTATUS[@]}")
        set -e
        "${n[@]}" -n "umask 077; set -C; printf '%s\n' '${status[*]}' > '$dir/exit'"
        [[ "${status[*]}" == '0 0' ]] || die 1 "$lane workerformal/relay exit: ${status[*]}"
        "${n[@]}" "python3 - '$dir/stdout.jsonl' '$lane' '$formal_cases'" <<'PY'
import json, sys
rows = [json.loads(x) for x in open(sys.argv[1], "rb") if x.strip()]
lane, want = sys.argv[2], int(sys.argv[3])
kinds = [r.get("kind") for r in rows]
assert kinds.count("registration") == 1 and kinds.count("start") == 1, kinds
assert kinds.count("case") == want and kinds.count("complete") == 1, kinds
assert kinds[0] == "registration" and kinds[1] == "start" and kinds[-1] == "complete", kinds
for r in (x for x in rows if x.get("kind") == "case"):
    S, P, c = r["S"], r["paid"], r["checks"]
    print("%s idx=%d S F=%d Q=%d | paid F=%d Q=%d | trig=%s sigF=%s pay=%dF/%dQ N=%d correct=%s same=%s"
          % (lane, r["index"], S["F"], S["Q"], P["F"], P["Q"], c["triggered"],
             c["signal_F"], c["pay_F"], c["pay_Q"], P["N"], P["correct"], c["same_ids"]))
PY
        ;;
    deploysmall)
        local_sub=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
        local_root=$(cd "$local_sub/../../../.." && pwd)
        read -r -a sf <<< "$small_files"
        for f in "${sf[@]}"; do [[ -s "$local_sub/$f" ]] || die 66 "Missing $local_sub/$f"; done
        [[ -s "$local_root/tools/frozen90_six_shards.py" ]] || die 66 "Missing six-shard tool"
        small_sha=$(sha256sum "$local_sub/llada_paid_eos_small_formal.py" | cut -d' ' -f1)
        six_sha=$(sha256sum "$local_root/tools/frozen90_six_shards.py" | cut -d' ' -f1)
        stage=$("${a[@]}" -n "set -eu; test \"\$(hostname -s)\" = n1; test \"\$(stat -f -c %T /dev/shm)\" = tmpfs; test -r '$ready/source.sha256'; umask 077; mktemp -d /dev/shm/llada-paid-eos-a.XXXXXXXX")
        valid_stage "$stage"
        printf 'Staged path: %s\n' "$stage" >&2
        tar -C "$local_sub" -cf - "${sf[@]}" |
            "${a[@]}" "set -eu; umask 077; cp -as '$ready/source' '$stage/source'; cd '$stage/source/$sub'
                for f in ${sf[*]}; do test ! -e \"\$f\" && test ! -L \"\$f\" || exit 73; done
                tar --keep-old-files -xf -"
        "${a[@]}" -n "set -eu; test \"\$(sha256sum '$stage/source/$sub/llada_paid_eos_small_formal.py' | cut -d' ' -f1)\" = '$small_sha'; test \"\$(sha256sum '$stage/source/$sub/llada_fixed_eos.py' | cut -d' ' -f1)\" = 'ba7565fc03eeb96090ddd5ebc61d87ea40d2adee5dca65cdf54cc893191ff08e'; test \"\$(sha256sum '$stage/source/$sub/llada_eos_frontier.py' | cut -d' ' -f1)\" = '3b6ca8f67db6c4cefd6b7b34014d30063b47e27770c04d8b1086fc2151d6c966'; test \"\$(sha256sum '$stage/source/tools/frozen90_six_shards.py' | cut -d' ' -f1)\" = '$six_sha'"
        "${a[@]}" -n "set -eu; cd '$stage/source'; sha256sum ${sf[*]/#/$sub/} tools/frozen90_six_shards.py > '$stage/overlay.sha256'"
        printf '%s\n' "$stage"
        ;;
    checksmall)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        "${a[@]}" -n "bash '$stage/source/$sub/llada_paid_eos_a.sh' remote-checksmall '$stage'"
        ;;
    remote-checksmall)
        stage=${2:?A800 stage}
        valid_stage "$stage"
        setup
        (cd "$ready/source" && sha256sum --quiet -c "$ready/source.sha256")
        sha256sum --quiet -c "$stage/overlay.sha256"
        env CUDA_VISIBLE_DEVICES= "$py" -B - "$samples" "$stage/source" <<'PY'
import sys
from pathlib import Path
import torch
root = Path(sys.argv[2]); sys.path.insert(0, str(root))
from bdlm_serving.evaluation import frozen90
from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_small_formal as r
tasks = frozen90.load_tasks(Path(sys.argv[1]))
seen = []
for half in (0, 1):
    idx = r.half_indices(tasks, half)
    comp = r.composition(tasks, idx)
    assert len(idx) == 45, comp
    assert all(v["cases"] == 15 and v["original"] == 5 and v["new"] == 10
               for v in comp.values()), comp
    seen += idx
assert sorted(seen) == list(range(90)) and len(set(seen)) == 90
for lane in ("A0", "A1", "A2", "A3"):
    print("PLAN", lane, r.LANE_PLAN[lane])
assert not torch.cuda.is_initialized()
print("SMALL PLAN OK")
PY
        for lane in A0 A1 A2 A3; do
            select_lane "$lane"; binding; locks_ok
            idle3 || die 75 "BUSY $lane"
            printf 'Ready %s idx=%s %s\n' "$lane" "$idx" "$uuid"
        done
        cat "$stage/overlay.sha256"
        ;;
    workersmall)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}
        valid_stage "$stage"; small_plan
        setup; scratch_env "$lane"
        env CUDA_VISIBLE_DEVICES= "$py" -B -m "$modsmall" preflight --lane "$lane" \
            --tier "$tier" --half "$half" --samples "$samples" \
            --reference "$reference" --root "$stage/source" >/dev/null
        binding; locks_ok
        mapfile -t lk < <(lock_paths)
        exec 9<"${lk[0]}"; flock -n 9 || { printf 'BUSY gpu-a%s\n' "$idx" >&2; exit 75; }
        exec 8<"${lk[1]}"; flock -n 8 || { printf 'BUSY formal-%s\n' "$lane" >&2; exit 75; }
        if [ "${#lk[@]}" -ge 3 ]; then
            exec 7<"${lk[2]}"; flock -n 7 || { printf 'BUSY full-admission-a%s\n' "$idx" >&2; exit 75; }
        fi
        idle3 || { printf 'BUSY %s\n' "$lane" >&2; exit 75; }
        export CUDA_VISIBLE_DEVICES="$uuid"
        printf 'STARTSMALL lane=%s tier=%s half=%s gpu=%s idx=%s pid=%s utc=%s\n' \
            "$lane" "$tier" "$half" "$uuid" "$idx" "$$" "$(date -u +%FT%TZ)" >&2
        exec "$py" -Bu -m "$modsmall" run --lane "$lane" --tier "$tier" --half "$half" \
            --samples "$samples" --reference "$reference" --checkpoint "$ckpt" \
            --root "$stage/source"
        ;;
    relaysmall)
        select_lane "${2:?lane}"
        stage=${3:?A800 stage}; archive=${4:?n164 archive}
        valid_stage "$stage"; valid_archive "$archive"; small_plan
        dir=$archive/$lane
        "${n[@]}" -n "umask 077; mkdir '$dir'"
        set +e
        "${a[@]}" -n "bash '$stage/source/$sub/llada_paid_eos_a.sh' workersmall '$lane' '$stage'" |
            "${n[@]}" "umask 077; set -C; cat > '$dir/stdout.jsonl'"
        status=("${PIPESTATUS[@]}")
        set -e
        "${n[@]}" -n "umask 077; set -C; printf '%s\n' '${status[*]}' > '$dir/exit'"
        [[ "${status[*]}" == '0 0' ]] || die 1 "$lane workersmall/relay exit: ${status[*]}"
        "${n[@]}" "python3 - '$dir/stdout.jsonl' '$lane' '$tier' '$half' '$small_cases'" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); lane, tier, half, want = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
rows = [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
kinds = [r.get("kind") for r in rows]
assert kinds.count("registration") == 1 and kinds.count("start") == 1, kinds
assert kinds.count("case") == want and kinds.count("complete") == 1, (lane, kinds)
assert kinds[0] == "registration" and kinds[1] == "start" and kinds[-1] == "complete", kinds
cases = [r for r in rows if r.get("kind") == "case"]
agg = dict(cases=len(cases), correct=sum(bool(r["paid"]["correct"]) for r in cases),
           S_F=sum(r["S"]["F"] for r in cases), S_Q=sum(r["S"]["Q"] for r in cases),
           paid_F=sum(r["paid"]["F"] for r in cases), paid_Q=sum(r["paid"]["Q"] for r in cases),
           triggered=sum(bool(r["checks"]["triggered"]) for r in cases),
           same_ids=sum(bool(r["checks"]["same_ids"]) for r in cases),
           settle_F=sum(r["checks"]["pay_F"] for r in cases),
           settle_Q=sum(r["checks"]["pay_Q"] for r in cases))
agg["saves_F"] = agg["S_F"] - agg["paid_F"]; agg["saves_Q"] = agg["S_Q"] - agg["paid_Q"]
reg = [r for r in rows if r.get("kind") == "registration"][0]
seal = dict(schema="llada-paid-eos-small-formal-seal-v1", lane=lane, tier=tier,
            half=half, offer=reg["offer"], protocol=reg["protocol"],
            indices=reg["indices"], composition=reg["composition"],
            source=reg["source"], files=reg["files"], cases=agg,
            case_hashes=[r["hash"] for r in cases])
(p.parent / "SEAL.json").write_text(json.dumps(seal, indent=2) + "\n")
print("SEAL", lane, tier, "half", half, json.dumps(agg))
for r in cases:
    c = r["checks"]
    print("%s idx=%d S F=%d Q=%d | paid F=%d Q=%d | trig=%s sigF=%s pay=%dF/%dQ N=%d correct=%s same=%s"
          % (lane, r["index"], r["S"]["F"], r["S"]["Q"], r["paid"]["F"], r["paid"]["Q"],
             c["triggered"], c["signal_F"], c["pay_F"], c["pay_Q"], r["paid"]["N"],
             r["paid"]["correct"], c["same_ids"]))
PY
        ;;
    *)
        die 64 'usage: deploy|deployformal|deploysmall | preflight | check|checkformal|checksmall <stage> | archive-init | relay|relayformal|relaysmall <lane> <stage> <archive>'
        ;;
esac
