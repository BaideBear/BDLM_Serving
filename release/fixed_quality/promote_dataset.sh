#!/usr/bin/env bash
# n164: publish a complete staged dataset once both writers have exited.
set -euo pipefail
umask 077
root=${1:?official root}
stage=${2:?staged root}
model=${3:?llada or sdar}
dataset=${4:?dataset}
shift 4
[[ "$root" =~ ^/[A-Za-z0-9_/-]+$ && "$stage" =~ ^/[A-Za-z0-9_/-]+$ &&
   "$root" != "$stage" && $(dirname "$root") == "$(dirname "$stage")" &&
   "$model" =~ ^(llada|sdar)$ && "$dataset" =~ ^(gsm8k|humaneval|mbpp|ifeval)$ &&
   $# -ge 1 ]]

for lane in "$@"; do
    [[ "$lane" =~ ^[A-Za-z0-9_-]+$ ]]
    if tmux has-session -t "=$lane" 2>/dev/null; then
        echo "Writer still active: $lane" >&2
        exit 1
    fi
done

runtime=$(dirname "$root")
py=$runtime/mixedq-srt-1201/venv/bin/python
verify=$root/control/release/fixed_quality/verify_cell.py
workload=$runtime/other-eval-sdar-LIk9JJFs/manifests/$dataset.json
if [[ "$dataset" == gsm8k ]]; then
    workload=$runtime/gsm8k-release-inputs-20261207-kf356bf1/manifest.json
fi
src=$stage/runs/$model/$dataset
dest=$root/runs/$model/$dataset
saved=$stage/verified-before-promotion/$model/$dataset
arms=(q4 q8 q16 q32 q32-2b)

[[ -d "$src" && ! -L "$src" && -d "$dest/q4" && ! -L "$dest" && ! -L "$dest/q4" ]]
[[ $(find "$dest" -mindepth 1 -printf '%P\n') == q4 ]]
[[ $(stat -c %d "$src") == "$(stat -c %d "$dest")" ]]
for arm in "${arms[@]}"; do
    [[ -s "$src/$arm.verified.json" ]]
    expected=$(<"$src/$arm.verified.json")
    actual=$("$py" "$verify" "$model" "$arm" "$workload" "$src/$arm")
    if [[ "$expected" != "$actual" ]]; then
        echo "Staged receipt changed during verification: $arm" >&2
        exit 1
    fi
done

mkdir -p "$(dirname "$saved")"
mkdir "$saved"
for arm in "${arms[@]}"; do
    mv -- "$src/$arm.verified.json" "$saved/"
done
# Only the empty reservation may be replaced; publish no stale receipt paths.
rmdir -- "$dest/q4"
mv -T -- "$src" "$dest"
for arm in "${arms[@]}"; do
    "$py" "$verify" "$model" "$arm" "$workload" "$dest/$arm"
done
