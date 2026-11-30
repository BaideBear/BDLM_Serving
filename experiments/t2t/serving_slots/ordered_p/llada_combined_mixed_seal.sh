#!/usr/bin/env bash
# CPU only, single publication, no GPU commands or launch/retry path.
set -eu -o pipefail
umask 077
base=/data1/project_data/gx-erqw-20261123
root=$base/results/ordered-mask-right-prefix-1130-v1
here=${1:?audit directory}
[[ "$here" == "$root"/llada-combined-audit.* && $(realpath "$here") == "$here" ]]
old=$root/llada-combined.HmQoyexi
new=$root/llada-combined.ptNGgTLx
h=$root/llada-combined-move-H4.Eh3Bii1h
cd "$here/source"
exec 9>>"$here/seal.lock"
flock -n 9 || exit 75
[[ ! -e "$here/compact.json" && ! -e "$here/seal.pid" ]]
echo "$$" > "$here/seal.pid"
trap 'echo "$?" > "$here/seal.exit"' EXIT
export CUDA_VISIBLE_DEVICES= TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$base/results/llada-frontier-window-q16-half-plan84-v1:$base/runtime/formal90-7a38ffc/src:$base/runtime/fixed-baseline-deps"
py=$base/runtime/venv/bin/python
mod=experiments.t2t.serving_slots.ordered_p
wait_for() {
    local file=$1 expected=$2
    until [[ -s $file ]]; do sleep 15; done
    [[ $(cat "$file") == "$expected" ]] || { echo "nonzero receipt: $file" >&2; exit 1; }
}
for s in "$here" "$old/verify" "$new/verify" "$h"; do
    (cd "$s/source"; sha256sum --strict --quiet -c ../source.sha256)
done
(cd "$h/source"; sha256sum --strict --quiet -c ../overlay.sha256)
sha256sum --strict --quiet -c ../auditor.sha256
wait_for "$h/H4/supervisor.exit" 0
"$py" -B -m "$mod.llada_combined_mixed_audit" h4 "$old" "$new" "$h" > "$here/h4.tmp"
ln "$here/h4.tmp" "$here/h4.json"
for l in A2 A3; do wait_for "$new/$l/exit" '0 0 0'; done
"$py" -B -m "$mod.llada_combined_mixed_audit" all "$old" "$new" "$h" > "$here/panel.tmp"
ln "$here/panel.tmp" "$here/panel.json"
"$py" -B -m "$mod.llada_combined_compact" "$here/panel.json" > "$here/compact.tmp"
ln "$here/compact.tmp" "$here/compact.json"
(cd "$here"; sha256sum h4.json panel.json compact.json > receipts.sha256)
