#!/usr/bin/env bash
# Read-only preflight. Run from a clone with the frozen tag and SSH access to n164.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
tag=mixedq-llada-edge-r2-20261206
commit=f632bffd1ea4ee3062a0778afe0d9ca7d81c75f2
archive=refs/heads/archive/$tag
root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
dir=experiments/fixed_batch_edge
test "$(git rev-parse "$tag^{commit}")" = "$commit"
refs=$(git ls-remote git@github.com:BaideBear/BDLM_Serving.git "$archive" "refs/tags/$tag^{}")
for ref in "$archive" "refs/tags/$tag^{}"; do
    grep -Fxq "$commit"$'\t'"$ref" <<<"$refs"
done
git show "$commit:$dir/run-code.sha256" | ssh n164 "cd '$root/fixed-batch-edge-r2-code' && sha256sum -c -"
git show "$commit:$dir/cluster-inputs.sha256" | ssh n164 "cd '$root' && sha256sum -c -"
expected=$(mktemp)
trap 'rm -f "$expected"' EXIT
git show "$commit:$dir/audit.json" > "$expected"
git show "$commit:$dir/audit.py" | ssh n164 "python3 - '$root'" | cmp "$expected" -
printf 'Verified frozen code, dependencies, and 10 original FIFO runs at %s\n' "$commit"
