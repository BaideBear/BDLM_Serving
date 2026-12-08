#!/usr/bin/env bash
# Copy only receipts and manifests into a temporary local directory.
set -euo pipefail
umask 077
infer=${1:?n164 inference root}
score=${2:?n32 scoring root}
out=${3:?local report output directory}
shift 3
[[ "$infer" =~ ^/[A-Za-z0-9_/-]+$ && "$score" =~ ^/[A-Za-z0-9_/-]+$ ]]
repo=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT
mkdir "$tmp/runs"

# A score copied first cannot be newer than the later inference snapshot.
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes n32 \
    "tar -C '$score' -cf - out manifests gsm8k/manifest.json" |
    tar -m -C "$tmp" -xf -
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes n164 \
    "cd '$infer/runs' && find . -type f -name '*.verified.json' -print0 | tar -cf - --null -T -" |
    tar -m -C "$tmp/runs" -xf -

cd "$repo"
python3 -B -m release.fixed_quality.report \
    --runs "$tmp/runs" --scores "$tmp/out" --manifests "$tmp" --out "$out" "$@"
