#!/usr/bin/env bash
# Build the strict CSV, HTML report and audit from a completed remote sweep.
#
#   build_artifacts.sh REMOTE_EXPERIMENT_ROOT LEGACY_SHAREGPT_SPEED_DIR OUTPUT_DIR
set -euo pipefail
root=${1:?remote experiment root}
legacy=${2:?legacy ShareGPT TP2 speed directory}
out=${3:?absolute output directory}
code=$root/code
[[ "$out" == /* ]]
mkdir -p "$out"

cd "$code"
python3 -m release.tp2_20261217.collect_all \
    "$root/sweeps-v1" "$legacy/results.csv" "$out/tp2-speed-results.csv" --strict
cp "$root/zero-headroom-ab-summary.csv" "$out/zero-headroom-ab-summary.csv"
sed -i 's/\r$//' "$out/tp2-speed-results.csv" "$out/zero-headroom-ab-summary.csv"
python3 -m release.tp2_20261217.report \
    "$out/tp2-speed-results.csv" "$out/results.html" \
    "$out/zero-headroom-ab-summary.csv"
python3 -m release.tp2_20261217.verify_speed \
    "$out/tp2-speed-results.csv" "$legacy" "$root/sweeps-v1" \
    "$out/zero-headroom-ab-summary.csv" \
    > "$out/audit.json"
(
    cd "$out"
    sha256sum tp2-speed-results.csv zero-headroom-ab-summary.csv results.html audit.json > SHA256SUMS
)
