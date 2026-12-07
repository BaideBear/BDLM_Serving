#!/usr/bin/env bash
# Complete the single stock-W2 path in recoverable shards; never rerun a
# completed shard or accept an incomplete/failed run as a gain-table input.
set -euo pipefail
umask 077
gpu=${1:?physical GPU}; pilot=${2:?completed single-question run}; prefix=${3:?output prefix}
[[ $gpu =~ ^(0|4)$ && $pilot == /* && $prefix == /* ]]
cd "${SDAR_ATLAS_SOURCE:?}"
py=${SDAR_RUNTIME:?}/venv/bin/python
audit() {
    local run=$1; shift
    "$py" -c 'import json,sys; j=json.load(open(sys.argv[1])); assert j["ok"] and j["holder_restored"] and j["kind"]=="stock-w2"' "$run/handoff.json"
    for i in "$@"; do
        "$py" -B -m experiments.sdar-serving.atlas_replay "$run/stock-w2" --index "$i"
    done
}
audit "$pilot" 0
for ((lo=1;lo<180;lo+=8)); do
    end=$((lo+7)); (( end < 180 )) || end=179
    ids=(); for ((i=lo;i<=end;i++)); do ids+=("$i"); done
    printf -v out '%s-%03d-%03d' "$prefix" "$lo" "$end"
    if [[ ! -e $out ]]; then
        bash experiments/sdar-serving/run_stock_w2.sh run "$gpu" "$out" "${ids[@]}"
    fi
    audit "$out" "${ids[@]}"
done
