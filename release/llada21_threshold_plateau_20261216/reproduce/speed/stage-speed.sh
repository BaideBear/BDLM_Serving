#!/usr/bin/env bash
# Build an isolated copy of the main-table LLaDA 2.1 runtime with the six-threshold switch.
set -euo pipefail
umask 077
stage=$1
margin=$2
python=$3
cd "$stage"
test -f "$margin/margin.ready"
mkdir current
cp -a --reflink=auto "$(readlink -f "$margin/current")/." current/
cp "$margin/optimized.env" .
"$python" patch-threshold.py "$stage/current"
(cd current && sha256sum --check --status compiled-cpu/checksums.sha256)
"$python" -m py_compile current/release/quality_recovery_20261211/llada.py \
    current/bdlm_serving/runtime/mixedq_llada_v1.py current/experiments/t2t/serving_slots/ordered_p/llada_fixed_request.py
bash -n run-threshold-case.sh
bash -n run-threshold-lane.sh
sha256sum current/release/quality_recovery_20261211/llada.py current/bdlm_serving/runtime/mixedq_llada_v1.py \
    current/experiments/t2t/serving_slots/ordered_p/llada_fixed_request.py run-threshold-{case,lane}.sh > ablation-code.sha256
grep -c 'BDLM_ABLATION_HEADROOM_PERCENT' current/release/quality_recovery_20261211/llada.py
touch threshold.ready
