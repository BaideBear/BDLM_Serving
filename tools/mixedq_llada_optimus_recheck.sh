#!/usr/bin/env bash
# Separate an uninstrumented FIFO reference from synchronized forward diagnostics.
set -euo pipefail
umask 077
[[ $# == 3 ]] || { echo "usage: $0 RUN_ID {0|4} {check|run|replay|[check-]equal-q[8|32|128]}" >&2; exit 2; }
run=$1
export GPU=$2
mode=$3
[[ "$run" =~ ^[A-Za-z0-9][A-Za-z0-9_-]+$ ]]
case "$mode" in check|run|replay|check-equal-q|equal-q|check-equal-q128|equal-q128|check-equal-q8|equal-q8|check-equal-q32|equal-q32) ;; *) exit 2 ;; esac
root=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201
src=$root/scheduler-standalone-prefill-moe-1796398295
case "$GPU" in
  0) n=256; seed=20261206 ;;
  4) n=128; seed=20261204 ;;
  *) exit 2 ;;
esac
queue_card=$GPU
case "$mode" in
  *equal-q) n=256; seed=20261206; queue_card=0 ;;
  *equal-q128) n=128; seed=20261204; queue_card=4 ;;
  *equal-q8) n=8; seed=20261204; queue_card=4 ;;
  *equal-q32) n=32; seed=20261204; queue_card=4 ;;
esac
anchor_n=128
if [[ "$queue_card" == 0 ]]; then anchor_n=256; fi
lane=$root/$run-h$GPU

cd "$src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini
if [[ "$mode" == replay ]]; then
  [[ $(<"$lane/exit") == 0 ]]
  deps=/data1/project_data/gx-loopep-20261119/fastenv
  export MIXEDQ_PY="$root/venv/bin/python" SGLANG_CHECKOUT="$root/sglang-llada-prefill-kv-1204-v1"
  export PATH="$deps/bin:$PATH" PYTHONPATH="$src:$SGLANG_CHECKOUT/python:$deps/lib/python3.12/site-packages"
  export PYTORCH_ALLOC_CONF=expandable_segments:True MIXEDQ_ENTRY=tools.mixedq_decoder_grid BACKEND_TIMEOUT=850
  export DECODER_OPTIMUS_SHAPES="$lane/diagnostic/elastic/forward-shapes.json"
  export RESULT_DIR="$lane/replay" DECODER_REPEATS=12 DECODER_WARMUP=4
  CUDA_VISIBLE_DEVICES= "$MIXEDQ_PY" -B - "$DECODER_OPTIMUS_SHAPES" "$n" <<'PY'
from pathlib import Path
import sys

from tools.mixedq_decoder_grid import optimus_forward_profiles

profiles, _ = optimus_forward_profiles(Path(sys.argv[1]))
if len(profiles) != 8 or any(len(batch) != int(sys.argv[2]) for batch in profiles):
    raise SystemExit("unexpected number or occupancy of paired native workloads")
PY
  trap 'rc=$?; printf "%s\n" "$rc" > "$lane/replay-exit"' EXIT
  bash tools/mixedq_h800_screen.sh llada21
  exit 0
fi

export OPTIMUS_NATIVE_SOURCE="$root/optimus-t2t-ibs-7343a37-calibration-1204-v3"
export MIXEDQ_PY="$root/optimus-native-venv-7343a37-1204/bin/python"
export PYTHONPATH="$src:$OPTIMUS_NATIVE_SOURCE/engine:$OPTIMUS_NATIVE_SOURCE"
export WORKLOAD_CORPUS="${root%/*}/response-extension-20261201/samples.json"
export MIXEDQ_ENTRY=tools.mixedq_optimus_native BACKEND_TIMEOUT=850
export SCHEDULER_COHORT=extension90 SCHEDULER_SEED="$seed" OPTIMUS_ELASTIC_N="$n"
export OPTIMUS_PREFILL_ROWS=8192 OPTIMUS_FIFO_BACKLOG="$n"

sha256sum --check --quiet "$root/scheduler-tuned-runtime-rows-1796399624-optimus-h0/code.sha256"
CUDA_VISIBLE_DEVICES= "$MIXEDQ_PY" -B - "$root/scheduler-tuned-cap-abba-20261205-h$queue_card" "$anchor_n" <<'PY'
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

from bdlm_serving.runtime.mixedq_timedb import fingerprint
from tools.mixedq_scheduler32 import CAP, workload

source = Path(os.environ["OPTIMUS_NATIVE_SOURCE"])
case, = Path(sys.argv[1]).glob(f"1-q*/n{sys.argv[2]}/1-tuned_decoder_moe/environment.json")
env = json.loads(case.read_text())
corpus = Path(os.environ["WORKLOAD_CORPUS"])
seed, cohort = int(os.environ["SCHEDULER_SEED"]), os.environ["SCHEDULER_COHORT"]
prompts, _ = workload(corpus, Path(os.environ["CHECKPOINT"]), seed, cohort)
if (env["seed"], env["cohort"], env["cap"], env["queue_sha256"], env["corpus_sha256"]) != (
        seed, cohort, CAP, fingerprint(prompts), sha256(corpus.read_bytes()).hexdigest()):
    raise SystemExit("Optimus does not reproduce the registered SGLang input queue")
if (source/"upstream.commit").read_text().strip() != "7343a37b2a69337caa452f17b59727dc6665f039":
    raise SystemExit("unexpected Optimus source pin")
PY
printf 'GPU=%s n=%s FIFO seed=%s; mode=%s\n' "$GPU" "$n" "$seed" "$mode"
[[ "$mode" == run || "$mode" == equal-q* ]] || exit 0
mkdir "$lane"
trap 'rc=$?; printf "%s\n" "$rc" > "$lane/exit"' EXIT
OPTIMUS_FORWARD_PROFILE=0 OPTIMUS_FRAMEWORK_SHAPE_ROUNDS= OPTIMUS_ADMISSION_TRACE=0 \
  OPTIMUS_PLANNER_PROFILE=0 OPTIMUS_STEADY_WINDOWS=2 RESULT_DIR="$lane/reference" \
  bash tools/mixedq_h800_screen.sh elastic
[[ "$mode" == run ]] || exit 0
OPTIMUS_FORWARD_PROFILE=1 OPTIMUS_FRAMEWORK_SHAPE_ROUNDS="4 8 12 16 20 24 28 32" OPTIMUS_ADMISSION_TRACE=1 \
  OPTIMUS_PLANNER_PROFILE=1 OPTIMUS_STEADY_WINDOWS=4 RESULT_DIR="$lane/diagnostic" \
  bash tools/mixedq_h800_screen.sh elastic
