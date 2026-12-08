#!/usr/bin/env bash
set -euo pipefail
source_dir=$(realpath "${1:?private scorer only directory}")
task=${2:?judge}
[[ "$task" == humaneval || "$task" == mbpp ]]
ulimit -v 1048576 -f 16384 -n 64 -t 180
exec timeout -k 10s 900s env -i /usr/bin/bwrap --unshare-all --new-session \
    --die-with-parent --cap-drop ALL \
    --ro-bind /usr /usr --ro-bind-try /lib /lib --ro-bind-try /lib64 /lib64 \
    --proc /proc --dev /dev --tmpfs /tmp --chdir /tmp \
    --ro-bind "$source_dir" /evalsrc \
    /usr/bin/python3 -B /evalsrc/score_code.py "$task"
