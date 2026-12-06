#!/usr/bin/env bash
# Fetch one sealed cell and, when available, its matched zero-margin comparison.
set -euo pipefail
[[ $# == 2 && $1 =~ ^(0|10|20|30)$ && $2 =~ ^(2|4|8|16|32|64)$ ]] ||
    { echo 'usage: bash fetch_margin.sh PERCENT BS' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
archive="$here/../../archive/gemma-serving-fifo"
temp=$(mktemp -d "$archive/.fetch-XXXXXXXX")
trap 'rm -f "$temp/cell" "$temp/pair"; rmdir "$temp"' EXIT
pct=$1
bs=$2

collect() {
    # All arguments are constrained above. The remote auditor, not this
    # transport, checks run seals and reconciles the raw ledgers.
    ssh -o BatchMode=yes n164 "set -eu
R=/data1/project_data/gx-erqw-20261123
D=\$R/runtime/mixedq-srt-1201
cd \"\$D/gemma-serving-quoted-v2\"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=\"\$PWD:\$D/sglang-gemma-index-slots-1203-v1/python:\$R/runtime/diffusiongemma-native-20261125/deps:/data1/project_data/gx-loopep-20261119/fastenv/lib/python3.12/site-packages\"
exec \"\$D/venv/bin/python\" - \"\$D\" \"\$R/runtime/response-extension-20261201/samples.json\" \"\$R/models/diffusiongemma-cd40195\" $*" < "$here/collect_margin.py"
}

install_receipt() {
    if [[ -f $2 ]]; then
        cmp -s "$1" "$2" || { echo "Archived receipt differs: $2" >&2; return 1; }
    else
        # Same filesystem: publish without replacing existing evidence.
        ln "$1" "$2"
    fi
}

collect --pct "$pct" --bs "$bs" > "$temp/cell"
if [[ ! -s $temp/cell ]]; then
    echo "No sealed result: $pct% BS$bs"
    exit 0
fi
install_receipt "$temp/cell" "$archive/mixedq-h$pct-bs$bs.jsonl"
if [[ $pct != 0 ]]; then
    collect --pct 0 "$pct" --bs "$bs" --paired > "$temp/pair"
    if [[ -s $temp/pair ]]; then
        install_receipt "$temp/pair" "$archive/diagnostics/headroom-0-$pct-bs$bs.json"
    fi
fi
echo "Verified: $pct% BS$bs"
