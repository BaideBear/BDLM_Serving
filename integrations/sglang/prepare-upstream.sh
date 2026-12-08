#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || -z "$1" || "$1" == -* ]]; then
    printf 'Usage: %s NEW_CHECKOUT_PATH [LOCAL_PINNED_CHECKOUT]\n' "$0" >&2
    exit 2
fi

destination=$1
if [[ -e "$destination" || -L "$destination" ]]; then
    printf 'Destination already exists: %s\n' "$destination" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
patches=("$here/0001-bdlm-mixedq-p0-hook.patch" "$here/0002-bdlm-mixedq-transport.patch"
         "$here/0003-bdlm-mixedq-scheduler.patch" "$here/0004-bdlm-gemma-service.patch")
if [[ ${BDLM_MIXEDQ_GEMMA_EXPERTS:-} == sglang_fused_tanh ]]; then
    patches+=("$here/0005-bdlm-gemma-moe-tanh.patch")
fi
if [[ ${BDLM_MIXEDQ_GEMMA_FULL:-} == sglang_triton_compact ]]; then
    patches+=("$here/0006-bdlm-gemma-compact-q-tiles.patch")
fi
if [[ ${BDLM_MIXEDQ_GEMMA_INDEX_POOL:-} == 1 ]]; then
    patches+=("$here/0007-bdlm-gemma-slot-index-pool.patch")
fi
if [[ ${BDLM_MIXEDQ_LLADA_PREFILL_KV_ONLY:-} == 1 ]]; then
    patches+=("$here/0008-bdlm-llada-prefill-kv-only.patch")
fi
# Model-independent: a prompt-only wave projects one lm_head row per request.
patches+=("$here/0009-bdlm-prefill-last-logits.patch")
tag=v0.5.6.post2
pin=5c8bd8b51b53b9b39eb1edec582ee43b21002106
branch=bdlm-mixedq-transport

if [[ $# -eq 2 ]]; then
    git clone --no-local --no-checkout -- "$2" "$destination"
else
    git clone --depth 1 --branch "$tag" https://github.com/sgl-project/sglang.git "$destination"
fi
actual=$(git -C "$destination" rev-parse HEAD)
if [[ "$actual" != "$pin" ]]; then
    printf 'Checkout resolved to %s; expected %s. Patch not applied.\n' "$actual" "$pin" >&2
    exit 1
fi

git -C "$destination" switch -C "$branch" "$pin"
for patch in "${patches[@]}"; do
    git -C "$destination" apply --check --whitespace=error-all "$patch"
    git -C "$destination" apply --whitespace=error-all "$patch"
done
git -C "$destination" diff --check
printf 'Applied Mixed-Q service patches as uncommitted changes on %s at %s.\n' "$branch" "$pin"
