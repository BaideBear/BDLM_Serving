#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || -z "$1" || "$1" == -* ]]; then
    printf 'Usage: %s NEW_CHECKOUT_PATH\n' "$0" >&2
    exit 2
fi

destination=$1
if [[ -e "$destination" || -L "$destination" ]]; then
    printf 'Destination already exists: %s\n' "$destination" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
patch="$here/0001-bdlm-mixedq-p0-hook.patch"
tag=v0.5.6.post2
pin=5c8bd8b51b53b9b39eb1edec582ee43b21002106
branch=bdlm-mixedq-p0

git clone --depth 1 --branch "$tag" https://github.com/sgl-project/sglang.git "$destination"
actual=$(git -C "$destination" rev-parse HEAD)
if [[ "$actual" != "$pin" ]]; then
    printf 'Tag %s resolved to %s; expected %s. Patch not applied.\n' "$tag" "$actual" "$pin" >&2
    exit 1
fi

git -C "$destination" switch -c "$branch"
git -C "$destination" apply --check --whitespace=error-all "$patch"
git -C "$destination" apply --whitespace=error-all "$patch"
git -C "$destination" diff --check
printf 'Applied the hook as uncommitted changes on %s at %s.\n' "$branch" "$pin"
