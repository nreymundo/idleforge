#!/usr/bin/env bash
set -euo pipefail
if (( $# != 5 )) || [[ ! $2 =~ ^[0-9a-f]{40}$ || ! $5 =~ ^[0-9a-f]{64}$ || /$4/ == */../* ]]; then
    echo "usage: $0 REPO REVISION SOURCE MODEL_SUBDIR SHA256" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
[ "${REQUIRE_MODEL_MOUNT:-1}" = 0 ] || mountpoint -q "$root/models" || { echo 'Mount models first' >&2; exit 1; }
dir=$root/models/$4
mkdir -p "$dir"
file=$dir/${3##*/}
exec 9<"$dir"
flock 9
sha=$5
verify() { printf '%s  %s\n' "$sha" "$1" | sha256sum -c -; }
if [[ -e $file ]]; then
    verify "$file"
    exit
fi
curl -fLsS --retry 5 --connect-timeout 20 --continue-at - \
    "https://huggingface.co/$1/resolve/$2/$3" -o "$file.part"
if ! verify "$file.part"; then
    mv "$file.part" "$file.bad.$$"
    exit 1
fi
mv -n "$file.part" "$file"
