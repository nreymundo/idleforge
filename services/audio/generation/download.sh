#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
[ "${REQUIRE_MODEL_MOUNT:-1}" = 0 ] || mountpoint -q "$root/models" || {
    echo 'Mount models before downloading music and sound effects weights.' >&2
    exit 1
}

# ACE-Step 1.5: MIT. Stable Audio 3 SFX: Stability AI License and Gemma terms.
# https://huggingface.co/audio-cpp/audio.cpp-gguf#model-license-notes

download() {
    dest=$root/models/audio/$1
    mkdir -p "$dest"
    docker run --rm --name "idleforge-download-$1-$$" --user "$(id -u):$(id -g)" \
        --mount "type=bind,source=$dest,target=/download" --workdir /download \
        --entrypoint /bin/sh \
        curlimages/curl@sha256:7e4453d5b75226300a567e6b7b865d8c0da503d1550bbf5cd57849d69c8d9d4c -eu -c '
            path=$1
            digest=$2
            file=${path##*/}
            revision=d10b30545a7488e023baf7e34833c26a431734d7
            if [ -f "$file" ] && printf "%s  %s\n" "$digest" "$file" | sha256sum -c -; then
                exit 0
            fi
            tmp=$(mktemp "./$file.XXXXXX")
            trap '\''rm -f "$tmp"'\'' EXIT
            trap '\''exit 1'\'' HUP INT TERM
            curl --fail --location --silent --show-error --output "$tmp" \
                "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/$revision/$path"
            printf "%s  %s\n" "$digest" "$tmp" | sha256sum -c -
            chmod 644 "$tmp"
            mv -f "$tmp" "$file"
        ' sh "$2" "$3"
}

download music ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf \
    1f0015f81c10a1182531e6207c7aeaa060b8cad3470a2f88daa3cb74ed636e63
download effects Stable-Audio-3-Small-SFX-GGUF/stable-audio-3-small-sfx-q8_0.gguf \
    bfe435d2c5841868a7025433929ee250e51e491be369a279f341221539c71841
