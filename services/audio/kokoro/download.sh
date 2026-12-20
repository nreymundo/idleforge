#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)
[ "${REQUIRE_MODEL_MOUNT:-1}" = 0 ] || mountpoint -q "$root/models" || {
    echo 'Mount models before downloading Kokoro.' >&2
    exit 1
}
dest=$root/models/audio/tts/Kokoro
mkdir -p "$dest"

exec docker run --rm --name "idleforge-download-kokoro-$$" --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$dest,target=/download" --workdir /download \
    --entrypoint /bin/sh \
    curlimages/curl@sha256:7e4453d5b75226300a567e6b7b865d8c0da503d1550bbf5cd57849d69c8d9d4c -eu -c '
        file=kokoro-82m-multilingual-q8_0.gguf
        digest=c6864b5b66e94c83b94c45ad71f6cd1a445f25db19cfc0e59de28c694424ab18
        revision=d10b30545a7488e023baf7e34833c26a431734d7
        if [ -f "$file" ] && printf "%s  %s\n" "$digest" "$file" | sha256sum -c -; then
            exit 0
        fi
        tmp=$(mktemp "./$file.XXXXXX")
        trap '\''rm -f "$tmp"'\'' EXIT
        trap '\''exit 1'\'' HUP INT TERM
        curl --fail --location --silent --show-error --output "$tmp" \
            "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/$revision/Kokoro-82M-GGUF/$file"
        printf "%s  %s\n" "$digest" "$tmp" | sha256sum -c -
        chmod 644 "$tmp"
        mv -f "$tmp" "$file"
    '
