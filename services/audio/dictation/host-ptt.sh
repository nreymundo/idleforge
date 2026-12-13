#!/bin/sh
set -eu

case "$#:$*" in
    '2:press raw'|'2:press clean'|'2:release raw'|'2:release clean') ;;
    *) echo 'usage: host-ptt.sh press|release raw|clean' >&2; exit 2 ;;
esac

socket=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/ai-dictation/control.sock
if [ "$1" = press ]; then
    exec curl -q --silent --show-error --fail --noproxy '*' --max-time 2 \
        --unix-socket "$socket" -X POST "http://localhost/$1/$2"
fi

# Only update the desktop clipboard after a successful, nonempty reply.
text=$(curl -q --silent --show-error --fail --noproxy '*' --max-time 155 \
    --unix-socket "$socket" -X POST "http://localhost/$1/$2")
if [ -n "$text" ]; then
    printf '%s' "$text" | wl-copy --type 'text/plain;charset=utf-8'
fi
