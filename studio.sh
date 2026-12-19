#!/bin/bash
# Local Studio and shared model API. Pass --local for loopback only.
set -euo pipefail
umask 077
ulimit -c 0
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
envdir="$root/.deps/media-env"
py="$envdir/bin/python"
wan="$root/.deps/media-research/shuttrr"
rev=22a8b6c0a2577c2caa465790b948eb7c74da76d6

case "${1:-serve}" in
  key) exec "$root/run.sh" "$@" ;;
  install)
    # Media workers share the chat lock even before any chat weights are installed.
    mkdir -p "$root/.deps/research"
    if [ ! -x "$py" ]; then
      uv venv --python python3.12 "$envdir"
    fi
    uv pip install --python "$py" --only-binary :all: -r "$root/tools/media-requirements.txt"
    exit 0 ;;
  install-video)
    if [ ! -d "$wan/.git" ]; then
      mkdir -p "$root/.deps/media-research"
      git clone --no-checkout --filter=blob:none https://github.com/sarthakrawool/shuttrr.git "$wan"
      git -C "$wan" checkout --detach "$rev"
    fi
    if [ "$(git -C "$wan" rev-parse HEAD)" != "$rev" ]; then
      echo "Expected Shuttrr $rev in $wan. Existing checkout left unchanged." >&2
      exit 1
    fi
    exec python3 -B "$root/tools/media_download.py" ;;
  install-nexora)
    exec python3 -B "$root/tools/media_download.py" --nexora ;;
  serve)
    if [ "$#" -gt 0 ]; then shift; fi ;;
esac

if [ ! -x "$py" ]; then
  echo "Run ./studio.sh install first, or ./run.sh qwen for the coding-only server." >&2
  exit 1
fi
exec "$py" -B "$root/tools/media_server.py" "$@"
