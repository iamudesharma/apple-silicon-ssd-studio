#!/bin/bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"

case "${1:-}" in
  opencode)
    shift
    # Keep the caller's working directory so OpenCode opens their project.
    export OPENCODE_CONFIG="$root/examples/opencode.qwen4-mac.json"
    exec opencode --model qwen4mac/qwen4-35b-a3b "$@"
    ;;
  key)
    if [ "$#" -ne 1 ]; then echo "Usage: ./run.sh key" >&2; exit 2; fi
    exec python3 -B "$root/tools/qwen_api.py" --print-key
    ;;
  qwen)
    # Original coding-only server, independent of all media dependencies.
    shift
    umask 077
    exec python3 -B "$root/tools/qwen_api.py" "$@"
    ;;
  *)
    # Retain the original Qwen long-context configuration. Inkling uses its
    # separately validated default. Later per-model overrides take precedence.
    exec "$root/studio.sh" serve --qwen4-ctx 204800 --qwen4-metal-mib 7680 "$@"
    ;;
esac
