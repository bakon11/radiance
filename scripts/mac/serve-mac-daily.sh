#!/usr/bin/env bash
# serve-mac-daily.sh [PORT] -- run the installed Mac radiance with deploy/mac/mac-daily.yaml.
# Builds nothing, installs nothing. Default port 8000 (the daily port); pass 8020 for a test serve.
# RADIANCE_BIN overrides the binary (default: the Mac build tree's bin/radiance).
set -euo pipefail
PORT="${1:-8000}"
case "$PORT" in (*[!0-9]*|'') echo "usage: $0 [PORT]" >&2; exit 2;; esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="${RADIANCE_BIN:-$HOME/ai/src/radiance-mac/build/bin/radiance}"
CFG="$ROOT/deploy/mac/mac-daily.yaml"
# server.api-key-env: the TF key file Hermes already sends
RADIANCE_API_KEY="${RADIANCE_API_KEY:-$(cat "$HOME/ai/secrets/omlx_api_key")}"
export RADIANCE_API_KEY
TMP="$(mktemp "${TMPDIR:-/tmp}/radiance-mac-daily.XXXXXX")"   # macOS mktemp wants the Xs last
trap 'rm -f "$TMP"' EXIT
# radiance takes only --config, so the port is substituted into a throwaway copy.
sed -E "s/^([[:space:]]*)port: [0-9]+/\1port: ${PORT}/" "$CFG" > "$TMP"
"$BIN" --config "$TMP"
