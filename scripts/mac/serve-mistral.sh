#!/usr/bin/env bash
# serve-mistral.sh [PORT] -- run a Mac build with deploy/mac/mistral5-nano.yaml.
# Builds nothing, installs nothing. Default port 8020 (test serve; daily is 8000).
# RADIANCE_BIN overrides the binary (default: the build tree's bin/radiance).
set -euo pipefail
PORT="${1:-8020}"
case "$PORT" in (*[!0-9]*|'') echo "usage: $0 [PORT]" >&2; exit 2;; esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN="${RADIANCE_BIN:-$HOME/ai/src/radiance-mac/build/bin/radiance}"
CFG="$ROOT/deploy/mac/mistral5-nano.yaml"
TMP="$(mktemp "${TMPDIR:-/tmp}/radiance-mistral.XXXXXX")"
trap 'rm -f "$TMP"' EXIT
# radiance takes only --config, so the port is substituted into a throwaway copy.
sed -E "s/^([[:space:]]*)port: [0-9]+/\1port: ${PORT}/" "$CFG" > "$TMP"
"$BIN" --config "$TMP"
