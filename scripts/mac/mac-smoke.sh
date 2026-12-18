#!/usr/bin/env bash
# Mac gate step: the binary built on the Mac answers. Fails on ssh, missing binary or non-zero exit.
set -euo pipefail
MAC=${MAC_HOST:-hlabs@192.168.1.165}
KEY=${MAC_KEY:-$HOME/.ssh/id_ed25519_mac}
SRC=${MAC_SRC:-ai/src/radiance-mac}
ssh -i "$KEY" -o BatchMode=yes "$MAC" \
  "cd ~/$SRC && build/bin/radiance --help > /dev/null && echo radiance-on-mac-ok"
