#!/usr/bin/env bash
# Mac gate step: sync this tree to the Mac Studio and build it host-only there (Apple clang, make,
# no HIP). The Mac's build dir persists (~/ai/src/radiance-mac/build), so reruns are incremental.
# The Mac has no ninja and no nproc; cmake lives under ~/ai/tools/cmake/CMake.app.
set -euo pipefail
MAC=${MAC_HOST:-hlabs@192.168.1.165}
KEY=${MAC_KEY:-$HOME/.ssh/id_ed25519_mac}
SRC=${MAC_SRC:-ai/src/radiance-mac}
SSH=(ssh -i "$KEY" -o BatchMode=yes "$MAC")
"${SSH[@]}" "mkdir -p ~/$SRC"
rsync -a --delete -e "ssh -i $KEY -o BatchMode=yes" \
  --exclude /build --exclude /build-host --exclude /.worktrees --exclude /.git ./ "$MAC:$SRC/"
"${SSH[@]}" "set -e
  export PATH=\"\$HOME/ai/tools/cmake/CMake.app/Contents/bin:\$PATH\"
  cd ~/$SRC
  FF=
  if [ -d \"\$HOME/ff\" ]; then
    export PATH=\"\$HOME/ff/bin:\$PATH\"
    export PKG_CONFIG_PATH=\"\$HOME/ff/lib/pkgconfig\${PKG_CONFIG_PATH:+:\$PKG_CONFIG_PATH}\"
    FF=\"-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,\$HOME/ff/lib\"
  fi
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=\"\${RAD_WITH_FFMPEG:-AUTO}\" -DRAD_WITH_METAL=ON \$FF
  make -C build -j8 -k"
