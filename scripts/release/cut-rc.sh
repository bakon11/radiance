#!/usr/bin/env bash
# cut-rc.sh VERSION BODY.md -- cut a Radiance RC release on GitHub from main.
#   VERSION  e.g. 2.14.0-rc1 (tag becomes v$VERSION)
#   BODY.md  release notes (markdown)
# Builds the linux x86-64 HIP tarball in radiance-merge (build-hip), the macos arm64 tarball on the
# Mac (mac-build.sh), stages both under radiance-release/v$VERSION, tags main, uploads via gh.
# shortcut: expects a clean main already gated + pushed; no gate run here.
set -euo pipefail
V=${1:?usage: cut-rc.sh VERSION BODY.md}; BODY=${2:?usage: cut-rc.sh VERSION BODY.md}
MAIN=${RADIANCE_MAIN:-/home/don/llms/models/research/radiance-mac}
AMD=${RADIANCE_AMD:-/home/don/llms/models/research/radiance-merge}
REL=${RADIANCE_RELEASE_DIR:-/home/don/llms/models/research/radiance-release}
MAC=${MAC_HOST:-hlabs@192.168.1.165}; KEY=${MAC_KEY:-$HOME/.ssh/id_ed25519_mac}
GH_REPO=${GH_REPO:-bakon11/radiance}
TAG=v$V; OUT=$REL/$TAG; RH="architectures kernels quantizers kernels.rkb kernels_moe.rkb"
SHA=$(git -C "$MAIN" rev-parse --short=10 HEAD)
git -C "$MAIN" diff --quiet && git -C "$MAIN" diff --cached --quiet || { echo "main tree dirty" >&2; exit 1; }

echo "== linux build ($SHA)"
git -C "$AMD" fetch -q "$MAIN" main:refs/remotes/local/main
git -C "$AMD" reset -q --hard "$SHA" && git -C "$AMD" submodule update --init --recursive -q
cmake --build "$AMD/build-hip" -j8

echo "== mac build ($SHA)"
(cd "$MAIN" && bash scripts/mac/mac-build.sh)

echo "== stage"
rm -rf "$OUT"; mkdir -p "$OUT/radiance-$V-linux-x86_64/radiance_home" "$OUT/radiance-$V-macos-arm64/radiance_home"
cp "$AMD/build-hip/bin/radiance" "$OUT/radiance-$V-linux-x86_64/radiance"
for f in $RH; do cp -r "$AMD/build-hip/radiance_home/$f" "$OUT/radiance-$V-linux-x86_64/radiance_home/"; done
scp -q -i "$KEY" -o BatchMode=yes "$MAC:~/ai/src/radiance-mac/build/bin/radiance" "$OUT/radiance-$V-macos-arm64/radiance"
for f in $RH; do scp -q -r -i "$KEY" -o BatchMode=yes "$MAC:~/ai/src/radiance-mac/build/radiance_home/$f" "$OUT/radiance-$V-macos-arm64/radiance_home/"; done
cat > "$OUT/radiance-$V-linux-x86_64/README.txt" <<EOF
Radiance $V - Metal $TAG - linux-x86_64 (AMD/HIP, built for gfx1201 / R9700)
Needs ROCm runtime (7.2+ / 10.1) in /opt/rocm.
  export RADIANCE_HOME=\$PWD/radiance_home
  ./radiance --config radiance.yaml
Config keys: docs/GUIDE.md, docs/MULTIMODEL.md - https://github.com/$GH_REPO (branch main)
EOF
cat > "$OUT/radiance-$V-macos-arm64/README.txt" <<EOF
Radiance $V - Metal $TAG - macos-arm64 (Apple Silicon Metal backend, tested on M5 Ultra 512 GB)
No Python, no extra runtime.
  export RADIANCE_HOME=\$PWD/radiance_home
  ./radiance --config radiance.yaml
Mac daily example config: deploy/mac/mac-daily.yaml
Config keys: docs/GUIDE.md, docs/MULTIMODEL.md - https://github.com/$GH_REPO (branch main)
EOF
(cd "$OUT" && tar -czf "radiance-$V-linux-x86_64.tar.gz" "radiance-$V-linux-x86_64" && tar -czf "radiance-$V-macos-arm64.tar.gz" "radiance-$V-macos-arm64")
cp "$BODY" "$OUT/release-body.md"

echo "== tag + release"
git -C "$MAIN" tag -a "$TAG" "$SHA" -m "Radiance $V + Metal $TAG"
git -C "$MAIN" push fork "$TAG"
gh release create "$TAG" --repo "$GH_REPO" --prerelease \
  --title "Radiance $V + Metal $TAG (AMD x86-64 / Apple Silicon)" \
  --notes-file "$OUT/release-body.md" \
  "$OUT/radiance-$V-linux-x86_64.tar.gz" "$OUT/radiance-$V-macos-arm64.tar.gz"
echo "released: https://github.com/$GH_REPO/releases/tag/$TAG"
