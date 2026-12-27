#!/usr/bin/env bash
# Install minimal CPU-only FFmpeg + pkgconf into $HOME/ff (no Homebrew): the media decoder the Mac
# radiance build needs for the DeepSeek-V4.1 vision tower (RAD_WITH_FFMPEG=AUTO on macOS).
# Run on the Mac (~4 min). Afterwards scripts/mac/mac-build.sh finds ~/ff and builds with it.
set -euo pipefail
FF="${FF_PREFIX:-$HOME/ff}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/rad-ff.XXXXXX")"
cd "$TMP"

# pkgconf (standalone pkg-config): CMake's FindPkgConfig reads the libav*.pc files through it.
curl -LO https://github.com/pkgconf/pkgconf/releases/download/pkgconf-3.0.11/pkgconf-3.0.11.tar.xz
tar xf pkgconf-3.0.11.tar.xz && cd pkgconf-3.0.11
./configure --prefix="$FF" && make -j8 && make install
cd "$TMP"

# FFmpeg 7.1.1 (8.x dropped --disable-postproc). Configure names the image pipe demuxers
# image_*_pipe; their runtime AVInputFormat names are "png_pipe", "jpeg_pipe", ... (core/mm/media.cpp).
# No JPEG XL decoder (it needs libjxl, an external library), its demuxer is still on.
curl -LO https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz
tar xf ffmpeg-7.1.1.tar.xz && cd ffmpeg-7.1.1
./configure --prefix="$FF" \
  --disable-programs --disable-doc --disable-avdevice --disable-avfilter --disable-postproc \
  --disable-network --disable-everything --disable-x86asm \
  --enable-protocol=file,pipe,data \
  --enable-demuxer=image2,image2pipe,gif,apng,image_png_pipe,image_jpeg_pipe,image_jpegls_pipe,image_jpegxl_pipe,image_webp_pipe,image_bmp_pipe,image_tiff_pipe,image_qoi_pipe,image_pgm_pipe,image_pgmyuv_pipe,image_ppm_pipe,image_pbm_pipe,image_pam_pipe,image_gif_pipe \
  --enable-decoder=png,mjpeg,jpegls,webp,gif,apng,tiff,bmp,qoi,pgm,pam,ppm,pbm \
  --enable-parser=png,mjpeg \
  --enable-swscale --enable-swresample --enable-shared --disable-static
make -j8 && make install
ln -sf pkgconf "$FF/bin/pkg-config"      # CMake's FindPkgConfig asks for pkg-config by name
"$FF/bin/pkg-config" --define-variable=prefix="$FF" \
  --modversion libavformat libavcodec libavutil libswscale libswresample
