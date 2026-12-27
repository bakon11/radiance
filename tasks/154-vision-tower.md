# 154 — Mac daily: turn the vision tower on (RAD_WITH_FFMPEG on macOS)

**Status:** open · **Size:** M · **Base:** `mac/metal` @ `21e556af` (+ rebase before Mac turn) · **Branch:** `night/154-vision-tower`

## What (Bakon 2026-12-26: "make sure radiance on the m5u is also running the vision tower")

The 1214 `.rad` carries the DeepSeek-V4.1 vision tower (`vision_config` in the container; the arch
builds it in `arch/deepseek41/ds41_vision.h`, Metal rows for `ds41_vit_rope2d` / `ds41_pack3x3` /
`ds41_span_rows` exist in `libr4d/r4d_ds41_attn.metal`, the rest falls to libref via
`debug-accept-reference-kernels: true`). **But the Mac daily serves text only:** `/v1/models`
`capabilities.image = false`, and the log shows ~12 client image requests refused
(`192.168.1.215` → `501 not_implemented_error: image input requires a vision encoder; this model
was loaded without one`). Startup line says why: `media: off -- the model carries a vision tower,
but this build has no media decoder (RAD_WITH_FFMPEG) and would refuse every media part, so the
tower is not loaded`.

Cause: the Mac build is `-DRAD_WITH_FFMPEG=OFF` (`scripts/mac/mac-build.sh` hardcodes it; the Mac
has no ffmpeg libs, no pkg-config, no brew). With a media decoder present, `--mm-max-patches`
default `auto` = 16384 for a container with a vision tower (config.cpp:1413) — the tower then
loads and images are accepted. AMD `:8010` already reports `image: true`.

**Goal: `~/ai/src/radiance-mac-daily` builds with RAD_WITH_FFMPEG=ON on the Mac and the daily
loads the vision tower; `/v1/models` shows `image: true`; one real image request is answered.
Cleanest way that needs no Homebrew (keep the Mac lean): build minimal FFmpeg + pkg-config from
source into `~/ff`, wire `scripts/mac/mac-build.sh` to find them (keep OFF/absent behaviour intact
for other machines), rebuild the daily copy from merged `mac/metal`, smoke.**

## How (suggested; adapt if the profile says otherwise)

1. Mac deps into `~/ff` (CPU-only; no brew):
   - pkg-config: `pkgconf` release tarball (`./configure --prefix=$HOME/ff && make -j8 && make
     install`), or any pkg-config binary.
   - FFmpeg source (7.x or 8.x): `curl -LO https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz`
     (macOS bsdtar can unpack .xz; if not, .tar.bz2/.tar.gz), then a **minimal** build:
     `./configure --prefix=$HOME/ff --disable-programs --disable-doc --disable-avdevice
     --disable-avfilter --disable-postproc --disable-network --disable-everything
     --enable-protocol=file,pipe,data --enable-demuxer=image2,image2pipe,png_pipe,jpeg_pipe,
     jpegls_pipe,jpegxl_pipe,webp_pipe,bmp_pipe,tiff_pipe,qoi_pipe,pgm_pipe,ppm_pipe,gif,apng
     --enable-decoder=png,jpeg,mjpeg,jpegls,jpegxl,webp,gif,apng,tiff,bmp,qoi,pgm,ppm
     --enable-parser=mjpeg,png,jpeg --enable-swscale --enable-swresample --enable-shared
     --disable-static` → `make -j8 && make install` (check the exact names with `./configure
     --list-*`; `configure` fails loud on a wrong name). Then `PKG_CONFIG_PATH=$HOME/ff/lib/pkgconfig
     pkg-config --modversion libavformat libavcodec libavutil libswscale libswresample` must print
     versions.
2. Repo change (`scripts/mac/mac-build.sh` + `docs/MAC-METAL.md`): pass
   `-DRAD_WITH_FFMPEG=${RAD_WITH_FFMPEG:-AUTO}` (not OFF) and export
   `PATH=$HOME/ff/bin:$PATH PKG_CONFIG_PATH=$HOME/ff/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}`
   only when `$HOME/ff` exists (so a Mac without it still builds text-only; a Mac with `~/ff`
   gets the tower). Note the rpath/dyld question: if the exe cannot find `~/ff/lib/libav*.dylib`,
   add `-DRAD_FFMPEG_... ` or `CMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$HOME/ff/lib` there, and say what
   you did.
   (A `CMakeLists.txt` change is fine if needed — gate it. No new runtime deps outside `~/ff`.)
3. Daily copy: rebuild with the new flag (`MAC_SRC=ai/src/radiance-mac-daily bash
   scripts/mac/mac-build.sh` from the merged repo), fix `radiance-home` sed, restart `:8000` (RC1
   rule: daily down while `:8020` tests run — for your own test serve on `:8020` first, then
   restart `:8000` at the end and leave it up), and verify on the LOG: startup says the tower is
   loaded (no `media: off`), `GET /v1/models` → `capabilities.image: true`.
4. Smoke: one image request against the daily (a tiny PNG in a user message, `max_tokens` small)
   → answer arrives, no 501; record ttft/tokens and the tower memory line; text-only smoke
   `Reply with exactly: back online.` still fine; one small text decode check not slower than
   base (tower off vs on ~0.9 GiB, no step change expected).
5. Report `docs/reports/154-vision-tower.md` (what was built, where, exact commands, smoke
   request/response, capabilities output, startup log lines, what remains untouched), Result in
   this file, one MEMORY.md line, gate PASS on pushed tip, push `fork night/154-vision-tower`,
   **no merge**.

## Acceptance

- Mac daily `/v1/models` `image: true`; log shows the vision tower loaded (no `media: off`);
  one image request answered end-to-end (payload + response quoted in the report).
- `scripts/mac/mac-build.sh` uses AUTO + `~/ff` when present, OFF-compatible when absent;
  `docs/MAC-METAL.md` updated (vision build deps + `~/ff` steps); text-only path not regressed.
- Gate PASS on the pushed tip; report names every path/flag and the exact commands run.

## Stretch (not acceptance)

- Also enable the other image demuxers/decoders the engine lists (video/audio out of scope).
- One line in the report on vision decode latency on the M5U (quote it, no bar).

## Harness

- **fact 2035: `:8000` daily DOWN while any `:8020` serves**; when you are done leave the daily
  UP (restarted from the daily copy with the new build) — smoke it with
  `Reply with exactly: back online.` and `/v1/models`.
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, run `~/ai/src/radiance-mac/build/bin/radiance
  --config <tmp>`, poll `/v1/models` ≤360 s; test image request with curl + base64 PNG (make a
  tiny one with python3 or use the client's own sample).
- Shared tree `~/ai/src/radiance-mac`; daily copy `~/ai/src/radiance-mac-daily`;
  `MAC_SRC=ai/src/radiance-mac-daily bash scripts/mac/mac-build.sh` to rebuild the daily.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`text_test`/`quant_test`/`recipe_test` `__FILE__` trap → `CCACHE_DISABLE=1` those `.o`).
- **LEASE: poll `/home/don/.hermes/cache/scratch/mac_free_153` (60 s) before ANY Mac work; host
  work first (write the script/docs edits + ffmpeg recipe while waiting); touch
  `mac_free_154` when completely done.** Rebase onto `mac/metal` if the tip moved before your Mac
  turn; abort on conflict, note it. `git push` alone in its call, no `-f`.
- **DEADLINE 06:00 CST 2026-12-27 (hard): report + gate + push by 05:40 CST. If your Mac turn
  starts after 04:15, do the smallest complete path (ffmpeg build + flag + daily smoke) and skip
  stretch; if the flag hasn't arrived by 04:45, note blocked, touch your flag, report.**
- No TensorFold citations.
