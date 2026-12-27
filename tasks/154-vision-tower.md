# 154 — Mac daily: turn the vision tower on (RAD_WITH_FFMPEG on macOS)

**Status:** done · **Size:** M · **Base:** `mac/metal` @ `b99a973e` (merged 145–147; rebased clean from `21e556af`) · **Branch:** `night/154-vision-tower`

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


## Result (154)

- **Met:** `/v1/models` `capabilities.image: true` (was `false`); startup of `:8000` (pid 69052, daily
  copy rebuilt from the branch) prints `media: images through 'vision'`, `placement: encoder towers
  (925.85 MiB a rank) vram (default)`, `media staging: 60.00 MiB a rank ... 18.75 MiB for an encoder
  pass of up to 16380 patches`, `--mm-max-patches 16380 [auto]`, `media     decoders libavformat
  61.7.100`; `grep -c "media: off"` = **0**.
- **Image:** 64x64 solid-red PNG, "What color is this image? Reply with one word." → **"Red"**,
  `finish=stop prompt=199 gen=2 reason=0 ttft=373.61s 104.4 tok/s 373.62s`
  (`chatcmpl-05f0d870b0c9e0e923f1a595`; prefill `prompt_ms=562.56`, predicted 2 tok `predicted_ms=9.58`).
  The image contributes 184 prompt tokens (199 total vs 15 for the same text message without it; 546x546
  upsample, 1521 patches, 169 merged rows). The 373 s is the host encoder pass: the tower's `embed_attn`,
  `gemm_nt_bias`, `act_mul`, `add` fall
  to naive libref via `debug-accept-reference-kernels: true` (Metal rows on this branch cover only
  `ds41_vit_rope2d` / `ds41_pack3x3` / `ds41_span_rows`); quoted as the stretch latency line, not a bar.
- **Text:** `Reply with exactly: back online.` → `back online.` (`prompt=11 gen=4 ttft=1.82s
  333.2 tok/s 1.83s`, `chatcmpl-b9dc946bddc859c568b95161`); pre-change same-prompt rows read
  `331.6` / `332.5 tok/s` → no decode regression.
- **Built into `~/ff`:** pkgconf 3.0.11 + FFmpeg 7.1.1 minimal CPU-only (`scripts/mac/build-ff.sh`; configure
  names `image_*_pipe`, runtime names `png_pipe`/`jpeg_pipe`; no `--disable-postproc` in 8.x; no
  JPEG XL decoder); `pkg-config --modversion libavformat libavcodec libavutil libswscale
  libswresample` → `61.7.100 61.19.101 59.39.100 8.3.100 5.3.100`.
- **Repo:** `scripts/mac/mac-build.sh` passes `-DRAD_WITH_FFMPEG=${RAD_WITH_FFMPEG:-AUTO}` and, only
  when `$HOME/ff` exists, exports `PATH`/`PKG_CONFIG_PATH` and `-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$HOME/ff/lib`
  (OFF-compatible without `~/ff`); new `scripts/mac/build-ff.sh`; `docs/MAC-METAL.md` updated; report
  `docs/reports/154-vision-tower.md`; no CMakeLists / arch / kernel changes.
- **Gate:** code commit `c4bb7e8a` **`9af3a7cde28c04d4` PASS** (build-host 673 012 ms, build-mac 97 578 ms,
  smoke-mac `radiance-on-mac-ok` 484 ms; evidence `/home/don/llms/research/harbor/.harbor/evidence/2026-12-27T08-28-07-024Z-radiance-mac-9af3a7cde28c04d4.json`).
  Docs+Result+MEMORY commit sits on top of the gated code commit.
- **Mac state:** `:8000` daily left UP with the new build (`RADIANCE_BIN=~/ai/src/radiance-mac-daily/build/bin/radiance`),
  no `:8020` server ran beside it, `:8010` untouched, `mac_free_154` touched; fork
  `night/154-vision-tower` pushed, no merge.
