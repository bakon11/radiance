# 154 — Mac daily: vision tower on (RAD_WITH_FFMPEG on macOS)

**Verdict:** **met.** The M5 Ultra daily (`~/ai/src/radiance-mac-daily`, `:8000`) now loads the
DeepSeek-V4.1 vision tower: `/v1/models` `capabilities.image: true` (was `false`), startup prints
`media: images through 'vision'` and has **no** `media: off -- ... (RAD_WITH_FFMPEG)` line, and one
real image request is answered end-to-end: a 64x64 solid-red PNG ("What color is this image? Reply
with one word.") → **"Red"** (`finish=stop`, `prompt=199 tok`, `gen=2`, `ttft=373.61s`, `104.4 tok/s`;
the prefill is `prompt_ms=562.6` — the 373 s is the host encoder pass, see latency note). Text smoke
after the swap: `Reply with exactly: back online.` → `back online.` (`ttft=1.82s 333.2 tok/s`, the
same 11-token row as pre-change rows, 331.6–332.5 tok/s — no regression).

## What landed

- `scripts/mac/mac-build.sh`: `cmake` now passes `-DRAD_WITH_FFMPEG=${RAD_WITH_FFMPEG:-AUTO}` (not
  `OFF`). When `$HOME/ff` exists the remote shell exports `PATH=$HOME/ff/bin:$PATH`,
  `PKG_CONFIG_PATH=$HOME/ff/lib/pkgconfig` and adds `-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$HOME/ff/lib`
  to the cache (the dylibs here carry absolute install names `/Users/hlabs1/ff/lib/libav*.dylib`, so
  the rpath is a belt-and-braces for a relocatable `~/ff`). Without `~/ff` the script is exactly the
  old text-only path (`AUTO` finds nothing → OFF); `RAD_WITH_FFMPEG=OFF` still forces text-only.
- `scripts/mac/build-ff.sh` (new): builds minimal CPU-only FFmpeg + pkgconf into `~/ff` with no
  Homebrew (pkgconf 3.0.11 from GitHub releases; FFmpeg 7.1.1 from ffmpeg.org; image codecs only;
  `ln -sf pkgconf $FF/bin/pkg-config` because CMake's FindPkgConfig asks for `pkg-config` by name).
- `docs/MAC-METAL.md`: build line `RAD_WITH_FFMPEG=AUTO`, new "Vision tower (images/video/audio
  input) — `~/ff`" section (recipe, what `mac-build.sh` does, image-only scope) and a note in the
  `mac-build.sh` paragraph.
- **No CMakeLists change, no arch/kernel change, no new runtime dep outside `~/ff`.**

## Mac deps into `~/ff` (exact commands run)

- `bash ~/build-ff.sh` on the Mac (rc 0; only the final `pkg-config` alias failed first and the
  script now creates it): pkgconf 3.0.11 `./configure --prefix=$HOME/ff && make -j8 && make install`;
  FFmpeg 7.1.1 `curl -LO https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz`, unpacked with the macOS
  bsdtar, then: `./configure --prefix="$FF" --disable-programs --disable-doc --disable-avdevice
  --disable-avfilter --disable-postproc --disable-network --disable-everything --disable-x86asm
  --enable-protocol=file,pipe,data --enable-demuxer=image2,image2pipe,gif,apng,image_png_pipe,
  image_jpeg_pipe,image_jpegls_pipe,image_jpegxl_pipe,image_webp_pipe,image_bmp_pipe,
  image_tiff_pipe,image_qoi_pipe,image_pgm_pipe,image_pgmyuv_pipe,image_ppm_pipe,image_pbm_pipe,
  image_pam_pipe,image_gif_pipe --enable-decoder=png,mjpeg,jpegls,webp,gif,apng,tiff,bmp,qoi,pgm,
  pam,ppm,pbm --enable-parser=png,mjpeg --enable-swscale --enable-swresample --enable-shared
  --disable-static` → `make -j8 && make install`.
  Note on names: FFmpeg 7.1.1's configure names the image pipe demuxers `image_*_pipe` (the
  `--list-demuxers` names), while their runtime `AVInputFormat` names stay `png_pipe`, `jpeg_pipe`,
  ... which `core/mm/media.cpp` looks up; 8.x dropped `--disable-postproc` (that configure line was
  validated with 7.1.1 on the host first). No JPEG XL decoder is built (needs external libjxl); its
  demuxer is on.
- `PKG_CONFIG_PATH=$HOME/ff/lib/pkgconfig pkg-config --modversion libavformat libavcodec libavutil
  libswscale libswresample` → `61.7.100  61.19.101  59.39.100  8.3.100  5.3.100`.
- `otool -L ~/ai/src/radiance-mac-daily/build/bin/radiance` → absolute deps
  `/Users/hlabs1/ff/lib/libavformat.61.dylib`, `libavcodec.61.dylib`, `libswscale.8.dylib`,
  `libswresample.5.dylib`, `libavutil.59.dylib` (all from `~/ff/lib`).

## Daily copy rebuild + swap (`:8000`)

From the worktree (`night/154-vision-tower` @ code commit) on the Mac:
`MAC_SRC=ai/src/radiance-mac-daily bash scripts/mac/mac-build.sh` → rc 0 (configure log line
`-- radiance: media decoding via libavformat 61.7.100`; 216 targets; binary 02:06). Then the
`radiance-home` sed in `~/ai/src/radiance-mac-daily/deploy/mac/mac-daily.yaml` (rsync restores the
committed value) →
`radiance-home: /Users/hlabs1/ai/src/radiance-mac-daily/build/radiance_home`. Daily restarted once:
old pid terminated, `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash
scripts/mac/serve-mac-daily.sh 8000` (first server pid 68858, launched 02:07; a clean restart at
02:20 after the first probe hung left final serving pid 69052). No `:8020` server ran beside it;
the daily stayed up after the image request.

## `/v1/models` and startup log (after swap)

`curl -s http://127.0.0.1:8000/v1/models` → `capabilities`: `"image": true` (was `false`; also
`video: false`, `audio: false`, `documents: false` unchanged). Full capabilities: `chat true, tools
true, reasoning true, grammar true, embedding false, image true, video false, audio false, logprobs
true, documents false, ...`.

Startup log lines (from the clean restart; `grep -c "media: off"` = **0**):

    I placement: encoder towers (925.85 MiB a rank) vram (default)
    I media staging: 60.00 MiB a rank for a step's encoder rows and 18.75 MiB for an encoder pass of up to 16380 patches
    I media: images through 'vision'; an image resizes to at most 1806336 pixels (16380 patches a pass), a video to 1806336 pixels over all its frames
    I   --vision-tower-placement           vram                                        [auto]
    I                                        the towers are 925.85 MiB a rank
    I   --mm-max-patches                   16380                                       [auto]
    I                                        the model carries a vision tower: 16384 patches is a 2048 x 2048 image, the largest one encoder pass takes
    I   media     decoders libavformat 61.7.100
    I model DeepSeek-V4.1-Flash: loaded on card(s) 0 in 11.1 s, holding 158.65 GiB a card (paging owner 1)
    I server: listening on http://0.0.0.0:8000 (36 threads, up to 96)

Also present: the op registry rows `ds41_vit_rope2d -> ds41_vit_rope2d_bf16` / `ref_ds41_vit_rope2d`,
and the pre-existing warning `W 183 declared op(s) resolve to a reference implementation (libref,
spechub) ... 21 distinct op(s) run the naive generic implementation -- cast, scatter_rows, ngram_ids,
iota, add, dflash_select, gemm_nt_bias, embed_attn, act_mul, sample_...` (the same warning the
text-only daily had; `embed_attn`, `act_mul`, `add`, `gemm_nt_bias` are the vision tower's ref ops).

## Image request (payload + response + log)

Request (about 470 B; 155-byte 64x64 solid-red PNG, `temperature 0`, `max_tokens 16`):

    POST /v1/chat/completions
    {"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":[
      {"type":"text","text":"What color is this image? Reply with one word."},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAYklEQVR42u3QMREAAAgAoe9fWnN4MlCApuazBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAAAECBAgQIECAgPsWQ4jh0jwfLk0AAAAASUVORK5CYII="}}]}],
      "max_tokens":16,"temperature":0}

Response:

    {"id": "chatcmpl-05f0d870b0c9e0e923f1a595", "object": "chat.completion", "model": "DeepSeek-V4.1-Flash",
     "system_fingerprint": "radiance-2.13.0",
     "choices": [{"index": 0, "message": {"role": "assistant", "content": "Red"}, "logprobs": null,
                  "finish_reason": "stop"}],
     "usage": {"prompt_tokens": 199, "completion_tokens": 2, "total_tokens": 201,
               "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}},
     "timings": {"cache_n": 0, "prompt_n": 199, "prompt_ms": 562.56, "prompt_per_second": 353.74,
                 "predicted_n": 2, "predicted_ms": 9.576, "predicted_per_second": …}}

Log lines:

    I req chatcmpl-05f0d870b0c9e0e923f1a595 chat from 127.0.0.1:50125 model=DeepSeek-V4.1-Flash msgs=1 tools=0 prompt=199 tok n=1 max_tokens=16
    I req chatcmpl-05f0d870b0c9e0e923f1a595 done from 127.0.0.1:50125 finish=stop prompt=199 (cache 0) gen=2 reason=0 ttft=373.61s 104.4 tok/s 373.62s

The 199-token prompt is the 546x546 upsample (`vision_config.min_pixels` 295,936 = 544^2 rounded to
factor 42, `patch_size` 14 → 39x39 = 1521 patches, `downsample_ratio` 3 → 169 merged rows); the image
alone contributes 184 tokens (199 total vs 15 for the same text message without the image). **Latency note
(stretch line):** the encoder pass takes **~373 s per image** on this M5U build because on this
`mac/metal` branch only `ds41_vit_rope2d` / `ds41_pack3x3` / `ds41_span_rows` have Metal rows; the
tower's `embed_attn` (O(1521^2) per head over 32 blocks), `gemm_nt_bias` (`qkv`/`out`/`gate_up`/stem/
merger), `act_mul` and `add` fall to naive libref via the pre-existing
`debug-accept-reference-kernels: true`, burning ~4.8 single-core CPU minutes. Prefill after the
tower is fast (0.56 s). A device row for `embed_attn` / `gemm_nt_bias` is the obvious next lever; not
an acceptance bar here (one real image answered end-to-end is).

## Text smoke after swap

    POST /v1/chat/completions {"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Reply with exactly: back online."}],"max_tokens":20,"temperature":0}

Response: `"content":"back online."`, `finish_reason: stop`; log:
`I req chatcmpl-b9dc946bddc859c568b95161 done from 127.0.0.1:50124 finish=stop prompt=11 (cache 0)
gen=4 reason=0 ttft=1.82s 333.2 tok/s 1.83s`. Pre-change rows with the same prompt read
`prompt=11 gen=4 ttft=0.24s 331.6 tok/s` and `ttft=1.82s 332.5 tok/s` → decode rate unchanged
(tower adds 925.85 MiB vram, no step change).

## Gate

- **Gate:** code commit `c4bb7e8a` gate **`9af3a7cde28c04d4` PASS** (build-host 673 012 ms, build-mac 97 578 ms, smoke-mac `radiance-on-mac-ok` 484 ms, 3 steps PASS; evidence `/home/don/llms/research/harbor/.harbor/evidence/2026-12-27T08-28-07-024Z-radiance-mac-9af3a7cde28c04d4.json`). Docs+Result+MEMORY commit sits on top of the gated code commit (no source change after gate).

## What remains untouched / not checked

- `:8010` host daily untouched; model `.rad` and `xstats` untouched; no merge; no new dep outside
  `~/ff`; Mac shared tree `~/ai/src/radiance-mac` is only used by the gate.
- Not enabled: video/audio demuxers+decoders (stretch) → `video: false`, `audio: false` still; a
  video/audio part is refused. Only the image demuxer/decoder set in `build-ff.sh`.
- Not benchmarked: a full text quiet battery (tower off vs on); only the same 11-token smoke row
  compared against pre-change log rows.
- `:8000` left UP with the new build (`~/ai/src/radiance-mac-daily`); lease `mac_free_154` touched.
