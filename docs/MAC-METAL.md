# Run Radiance on Apple Silicon (Metal backend)

The `main` branch runs DeepSeek‑V4.1‑Flash (1214, iq2xxs/iq3xxs) on a single Apple Silicon Mac
with the Metal device backend (`libr4d` Metal rows + `libref` fallback + `spechub` speculative rows).
Reference machine: M5 Ultra (512 GB unified RAM), macOS; needs only Apple clang (Xcode CLT) + Metal — no Python, no extra deps. Numbers below are from that machine (`docs/reports/141..144`); current release numbers are in [`docs/plans/rc2-roadmap.md`](plans/rc2-roadmap.md).

**Agents (and contributors):** read [`docs/AGENT-CONTRIBUTING.md`](AGENT-CONTRIBUTING.md) before touching a kernel — the slice loop (profile → row bench → paired :8020 A/B → kbench → report), the kernel-tuning map for DeepSeek‑V4.1‑Flash, the env rollback flags and the measurement rules.

## 1. Clone and build

```bash
# shallow clone — the full history pack is ~250 MiB (skip it if the clone is slow)
git clone --depth 1 -b main https://github.com/bakon11/radiance.git
cd radiance
# no git? the source snapshot works too (~90 MiB, same tree):
#   curl -L -o mac-metal.tar.gz https://github.com/bakon11/radiance/archive/refs/heads/main.tar.gz

# Apple clang, make (no ninja needed), Metal backend on, HIP off, FFmpeg AUTO
# (text-only unless ~/ff exists -- see "Vision tower" below)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=AUTO -DRAD_WITH_METAL=ON
cmake --build build -j8          # or: make -C build -j8   (≈3–5 min cold)
ctest --test-dir build --output-on-failure   # 200+ host tests, no GPU needed
build/bin/radiance --help
```

Build products used at serve time: `build/bin/radiance`, plugins
`build/radiance_home/kernels/libr4d.so`, `libref.so`, `spechub.so`, and
`build/radiance_home/architectures/deepseek41.so` (and `mistrallarge5.so` for the Mistral
5 Nano guide, [`docs/MISTRAL-METAL.md`](MISTRAL-METAL.md)).

### Vision tower (images/video/audio input) — `~/ff`

A build without a media decoder refuses every media part and keeps the DeepSeek-V4.1 vision tower
off the GPU: startup prints `media: off -- the model carries a vision tower, but this build has no
media decoder (RAD_WITH_FFMPEG) ...` and `/v1/models` reports `capabilities.image: false`. With a
decoder present the tower loads (`--mm-max-patches auto` = 16384), `/v1/models` shows
`image: true`, and image requests are answered.

`~/ff` is a minimal CPU-only FFmpeg + pkgconf install with no Homebrew:

```bash
bash scripts/mac/build-ff.sh     # ~4 min: pkgconf + FFmpeg 7.1.1 (image demuxers/decoders, swscale, swresample)
PKG_CONFIG_PATH=$HOME/ff/lib/pkgconfig pkg-config --modversion   libavformat libavcodec libavutil libswscale libswresample
```

When `$HOME/ff` exists `scripts/mac/mac-build.sh` exports `PATH=$HOME/ff/bin:$PATH`,
`PKG_CONFIG_PATH=$HOME/ff/lib/pkgconfig` and `-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,$HOME/ff/lib`,
then passes `-DRAD_WITH_FFMPEG=AUTO` (so CMake finds libavformat/libavcodec/libavutil/libswscale/
libswresample and the exe finds `~/ff/lib/libav*.dylib` at runtime). Without `~/ff` the same
command stays text-only (`AUTO` finds nothing → OFF); set `RAD_WITH_FFMPEG=OFF` to force text-only.

The minimal build carries the image codecs only (image2/image2pipe/gif/apng + the `image_*_pipe`
demuxers and their png/mjpeg/jpegls/webp/gif/apng/tiff/bmp/qoi/pgm/ppm/pbm/pam decoders; no
video containers or audio demuxers yet, so video/audio parts are refused). It is enough for the
vision tower on images; see `docs/reports/154-vision-tower.md` for the smoke and startup lines.
Slice 155 put the tower's `gemm_nt_bias`, `embed_attn`, `act_mul` and `add` on Metal rows: the
64x64 red-PNG probe now answers `Red` at `ttft=2.44s` (was 373.61 s; repeat 1.03 s), 2048x2048 at
13.09 s; see `docs/reports/155-vision-metal-rows.md`.

## 2. Config + model

Set in `deploy/mac/mac-daily.yaml`:

- `server.radiance-home:` → **absolute** path to your `build/radiance_home`
  (the committed value is the reference machine's; a copied tree keeps the old path until edited —
  check with `lsof -p <pid> | grep libr4d` after start).
- `models.DeepSeek-V4.1-Flash.model:` → your `.rad` (e.g. a converted
  `ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`).
- `expert-profile:` → `xstats/expert-stats.json` next to the model (or drop the line).
- `server.host/port`: `0.0.0.0:8000` is the daily; use `8020` for a test serve.

Start (the script substitutes the port into a temp copy of the yaml; it builds nothing):

```bash
RADIANCE_BIN=$PWD/build/bin/radiance scripts/mac/serve-mac-daily.sh 8000
# test instance on :8020 instead:
RADIANCE_BIN=$PWD/build/bin/radiance scripts/mac/serve-mac-daily.sh 8020
```

`scripts/mac/mac-build.sh` / `mac-smoke.sh` are the lab's remote-Mac gate (rsync to
`$MAC_HOST:~/ai/src/radiance-mac` then build) — set `MAC_HOST`, `MAC_KEY`, `MAC_SRC` or ignore them
for a local Mac. `mac-build.sh` uses `~/ff` (and `-Wl,-rpath,$HOME/ff/lib`) when it exists, so the
same gate builds the vision tower on a Mac that ran `build-ff.sh` and stays text-only elsewhere.

The served model ids are `DeepSeek-V4.1-Flash` plus the aliases
`DeepSeek-V4.1-Flash-1214-mlx`, `DeepSeek-V4.1-Flash-1214-abliterated-release`.
`GET /v1/models`, `POST /v1/chat/completions` (stream or not), `GET /metrics`,
`GET /diagnostics` (loopback only without `--api-key`).

## 3. What to expect (M5 Ultra, this branch, spec ON, `draft-depth adaptive`)

| case | rate |
|---|---:|
| prefill, any depth | ~1.7k tok/s (172k prompt ≈ 100 s TTFT) |
| decode, short ctx, spec accepting | 50–200 tok/s depending on prompt (29×37 205.9, haiku 12.6) |
| decode, 172k ctx, chat + tools + `reasoning_effort:max` | **0.047–0.054 s/tok (~18–21 tok/s)** |
| decode step (quiet, 22k) | ~50 ms (141/143; mhc family 5.87 ms = 11.6 %) |

Known limits: prefill is ~½ of the AMD TP4 box (3.3k tok/s); dense long-ctx prefill is dominated by
`index_score` (`docs/reports/142-longctx-prefill.md`); some prompts have low draft acceptance — that
is the DSpark head's quality, not the Metal rows.

## 4. Row benches (no radiance build needed — compile the `.metal` files directly)

```bash
# mhc_mix decode family step-time (143) — 106 ops / 106 launches on this tip
clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
  tools/bench_mhc_step.mm -o /tmp/bench_mhc_step
/tmp/bench_mhc_step libr4d/r4d_ds41_attn.metal libr4d/r4d_ds41_dense.metal 6

# the coupled-verify step's two rows (144): dspark.fc gemm_nt bf16 + host sample_topk
clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
  tools/bench144.mm -o /tmp/bench144
/tmp/bench144 libr4d/r4d_ds41_dense.metal

# 141 decode fuse2 rows
clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
  tools/bench141.mm -o /tmp/bench141      # see its header for the argument line
```

Kernel replay bench (built by the normal build): `build/bin/rad-kbench` over `data/kernels.rkb`
and `data/kbench_rows/rec*.rkb` (see `docs/KERNELS.md`, `tools/kbench-analysis.sh`).

## 5. Profiling a step

```yaml
# in a temp copy of deploy/mac/mac-daily.yaml
models:
  DeepSeek-V4.1-Flash:
    profile-ops: true
```

`RADIANCE_PROFILE_EVERY=1 build/bin/radiance --config /tmp/y.yaml > /tmp/prof.log 2>&1 &` — the log
gets a `per-op timing, rank 0` table per step; diff two consecutive tables for one step's cost per
op (see `docs/reports/143/144` for worked examples). `profile-ops` is a model option (yaml), not a
CLI flag — `radiance` takes only `--config`.

## 6. Where the work lives

- `docs/reports/141-decode-fuse2.md`, `142-longctx-prefill.md`, `143-decode-mhc-stepbench.md`,
  `144-dspark-verify-ops.md` — latest lands and their measured numbers.
- `docs/plans/decode-halving.md`, `decode-parity.md`, `prefill-1k.md` — the plans those slices
  came from (some rows predate later slices; trust the reports).
- `docs/OPS.md` — the op schema contract; `docs/KERNELS.md` — kernel/kbench notes.