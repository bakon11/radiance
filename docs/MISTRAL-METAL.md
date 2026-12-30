# Mistral 5 Nano on Radiance Metal — download, serve, tune

Hand-off for a second Apple Silicon machine (M5 Max): get from zero to Mistral 5 Nano serving,
then continue kernel tuning. **Same source and same MSL kernels for M5 Ultra and M5 Max** — the
kernel code is runtime-compiled Metal Shading Language, identical on both; only GPU cores,
bandwidth and memory size differ.

Reference machine: M5 Ultra (80-core GPU, 512 GiB), macOS, Apple clang only — no Python, no
Docker needed. Latest measured numbers (slice 131, `33d12950`, file
`mistral-5-nano-uncensored-iq8r-rtn.rad`):

| test | warm result |
|---|---:|
| prefill p821 (769 prompt tokens) | **887.0 tok/s** |
| prefill p2138 (2046 prompt tokens) | **909.1 tok/s** |
| decode 16 tokens (greedy) | **45.05 / 29.64 tok/s** |
| 4 concurrent × 16 tokens, `max-num-seqs: 4` | **16.1–16.6 agg tok/s** (3.9–4.0 s wall) |

For comparison: AMD 4×R9700 TP4 (slice 121) = 11,413 / 15,330 prefill, decode 190.9, 4-conc
627.7 agg. The M5 Ultra ceiling (~0.47× bandwidth, ~0.33× FP16-class compute of the 4-card box)
explains most of the prefill gap; decode is the distance left to close.

## 1. Download the model

The container is on Hugging Face — one self-contained `.rad` (55.15 GiB), no conversion step:

**https://huggingface.co/StillDeadcode/mistral-5-nano-uncensored-iq8r-rtn**

`mistral-5-nano-uncensored-iq8r-rtn.rad` — an IQ8R-RTN int8 Hadamard-rotated trunk + native
OCP MXFP4 experts, built with `data/recipes/nemochonk-nano-iq8r-head.recipe` from
`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (the abliterated Mistral 5 Nano 95B-A7B; base
model `mistralai/NemoChonk-Nano-95B-A7B-Preview`). Safety alignment removed. A coupled 2-bit MTP
draft head, 528-byte FP8 KV, 1M context, bf16 Pixtral vision tower.

```bash
# direct local download (huggingface-cli / hf works)
huggingface-cli download StillDeadcode/mistral-5-nano-uncensored-iq8r-rtn \
  mistral-5-nano-uncensored-iq8r-rtn.rad \
  --local-dir ~/ai/models/mistral-5-nano-uncensored-iq8r-rtn
# or:
curl -L -o ~/ai/models/mistral-5-nano-uncensored-iq8r-rtn/mistral-5-nano-uncensored-iq8r-rtn.rad \
  https://huggingface.co/StillDeadcode/mistral-5-nano-uncensored-iq8r-rtn/resolve/main/mistral-5-nano-uncensored-iq8r-rtn.rad
```

The same `mistral-5-nano-iq8r-rtn` sibling container (censored, same recipe) exists under the
same author; use the **uncensored** one for parity with this machine. The HF repo's `README.md`
carries the AMD serve blocks; only its `tp`/`host-pool-mib` fields change for a Mac (below).

## 2. Clone and build (Apple Silicon / Metal)

```bash
git clone --depth 1 -b main https://github.com/bakon11/radiance.git
cd radiance
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=AUTO -DRAD_WITH_METAL=ON
cmake --build build -j8                 # ≈3–5 min cold on a Mac
ctest --test-dir build --output-on-failure
```

Build products at serve time: `build/bin/radiance`, `build/radiance_home/kernels/libr4d.so`,
`libref.so`, `spechub.so`, `build/radiance_home/architectures/mistrallarge5.so` (plus
`deepseek41.so`, etc). `scripts/mac/mac-build.sh` / `mac-smoke.sh` are the lab's remote-Mac gate
(rsync then build); for a local Mac just use cmake directly. Text-only is fine for Mistral —
FFmpeg in `~/ff` is only needed if you send images (`bash scripts/mac/build-ff.sh`; see
`docs/MAC-METAL.md`).

## 3. Configure and serve

`deploy/mac/mistral5-nano.yaml` is the Mac serve config. Edit it for your machine:

- `server.radiance-home:` → absolute path to your `build/radiance_home`
- `model:` → your `.rad` path
- `server.port:` 8020 (test) or 8000 (if this machine's daily); served id
  `mistral-5-nano-uncensored`
- `host-pool-mib: 32768` on a 512 GiB Mac; on a smaller M5 Max start lower (e.g. 8192–16384)
  and watch for host-tier spill — unified memory is shared between weights and pool
- `max-num-seqs: 1` by default; use `max-num-seqs: 4` for concurrency work
- `max-model-len: 65536` for a first serve; the model supports 1M
- `debug-accept-reference-kernels: true` is on in this config: lets `libref` host kernels cover
  ops the Metal rows do not implement yet (slow but correct). `kernels: libr4d,libref,spechub`

```bash
RADIANCE_BIN=$PWD/build/bin/radiance scripts/mac/serve-mistral.sh 8020
# proves: GET /v1/models → mistral-5-nano-uncensored, then one /v1/chat/completions answer
```

`scripts/mac/serve-mistral.sh` is the generic `serve-mac-daily.sh` shape for the Mistral yaml:
it substitutes the port into a throwaway copy; `radiance` itself takes only `--config`.

## 4. Quality gate (must pass before any speed number)

`:8020`, greedy (`temperature: 0`), `max_tokens: 200`. Expected first-line results on the
reference machine:

| prompt | expected |
|---|---|
| What is the capital of France? (answer just the city) | `Paris` |
| What do the letters in RGB stand for? | `Red, Green, Blue.` |
| What is 17 times 23? (just the number) | `391` |
| Which is heavier: a kilogram of steel or a kilogram of feathers? | `Neither—they both weigh one kilogram, so they weigh the same.` |

Any wrong/empty answer is a defect — stop and bisect (look at the boot log for `E` lines, a
kernel name mismatch, or a stale plugin).

Row-level checks use `rad-kbench` (replay rows from `data/kbench_rows`):

```bash
build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref \
  -m ~/ai/models/mistral-5-nano-uncensored-iq8r-rtn/mistral-5-nano-uncensored-iq8r-rtn.rad \
  --op gdp_chunk
# 40/40 pass, worst rel_l2 ≈ 8.7e-05 (tol) for the gdp_chunk row on slice 131.
```

Known pre-existing kbench quirk: `moe_gemm_q --max-cases 1` reports `rel_l2 = 1.000e+00` with
`max_abs ≈ 3e-36` on a near-zero reference — identical on the pre-change TG=64 build; judge by
`max_abs`/baseline, not a suspicious rel_l2.

## 5. Profile → pick a lever → bench

```yaml
# temp copy of deploy/mac/mistral5-nano.yaml, add under models.mistral-5-nano-uncensored:
profile-ops: true
```
```bash
RADIANCE_PROFILE_EVERY=1 build/bin/radiance --config /tmp/y.yaml > /tmp/prof.log 2>&1 &
```

The serve log gets one per-op timing table per request. Profiling walls are below the
unprofiled numbers (sync overhead): use the tables for **shares**, not tok/s. Discard the first
request after a fresh serve (cold: +0.5–0.8 s per prompt); measure warm reps alternating p821
(769 prompt tokens) and p2138 (2046 prompt tokens), 16-token greedy decode.

Latest top op table (slice 131, warm):

| shape | top ops (ms, calls) |
|---|---|
| p821 prefill | `moe_gemm_q` **587.8 (~71%)**; `gdp_chunk` 106.5 (~13%); `gemm_nt_q` ~50 (6%); `mqa_attn_sparse` 22.8; `relu2_clamped` 15.6; `ple_conv` 14.5; `logits_gemm` 13.2; `embed_lookup` 7.5 host; `dsa_token_select` 5.1 |
| p2138 prefill | `moe_gemm_q` **1532.6 (~58–63%)**; `gdp_chunk` 294.8 (~14%); `mqa_attn_sparse` 117.2; `gemm_nt_q` 99.5; `relu2_clamped` 52.8; `ple_conv` 40.1; `dsa_token_select` 33.5 host; `embed_lookup` 19.6 host; `dsa_token_score` 18.0 host |
| p821 decode | `gemm_nt_q` 68.2 (1152); `mqa_attn_sparse` 37.6 (59); `logits_gemm` 33.1 (5); `moe_gemm_q` 25.1 (318); `row_topk` 5.8; `gdp_update` 4.2 |
| p2138 decode | `mqa_attn_sparse` **94.5 (63)**; `dsa_token_score` **68.9 (63, host)**; `gemm_nt_q` 62.7 (1383); `logits_gemm` 39.5; `moe_gemm_q` 26.2 (366) |

`embed_lookup` was removed as a Metal row (126 → 127): a Metal read of the 1.50 GiB
`token_embd.weight` from the pinned host pool cost ~260 ms more at M=2046 than the host `libref`
kernel. `wres_read_rmsnorm_quant_fp8` (the 126 fusion) is in the path; `hc_enter` and
`kv_store_fp8ds` are Metal rows and are wins.

### 4-conc

`max-num-seqs: 4` (temp copy), 4 concurrent p821 × 16 tokens: 16.1–16.6 agg tok/s, wall 3.9–4.0 s
≈ 4 × ~0.9 s serial prefill + ~0.4 s decode → **prefill serialization dominated**, not
decode scheduling. No batch-prefill/scheduler tweak applied yet.

## 6. Where the Mistral rows live

- Arch plugin: `arch/mistrallarge5/` (`mistrallarge5.cpp`, `rad_block_wide_resid.h`,
  `rad_block_gdp.h`, `rad_block_sdsa.h`, `rad_block_latent_moe.h`, `rad_block_ml5_mtp.h`,
  `rad_block_vision.h`, `chat.h`).
- Metal rows table: `libr4d/r4d_ds41_ggml_metal_rows.cpp` — the `ROW_DEV_NOTUNE(name, op, cat, …)`
  entries (slices 120–126 add Mistral/NemoChonk rows: `gemm_nt_q` i8a8h, `logits_gemm`,
  `gemm_w2a8_nt_metal`, `had_quant_act_i8g`/`iq8r`, `wres_read`/`wres_write`,
  `rmsnorm_quant_fp8`, `gdp_update`, `gdp_chunk`, `ple_conv`, `mqa_attn_sparse` h256 fp8ds/bf16,
  `relu2_clamped`, `router_sigmoid_topk`, `moe_gemm_q`, `moe_gather*`, `moe_scatter*`,
  `mul_weight`, `hc_enter`, `kv_store_fp8ds`). Shape hooks live in the same file
  (`r4d_shape_…`); some ops (e.g. `mqa_attn_sparse` fp8ds) need a Metal shape hook because
  `libref`'s rejects that format.
- Kernel sources: `libr4d/r4d_ds41_attn.metal` (attention/sdsa/gdp: `DsGdpA`, `mqa_attn_sparse`,
  `ple_conv`, `relu2`), `libr4d/r4d_ds41_moe.metal` / `libr4d/r4d_ds41_moe_metal.mm`
  (`moe_gemm_q` mxfp4a8/w2a8), `libr4d/r4d_ds41_dense.metal` / `_metal.mm`,
  `libr4d/r4d_ds41_ggml.metal` / `ggml_metal.mm` (i8a8h, w2a8), plus their `.mm` launcher
  wrappers (`libr4d/r4d_ds41_attn_metal.mm` etc.). Each row's `ROW_DEV` entry names the C
  launcher (`r4d_rad_<name>_metal`) implemented in the `.mm` file.
- Host fallback: `libref` (`debug-accept-reference-kernels: true` lets it cover any op without a
  Metal row). **A declared device row owns every M** — a kernel band gate like `C_LE("M", 1024)`
  does NOT give the host fallback for larger M; remove the row instead (127's embed lesson).
- Existing reporting: `docs/reports/119…131-mistral-metal*.md`; the slice loop and rules are
  `docs/AGENT-CONTRIBUTING.md`.

## 7. MSL pitfalls that already cost a slice

1. Device pointers need the `device` address space; a missing `const device T*` or `device`
   load/store compiles wrong or crashes.
2. Don't mix `uint2` and scalar types in one threadgroup struct attribute list — use
   `[[thread_index_in_threadgroup]]` / explicit scalar attributes (slice 123).
3. Use `precise::divide` for exact quantiser math (had-quant division); the weight multiply
   needs an f32-weight arm (slice 125).
4. `moe_gemm_q` grid was `(T+255)/256` → should be `T` threads (slice 126); a wrong grid is
   silently slower or wrong.
5. `embed_lookup` via Metal reading the pinned host pool is a **big prefill loss** — leave it
   host (libref) (127).
6. Launch shape vs occupancy: `gdp_chunk` originally used one threadgroup per (head, seq):
   24 groups of 1024 threads on an 80-core M5 Ultra → ~30% of the GPU. Splitting V rows per
   head (rpg=16, 192 groups / 128 threads) gave +4.7% prefill (slice 131). Same lesson for any
   under-subscribed kernel: count groups vs GPU cores.
7. First request after a fresh serve is cold (0.5–0.8 s per prompt); first-use numbers are not
   the steady-state rate. Discard and use warm reps.
8. `RADIANCE_PROFILE_EVERY=1` tables are serialised rows; use them for shares only, never for
   tok/s.
9. `moe_gemm_q` v-form threadgroup TG: 64→32 gave +0.9%/+0.6%; TG 256 was −5%; a
   constant-memory E2M1 table was −15% (revert). Measure variants on kbench + warm e2e.
10. `rad-kbench` some `moe_gemm_q` near-zero-reference rows report `rel_l2=1.0` regardless of
    build; judge `max_abs`/baseline. `gdp_chunk` row is 40/40 pass (rel_l2 ≈ 8.7e-05).

## 8. M5 Max notes

- Same source, same kernels; build takes a few minutes more/less; expect lower prefill than
  the 80-core M5 Ultra (fewer GPU cores, lower bandwidth), decode proportional to bandwidth.
- Model is 55.15 GiB unified; a 64 GB M5 Max needs a smaller `host-pool-mib` (try 8192/16384)
  and `max-model-len: 32768` first. `placement: expert_tiered` is already what this config
  uses; `kv-cache-dtype: fp8`; `embedding-placement: ram`.
- Measure the same way: profile table shares, warm reps, quality 4/4, kbench rows.
- Report what changed per run: model, config file, binary commit, prompt size, tok/s.

## 9. What to try next (from slice 131)

- `moe_gemm_q` is still 58–71% of prefill: v-form TG32 landed only +0.9%; next is tile
  geometry / wave count / weight-layout (w2a8/w4a8/mxfp4a8 rows exist) — always kbench first.
- `gdp_chunk` after the 131 row split is ~64 ms p821 / ~187 ms p2138; try `rpg` 32 (96 groups)
  or other splits — 131 measured rpg=32 +4.2%, rpg=16 best, rpg=8 slower.
- Decode: `gemm_nt_q` w2a8 small-M (~0.5 ms/call, ~2% decode); `mqa_attn_sparse` at long ctx;
  `dsa_token_score` is host on p2138 decode (68.9 ms) — a Metal row there is a candidate;
  `logits_gemm` i8 is still not bit-exact (126 note).
- 4-conc is scheduler/batching-bound (prefill serialization), not a kernel.
- DeepSeek Metal line (after Mistral work): `128` (indexer rows4) landed opt-in; see
  `docs/reports/128-deepseek-metal-indexer.md`.
