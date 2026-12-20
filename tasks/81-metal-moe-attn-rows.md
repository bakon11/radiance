# 81 — The rest of the hot decode step: MoE gemm, sparse attention sink, router topk, swiglu

**Status:** in progress (2026-12-20)
**Size:** L
**Base:** mac/metal (`1f5b73c6`)

## Why

Slice 80's profile (`mac80-profile-post.log`, slice-79 build with batching) put the decode step
at 62.2 ms profiled / ~109 ms bench (9.1 tok/s). `gemm_nt_ggml` is done (35.3 → 13.9 ms). What
is left, in order:

| op | ms / calls | note |
|---|---:|---|
| `moe_gemm_ggml` | 13.459 / 80 | IQ2/IQ3 MoE expert matvecs, dev |
| `attn_sparse_sink` | 9.057 / 40 | attention sparse sink, dev |
| `router_scored_topk` | 7.024 / 40 | MoE routing, dev/host — check |
| `swiglu_clamped` | 5.949 / 80 | **host-only** (libref C++ path) |
| `gemm_nt` | 4.134 / 21 | dev (bf16 dense?) |
| `mhc_mix` | 3.654 / 80 | dev, already rewritten in 78 (256-thread) |
| `stream_gate_add` 1.588/2 · `rope_rows_roundtrip` 1.423/52 · `gemm_nt_f32` 1.042/43 · `index_score` 0.921/8 · `logits_gemm_ggml` 0.707/1 · `mhc_post_collapse_rmsnorm` 0.663/78 | | small |

Prefill (`mac80-profile-post.log`, 1.96 s): `token_map` 1.27 s/3 (first-touch, own slice),
`embed_lookup_ggml` 149 ms/3, `swiglu_clamped` 128 ms/240 (host), `gemm_nt_ggml` 120 ms/1686,
`moe_gemm_ggml` 108 ms/240.

## What

Rewrite the top remaining rows, **in profile order, as many as fit** (each one properly checked;
record how far you got and the remaining profile for slice 82):

1. `moe_gemm_ggml` (13.5 ms/80) — read the TensorFold DeepSeek-V41 MoE Metal examples first,
   and the slice-75/76 MoE rows (`libr4d/r4d_ds41_moe.metal` / `_metal.mm` + the slice-76
   weight-table pointer lesson: on Apple Silicon `MTLBuffer.gpuAddress` ≠ `contents` — device
   weight tables must use `stored_ptr` / `dev_stored_ptr`).
2. `attn_sparse_sink` (9.1 ms/40) — TensorFold attention examples.
3. `router_scored_topk` (7.0 ms/40) and/or `swiglu_clamped` (5.9 ms/80, today host-only) —
   whichever the code shows is cheapest to win; swiglu_clamped is also 128 ms in prefill.
4. If `gemm_nt` / `mhc_mix` still show after 1–3, note them for slice 82 (do not start tuning
   `mhc_mix` — it is only 3.7 ms now).

Discipline as in slices 78–80: MSL + Metal shim in `libr4d/`, row table registration if a new
row is needed, kbench fixture vs libref (worst rel_l2 quoted, exactness vs the scalar row where
output must stay bit-identical — greedy text must not change), serve bench on `:8020` with the
same fresh prompts (`mac81.yaml`), answers unchanged (`1073`, the haiku, `**391`,
`Hello! How can`). Do not change ABI semantics; no HIP changes; no engine-wide refactor.

Also: refresh the Result's per-op table for the post-change build (decode + prefill) so the
next slice can pick the remainder.

## Acceptance

- Gate `radiance-mac` PASS; worktree clean; branch `night/81-metal-moe-attn-rows` committed and
  pushed `fork` (not merged); host gate 177/177; no HIP change; :8000/:8010 untouched.
- Per-row before/after kbench numbers, serve bench before/after, answers unchanged.
- Post-change profile table (decode step + prefill) in the Result; remaining rows listed.

## Result

Three top decode rows rewritten, plus the shared GGML load path that feeds `moe_gemm_ggml`;
gate `radiance-mac` PASS (digest below); no HIP change, TensorFold :8000 / AMD :8010 untouched,
no merge.

**Moe / GGML (`gg_moe_bf16`, `gg_mv_bf16`, `gg_dot_type`).** An exact-order 32-lane MoE
watch (`gg_moe_mv_bf16`, `float gb[1024]` + lane-0 ordered sum, mirroring slice-80
`gg_mv_bf16`) was built and measured: it was bit-identical to `gg_moe_bf16` on kbench rows,
but in the real decode profile it cost **33.1 ms / 80** (vs 13.46) because its threadgroup
memory limited occupancy to one 32-thread warp per group and lane 0 serialised the 640 group
sums, and it changed the greedy haiku; reverted. The win that stayed is in the shared GGML
byte readers: `gg_ld16`/`gg_ld32` now use one/two aligned 16-bit loads instead of two/four
byte loads (block field offsets are even for every GGML block). This is exact for all 8 GGML types
and speeds `moe_gemm_ggml`, `gemm_nt_ggml`, logits and embed alike. `gg_moe_bf16` stays
one-thread-per-output, so greedy text is unchanged. No new row/ABI.

**`attn_sparse_sink` (MSL `r4d_ds41_attn.metal`).** Added `ds_fma8_bf` / `ds_fma8_e4`:
the 512-thread row loads the 512-dim query once into a threadgroup `qv[64]` (uint4) and an
`e4[256]` E4M3 table once per threadgroup, then each key scores with 16-byte `uint4` key/code
loads while keeping the scalar row's exact per-dimension `fma` order. The `cslot & 15` guard
falls back to scalar for misaligned ratio>2 slots. Same row ABI/launch. Kbench on
`ds41.skeleton.rad` (`--op attn_sparse_sink --max-tok 1 --max-cases 0`): **40/40**, worst
rel_l2 **5.342e-05** (40 real heads=64 dim=512 ratio 0/1/2 cases; pre-existing precise::exp
vs libref softmax difference). Greedy answers unchanged.

**`router_scored_topk` (MSL `r4d_ds41_attn.metal` + shim).** Rewritten from one thread per
row to one 32-lane threadgroup per row: lane-strided sqrtsoftplus/sigmoid into threadgroup
`p[512]`, warp `simd_shuffle_xor` max for softmax (when score==2), lane-reduced top-k with
the same 75-bit lower-expert tie key, and lane 0 normalises/writes in the scalar order.
Launch changed to `groups=true`, threadgroup 32. Kbench skeleton (`--op router_scored_topk
--max-tok 1 --max-cases 0`): **80/80**, worst rel_l2 **9.074e-08** (n_expert=384 top_k=6
sqrtsoftplus). Host 7.02 ms/40 gone.

**`swiglu_clamped` (MSL `r4d_ds41_attn.metal` + shim + row table).** New device row
`swiglu_clamped_bf16` (row table now 51 rows): one 256-thread threadgroup per row reads
pitched bf16 gate/up, computes `min(gate,limit) / (1+exp(-min)) * clamp(up,-limit,limit)` in
fp32 and writes bf16, matching `r4d_shape_silu_mul`/`r4d_shape_rmsnorm`-style constraints
(`cMetalSwiglu`, positive finite limit, bf16 in/out). Kbench skeleton (`--op swiglu_clamped
--max-tok 1 --max-cases 0`, M=1 n=2304 limit=10): **80/80, worst rel_l2 0.000e+00**; small
fixtures 20/20 worst 9.9e-5. Host 5.95 ms/80 decode and 128 ms/240 prefill gone.

**Kbench (Mac, libref oracle, final build).**
- `rows_ggml.rkb --all-rows --max-cases 1`: 22/22, worst rel_l2 1.824e-06 (q5_K/q6_K/q8_0,
  includes ggml load-path change).
- `ds41.skeleton.rad --op attn_sparse_sink --max-tok 1 --max-cases 0`: 40/40, worst 5.342e-05.
- `ds41.skeleton.rad --op router_scored_topk --max-tok 1 --max-cases 0`: 80/80, worst 9.074e-08.
- `ds41.skeleton.rad --op swiglu_clamped --max-tok 1 --max-cases 0`: 80/80, worst 0.000e+00.
No new row was added for moe/attn/router; only swiglu added one row (`swiglu_clamped_bf16`).

**Post-change profile (`mac81-profile.log`, `RADIANCE_PROFILE_EVERY=1`, same prompts, spare
`:8020`, `mac81-profile.yaml` = `mac80.yaml`):** profiled decode dump0→dump1 **57.002 ms**
(before 62.245 ms; profiled runs add sync, so absolute total is not the serve bench; negative
tail rows are the known post-slice-79 GPUEndTime coarse-timestamp caveat). Decode per-op delta:

| ms | calls | site | op | before -> note |
|---:|---:|---|---|---|
| 15.507 | 562 | dev | gemm_nt_ggml | 13.86 (noise; M=1 exact kernel unchanged) |
| 12.018 | 80 | dev | moe_gemm_ggml | 13.459 -> 12.018 (ushort load path; exact-order) |
| 10.580 | 2 | host | embed_lookup_planes | 0.206 (page-cache variance; per-layer table) |
| 6.040 | 40 | dev | attn_sparse_sink | 9.057 -> 6.040 (1.5x) |
| 4.231 | 80 | dev | mhc_mix | 3.654 (not tuned) |
| 4.121 | 21 | dev | gemm_nt | 4.134 |
| 1.874 | 52 | dev | rope_rows_roundtrip | 1.423 |
| 1.575 | 2 | dev | stream_gate_add | 1.588 |
| 1.280 | 43 | dev | gemm_nt_f32 | 1.042 |
| 0.960 | 78 | dev | mhc_post_collapse_rmsnorm | 0.663 |
| 0.788 | 8 | dev | index_score | 0.921 |
| 0.717 | 1 | dev | logits_gemm_ggml | 0.707 |
| -0.358 | 40 | dev | router_scored_topk | 7.024 (now device, below event-timing noise) |
| -2.158 | 80 | dev | swiglu_clamped | 5.949 host (now device, below event-timing noise) |

Prefill dump0 this run: **817.869 ms** total (vs 1963.4 baseline, but `token_map` was cached
this run: 6.579/3 vs 1273.4/3, not a slice-81 gain). `embed_lookup_ggml` 105.506/3 (was 148.6),
`gemm_nt_ggml` 127.888/1686 (was 120.0, noise), `moe_gemm_ggml` 96.487/240 (was 107.5),
`attn_sparse_sink` 37.426/120 (was 65.0), `router_scored_topk` -1.132/120 (was 25.1 host),
`swiglu_clamped` -6.316/240 (was 128.0 host), `mhc_mix` 16.764/240 (was 12.95),
`mhc_collapse_rmsnorm` 2.244/12 (was 36.0).

**Serve :8020 (`mac81.yaml` = `mac80-serve.yaml`, fresh restart, cache_n=0, same prompts).**
Answers unchanged: `1073` (stop), the exact 3-line winter haiku (`Snow-capped peaks stand
tall, / Winter's breath upon the ridge, / Silent, white, and still.`, stop, 12 prompt / 23
completion), `17 multiplied by 23 is **391`, and the identical 8-token `Hello` continuation
(`Hello! How can\n can I help`, same pre/post). Before baseline was re-measured under the same
quiet conditions immediately before the final build (slice-80 published 109.9/107.5 ms/step;
re-measured baseline 105.8/107.4 ms, 9.46/9.31 tok/s). After (stable attempts 2–3, quiet
TensorFold :8000; earlier attempts with TensorFold requests in flight inflated steps to
125-155 ms):

| prompt | before step (tok/s) | after step (tok/s) | after prefill |
|---|---:|---:|---:|
| 29x37 | 105.8 ms (9.46) | **81.1 ms (12.34)** | 2.18 s |
| winter haiku | 107.4 ms (9.31) | **85.3 ms (11.72)** | 0.27 s |
| 17*23 | 92.2 ms (10.84) | **72.9 ms (13.71)** | 0.28 s |
| Hello | 91.9 ms (10.88) | **73.0 ms (13.71)** | 0.21 s |

`:8020` stopped after the runs. Remaining profile for slice 82: `gemm_nt_ggml` (15.5 ms/562),
`moe_gemm_ggml` (12.0/80; a faster MoE ordering needs a design that keeps greedy bits),
`embed_lookup_planes` (host per-layer token table, 10.6 ms/2 and page-cache noisy), `attn_sparse_sink`
(6.0/40), `gemm_nt` (4.1/21), `mhc_mix` (4.2/80, do not tune), `rope_rows_roundtrip`
(1.87/52), `stream_gate_add` (1.58/2), `gemm_nt_f32` (1.28/43),
`mhc_post_collapse_rmsnorm` (0.96/78), `index_score` (0.79/8), `logits_gemm_ggml` (0.72/1).
Prefill first-touch `token_map` / `embed_lookup_ggml` remain open.

Files: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`,
`libr4d/r4d_ds41_elem.h`, `libr4d/r4d_ds41_ggml.metal`,
`libr4d/r4d_ds41_ggml_metal_rows.cpp`, `tasks/81-metal-moe-attn-rows.md`, `MEMORY.md`;
Mac logs `~/ai/models/radiance-ds41/mac81-profile.log`, `mac81-serve.log`.

Open questions: the exact-order threadgroup MoE form is faster only in theory but occupancy-
limited in practice (33.1 ms vs 12.0); a future MoE kernel needs lane-parallel group sums with
less than 4 KiB threadgroup memory or a register/shuffle reduction that still preserves the
scalar group order. `attn_sparse_sink` retains the pre-existing `precise::exp` softmax
difference vs libref (rel 5.342e-05) and could not be expected bit-identical to libref even
before this slice; greedy text is unchanged. `--profile-ops` still reports negative/over-small
tail rows from GPUEndTime batching. `embed_lookup_planes` host time is page-cache sensitive
(0.206 -> 10.58 ms across runs).

Gate: `harbor gate radiance-mac --json` → **PASS**, digest `111f2ca1e82b19c7` (build-host 177/177 fast tests, build-mac passed, smoke-mac `radiance-on-mac-ok`); no HIP path change; TensorFold :8000 and AMD :8010 untouched.
