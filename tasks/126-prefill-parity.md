# 126 — prefill parity: 1.25k → 5k tok/s (mlx-serve does 4.7–5.4k on the same chip)

**Status:** done
**Size:** L · **Base:** `mac/metal` @ `17e96dee` · **Branch:** `night/126-prefill-parity`
**Deadline: report + push by 04:00 CST (review + merge have to happen by 07:00).**

## Result

Lever (a) dense `gemm_nt_ggml` W4A8 landed. Fresh post-124/125 profile: one 22k chunk 4061.7 ms
(`moe_gemm_ggml` 1359.7 / `gemm_nt_ggml` 1151.8 / `attn_sparse_sink` 810.9 / `gemm_nt_f32`
203.2 / `mhc_mix` 124.6 / `gemm_nt` 100.6; doc dump 7792.6 with `token_map` 4077.8 noise).
MLX's W4A8 pattern (int8 x + int8 weight `matmul2d`, int32 cooperative dest, scales outside the
MMA) applied to dense q8_0/q5_K/q6_K: `gg_quant_x_i8`, `gg_unpack_i8_q8/q5/q6` (once per
call), `gg_nax_dense_i8` (BM64×BN128×BK32, 8 SG), `gg_dense_i8_m` + per-stream scratch,
`RADIANCE_DENSE_I8=0` off switch, fallback to half NAX on any error. Row bench old vs new:
1.74–2.51× on the large q6/q5 rows (q8 1.28×), rel_l2 4.5e-3–6.3e-3. Same-binary engine A/B
(`RADIANCE_DENSE_I8` 0/1, fresh serve, `:8020`, TF `:8000` live q=1): 22k **1271→1432 tok/s
(+12.7 %)**, **1270→1428 (+12.5 %)** (third pair 1121→1426, +27 %), doc-2337 **830→987
(+18.9 %, −447 ms)** with identical doc text. Kbench floors unchanged (rows_ggml 22/22 … rec97
4/4); fixtures are N=200 so the new path is covered by the row bench, not kbench. ≥20 % met on
dense rows and doc, not on the quiet 22k row (dense family 28 % → chunk −13.5 %); next: MoE
prefill (b), `attn_sparse_sink` NAX (c), dense BM=128 / unpack redundancy. Report
`docs/reports/126-prefill-parity.md`; code gate `fd2ebf07e63a2523` PASS on `bd5fe799`; final
gate `c04e45fce17c8711` PASS on `6238e00d`; fork `night/126-prefill-parity`; no merge.

## What

mlx-serve (v26.12.6) on an M5 Ultra 256 GB runs DeepSeek-V4.1-Flash-1214 at **4,746–5,394 tok/s prefill** from 8k to 256k context (bohemiansilicon.com blog, 19 Dec 2026, MLX 256GB build `botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB`, DSpark on, temp 0, 3 runs median). Our live prefill is **1,249 tok/s @22k / 1,178 @112k** (125 report) and doc-2337 is 943 tok/s (106). Target: close the 4× gap.

## How

1. **Profile first**: `:8020`, current build (124+125+123 all in `17e96dee`), 22k prompt, per-family device ms of one 6144-token chunk step the way 124 did (its report §"Prefill chunk at the same 22k prompt"): `moe_gemm_ggml`, `gemm_nt_ggml`, `attn_sparse_sink`, `index_score`, `gemm_nt`, `gemm_nt_f32`, `mhc_mix`, `embed_lookup_ggml`. Also get the 112k chunk if cheap.
2. **Research** (web + our tree): what does MLX / mlx-serve do for M5 prefill that we don't? Metal 4 `matmul2d`, int8 activations (W4A8), int8 weight unpack once per call, attention (sdpa/NAX), MoE sorted tiles. Read `docs/plans/prefill-1k.md` (§99–101 levers), reports 98–106 (what already landed: i8 NAX MoE, NAX attention, uncompensated dense, indexer parallel, embed/scatter, one-chunk, narrow MoE tiles). arXiv 2611.00486 (M5 int8×int8 matmul2d = 2× fp16 rate; W4A8 1.37–1.90× faster than MXFP4 quantized_matmul at 512–4096 tok). omlx #5031 (bounded buffer pool, +43–48 % prefill on M5 Ultra — check whether our Metal executor allocates per layer, `core/device/metal.cpp` m_alloc).
3. **Land the largest single lever** whose expected win is ≥20 %:
   - (a) dense `gemm_nt_ggml` int8 activations (W4A8): unpack a layer's weights once per call to int8, then int8×int8 matmul2d;
   - (b) MoE prefill still 29 % after 106 — what's left (gate/up split, tiles, i8 gate)?
   - (c) `attn_sparse_sink` prefill (423 ms doc / 807 ms @22k pre-124) — NAX sparse sink;
   - (d) whatever the fresh profile puts first.
   Pick one, bench-first (row bench), gate on the 22k prefill row + kbench.
4. Report `docs/reports/126-prefill-parity.md` (before/after prefill tok/s @22k, doc, family table) + Result + MEMORY; gate PASS; push `night/126-prefill-parity`; no merge.

## Acceptance

- Fresh post-124/125 prefill profile at 22k (family ms) committed in the report.
- One landed lever with row bench before/after + exactness (bitdiff / kbench), prefill tok/s @22k before → after (and doc if cheap), gate PASS.

## Constraints

- **Mac is free now** (no flag to wait on). ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE — leave it alone** (its pid will change under you: we are merging 121/125 and restarting it — that is us, not a failure).
- **The Mac tree `~/ai/src/radiance-mac` is shared**: our merge wave will rsync+build main over it while you work. Your gate rsyncs your worktree there itself — after our sync, re-run your gate (or `scripts/mac/mac-build.sh`) before trusting the Mac build. If `dlopen` complains about an unknown `_r4d_*` symbol: `make -C build clean` then rebuild.
- Repo root `/home/don/llms/models/research/radiance-mac`; worktree `.worktrees/night/126-prefill-parity`.
- Commit as baKon <mike.ski83@gmail.com>. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/126-prefill-parity` (delete remote branch first if non-ff).
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD" --json`.
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
