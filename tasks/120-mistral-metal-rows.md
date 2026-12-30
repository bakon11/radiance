# 120 — Mistral on Metal rows #1: `gemm_nt_q` (i8a8h) + `logits_gemm` (+ gemm_nt/rmsnorm retune probe)

**Status:** ready · **Size:** L · **Base:** `night/119-mistral-metal` (`6351a77e`) · **Branch:** `night/120-mistral-metal-rows` · **Date:** 2026-12-29

## Why

119 served Mistral 5 Nano (`mistral-5-nano-uncensored-iq8r-rtn.rad`) on the Mac Metal build but CPU-slow
(prefill 4.46 tok/s / decode 0.76 tok/s): the IQ8R trunk encodes as `i8a8h` (int8 rotated-128 weights +
rotated int8 activations, group 128) and **no Metal row exists for `gemm_nt_q` (i8a8h) or `logits_gemm`**
— they fall to `libref`. Measured: `gemm_nt_q` **51.4 %** of prefill / 51–52 % per decode verify step;
`logits_gemm` 24.7–27 % of decode steps; `mqa_attn_sparse` 17 % → 38 % with context; `gemm_nt` (bf16
Metal row, site=dev) 7.1 % but 0.4 s/site at N=96 K=3072 bf16 — anomalously slow; `rmsnorm` 6.4 % (`dev`)
168 ms/call at n=3072 — anomalously slow too.

## What

1. **`gemm_nt_q` i8a8h Metal row** — int8 GEMM_nt with per-(row,128) bf16/f32 scales over rotated
   weights and rotated i8 activations (see HIP rows `gemm_i8a8_nt_m16` / `gemm_i8a8_tiled` in
   `libr4d/r4d_rows.cpp` ~5288-5400 and the i8 metal helpers in `libr4d/r4d_ds41_ggml_i8.metal`:
   `gg_w_grp_i8`, `gg_nax_dense_i8`; the activation comes from `had_quant_act_i8g`/`had_quant_act_iq8r`
   — already a CPU Metal row added in 119). Write an MSL kernel + `.mm` launcher + `ROW_DEV` entry in
   `libr4d/r4d_ds41_ggml_metal_rows.cpp` named `gemm_nt_q` claiming the i8a8h shape (match the
   declaration precisely: `dtype i8a8h`, `a_order token`, `a_group 128/256`, `group 128`, etc. —
   copy the declare conditions from the HIP row). Bit-identical to libref (or gated tol; record).
2. **`logits_gemm` Metal row** for Mistral's int8 `output.weight` (N=262144 K=3072 → check dtype; it is
   an i8 lm_head per 119 profile). Reuse the i8 machinery; N huge → tile over vocab, one row per token;
   add the row to the same file (op `logits_gemm`, vocab domain).
3. **Probe the two anomalous dev rows** (`gemm_nt` N=96 K=3072 bf16 0.4 s/site, `rmsnorm` n=3072 168 ms/call):
   reason (shape? grid? dispatch?) — if a one-line tune fixes it, do it; otherwise record.
4. **Measure** on the Mac :8020 window (daily stopped; AMD :8010 untouched): prefill 760-tok & 2019-tok,
   16-token decode, profile shares, 4-prompt quality sanity — vs 119 baseline (170.45 s / 532.06 s / 0.76
   tok/s). Bit-exactness of outputs vs 119 (md5 compare the same prompt) is the gate.

Deliverable: `docs/reports/120-mistral-metal-rows.md` (rows, exactness, numbers), Result, ONE appended
`MEMORY.md` line, push fork `night/120-mistral-metal-rows`. Gate (harbor `radiance-1214-hip`), ctest
subset on Mac if changed host code. Restore Mac daily; verify :8000/:8010. Hard stop 150 min.

## Harness

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; daily pid 14156 RC8-replaced 2.14 on :8000;
  mistral config `deploy/mac/mistral5-nano.yaml` (port 8020); build `~/ai/src/radiance-mac/build`
  (2.14, night/119 tree). Logs `~/m119/` on Mac; 119 results in docs/reports/119-mistral-metal.md.
- Harbor hook: no `git push ... main` literal / -f on same command line; fork=GitHub; push branch name.

## Result

**Status:** done (partial gate — see exactness) · 2026-12-29 · branch `night/120-mistral-metal-rows` (fork, pushed)

- **`gemm_nt_q` i8a8h Metal row** added (MSL `gg_nax_gemm_i8a8h` 64×128×128 matmul2d +
  `gg_i8a8h_row` + `i8a8h_gemm_m` launcher + `ROW_DEV gemm_i8a8h_metal`): **bit-identical to
  libref**, kbench `--op gemm_nt_q --max-cases 0` → **2160 checked, 2160 passed, worst rel_l2
  0.000e+00**. (The dead child's rel_l2≈0.70 was the NAX launch tg 128 instead of 256 for
  `execution_simdgroups<8>`; fixed.) NAX path 91–413 µs/call, row path 0.7–6.7 ms at decode M.
- **`logits_gemm` i8 Metal row** for the joined `i8lm.r128` head added (serial per-output f32
  chain; launcher refuses plain bf16 heads so they stay host): kbench 6/6 pass tol 8.0e-3,
  worst `rel_l2 = 1.743e-03` — **not bit-exact**; several summation variants give the same
  ~1.7e-3 error, formula mismatch unresolved. Served quality 4 sanity prompts: Paris ✓, 391 ✓,
  `Red, green, blue` ✓ (46 tok vs 119 43), cash wording `quick access` vs 119 `easy access`
  (72 tok) → **md5 output-bit-exactness gate vs 119 NOT met on 2/4 prompts** (119 has no logits
  row; a byte-exact logits row is required before this row can claim the gate).
- **Probe** of `gemm_nt` (0.4 s/site) and `rmsnorm` (168 ms/call): both were the GB-offset
  `setBuffer:offset:` page-mapping cliff; fixed by carrying xoff/woff/yoff in `DsDenseNorm` and
  `yoff` in `DsCastA` (args) + zero buffer offsets. kbench rmsnorm+gemm_nt 260/260 pass (worst
  1.76e-4); engine 821-prefill `rmsnorm` 1.1 ms (was 11.265 s), `gemm_nt` 13.6 ms (was 12.57 s).
- **Measured Mac :8020 (profiled, daily stopped, AMD :8010 up 200)**: own scene prompts 821 /
  2138 tokens (119: 760 / 2019): prefill **66.62 s (12.32 tok/s)** vs 119 170.45 s (4.46) =
  2.76×; **323.74 s (6.60 tok/s)** vs 532.06 s (3.80) = 1.74×; 16-token decode **12.16 s
  (1.23 tok/s, draft 19/11)** vs 19.64 s (0.76, 16/14); **18.15 s (0.83, draft 20/9)** vs 21.80 s
  (0.689, 17/12). Shares after: 821-prefill `mqa_attn_sparse` 52.2 %, `ple_conv` 12.3 %,
  `gdp_chunk` 11.4 %, `gemm_nt_q` 7.3 % (host w2a8 draft 1.1 s + dev trunk 3.72 s), `relu2` 7.0 %;
  2k-prefill mqa 71.1 %, gemm_nt_q 5.3 %; decode step (1.99 s) `gemm_nt_q` 69.7 % (host **w2a8
  draft_head 1.107 s** + dev 0.279 s), mqa 17.9 %, `gdp_update` 6.4 %, `logits_gemm` 0.0048 s
  (was 1.464 s). Plan order next: w2a8 draft_head row; small-M i8a8h row path; mqa_attn_sparse;
  logits exactness.
- Gate: harbor `radiance-1214-hip` **PASS** `43bf9f8368399241` (configure+build 810.7 s, on this
  worktree; host-compiled sources unchanged after — Metal-only edits). report
  `docs/reports/120-mistral-metal-rows.md`, artifacts `~/m120/`.
- Mac state restored: `:8020` down, `:8000` daily HTTP 200 (loaded on card 15.1 s, 164.80 GiB,
  listening; kernel selection identical), `:8010` 200 untouched.
