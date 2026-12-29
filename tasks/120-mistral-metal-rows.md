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
