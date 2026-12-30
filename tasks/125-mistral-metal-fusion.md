# 125 — Mistral on Metal: fusion / big-kernel slice (moe_gemm_q, had_quant_act_i8g, wres_read+rmsnorm, gemm_nt_q w2a8, last host rows)

**Status:** ready · **Size:** L · **Base:** `night/124-mistral-metal-rows4` (`3b865a47`) · **Branch:** `night/125-mistral-metal-fusion` · **Date:** 2026-12-30

## Why

124 landed the last four profiled host rows (`wres_write`, `rmsnorm_quant_fp8`, `gdp_update`,
`wres_read` all `site=dev`): Mac `:8020` now **304.35 tok/s @769** (2.81x) and **407.14 @2046** (3.21x)
prefill; decode 16 tok **15.86 / 18.37 tok/s** (1.93x/1.99x). Quality 4/4; gate `55e3743ed341ed39`.

Goal from Bakon: Mistral on Metal at AMD TP4 speeds (11,413 / 15,330 prefill; decode 190.9;
4-conc 627.7) by 06:00 CST. 124's fresh profile (mixed runs) says the next slice must attack the
big DEV kernels + the last host rows, not more single-op rows.

Post-124 profile leaders (aggregate over 7 profiled totals; shares are indicative):
`moe_gemm_q` 23.4 % dev (N=4096 K=768 n_expert=512 top_k=10 group=128 mxfp4a8, 2394 calls),
`had_quant_act_i8g` 21.7 % dev (n=12288 group=128, 8118 calls), `wres_read` 15.6 % dev (39 calls),
`gemm_nt_q` 9.4 % dev (`mtp.draft_head` w2a8 N=262144 K=3072, 8640 calls), `rmsnorm` 9.2 % dev
(105 calls), `gdp_chunk` 3.8 % dev; then host `router_sigmoid_topk` 3.8 %, `row_topk` 2.9 %
(N=262144 R=8), `mul_weight` 2.6 %, `hc_enter` 0.7 %, `embed_lookup` 0.5 %; `mqa_attn_sparse`
1.6 %, `moe_scatter_inv` 1.4 %, `logits_gemm` 1.2 %, `ple_conv` 0.5 %, `relu2_clamped` 0.4 %.

## What (share order; one target per pass; timebox each)

1. **`moe_gemm_q` (23 %)** — Metal path for MXFP4 experts; options: expert-coalesced/indirect
   dispatch (GPU bucketing + indirect grid as other engines), bigger/better tiles for the
   prefill + decode shapes, avoid per-call launch waste (2394 calls).
2. **`had_quant_act_i8g` (22 %)** — 8118 calls, n=12288 group=128; vectorize/unroll int8 quant or
   fuse it into its consumer (gemm_nt_q i8g path) where the launch cost dominates; keep exactness.
3. **`wres_read` (15.6 %)** + `rmsnorm` (9.2 %) — fuse wide-res read with rmsnorm
   (`wide_res_read_rmsnorm_dual` pattern) or tune the read; 39 calls so it is per-call heavy.
4. **`gemm_nt_q` w2a8 draft-head (9.4 %, 8640 calls)** — small-M/draft shape tuning; also look at
   the spec path (draft depth / acceptance) — don't break current acceptance.
5. Last host rows if time: `router_sigmoid_topk`, `row_topk`, `mul_weight`, `hc_enter`,
   `embed_lookup` — same pattern as 124 (MSL + .mm + ROW_DEV in `r4d_ds41_ggml_metal_rows.cpp`).

## Harness / rules

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; sync to `~/ai/src/radiance-mac`; build
  `cmake --build build --target libr4d -j8`; artifacts `~/m125/`; config `deploy/mac/mistral5-nano.yaml` (`:8020`).
- **Window:** AMD `:8010` stays UP (200 before stopping anything on Mac). Mac daily `:8000` UP; stop
  over ssh (`pkill -f serve-mac-daily.sh`), confirm 000; RESTORE at end
  (`cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh > /tmp/mac-daily-restore7.log 2>&1 &`,
  wait 200) even if partial.
- Harbor gate `radiance-1214-hip` before code edits (armed tree only). No literal `git push ... main` / `-f`.
- kbench vs libref per row; end-to-end quality 4/4; measure vs 124; restore Mac daily; report
  `docs/reports/125-mistral-metal-fusion.md`; Result; ONE MEMORY line; push fork. Hard stop 120 min.
