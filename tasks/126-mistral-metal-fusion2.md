# 126 — Mistral on Metal fusion #2: wres_read+rmsnorm fuse, moe_gemm_q restructure, last host rows, 4-conc

**Status:** ready · **Size:** L · **Base:** `night/125-mistral-metal-fusion` (`49de8401`) · **Branch:** `night/126-mistral-metal-fusion2` · **Date:** 2026-12-30

## Why

125 landed bit-exact `had_quant_act_i8g` (60/60), `row_topk` bf16 (6/6), `mul_weight` (20/20),
`router_sigmoid_topk` (10/10 tol), `moe_gemm_q` binary search; Mac `:8020` now **542.90 tok/s @769**
(1.78×) and **847.47 @2046** (2.08×) prefill; decode 16 tok **23.80 / 29.98 tok/s** (1.5×/1.6×).
Quality 4/4; gates `8b2c20ef` → `323d66c069c35799`; pushed `49de8401`. Warm-serve later request
read 807.75 prefill / 61.12 decode (cold first-request cost gone).

AMD TP4 target still far: 11,413 / 15,330 prefill, 190.9 decode. Hardware ceiling ~×6 compute /
×2 BW vs 4×R9700; aim to close as much as possible.

125 profile (769 prompt, profiled 1,848 ms): `moe_gemm_q` **631.3 ms / 438 calls (34 %)**,
`wres_read` **451.1 / 707 (24 %)**, `rmsnorm` **262.8 / 588 (14 %)**, `gemm_nt_q` 138.4 / 1584
(7.5 %), `gdp_chunk` 114.2 / 32, `mqa_attn_sparse` 61.6 / 79, `logits_gemm` 46.3 / 7, host
`hc_enter` 21.1 / 7, `embed_lookup` 15.4 / 30, `kv_store_fp8ds` 10.3 / 56, `gemm_nt` 10.2 /
`ple_conv` 15.3; `row_topk` dev 8.0. Remaining host: `hc_enter`, `embed_lookup`, `kv_store_fp8ds`.

## What (share order; timebox; keep every gate)

1. **`wres_read` + `rmsnorm` fusion (38 % combined)** — key blocker: `rmsnorm #1757` reads the
   `wres_read` output. A fused `wide_res_read_rmsnorm_dual`-style kernel (one pass reads the 3
   streams, writes the residual outputs, computes the normed/dual vector when the graph asks for
   both) or fusing the per-layer `rmsnorm` into its consumer where shapes allow; fall back to
   reading-side batching if a true fuse does not fit the graph. kbench vs libref bit/tol.
2. **`moe_gemm_q` (34 %, 438 calls, 1.44 ms/call)** — expert-coalesced / bucketed dispatch
   (spatiality: row→expert), prefill-M tile shape tuning; 125's 8-row expert-major & 4-col
   variants were slower — try a two-phase tile (compute expert buckets once per call, avoid the
   per-output search in the inner loop) or larger CTA tile for the M>16 prefill shapes. Don't
   regress decode M=1..4; re-check denormal fixture note in kbench.
3. **`gemm_nt_q` w2a8 draft-head (7.5 %, 1,584 calls)** + `gemm_nt` — small-M/w2a8 path tuning.
4. Last host rows: `hc_enter`, `embed_lookup`, `kv_store_fp8ds` (same pattern as 124/125).
5. If time: 4-conc probe on `:8020` (vs AMD 627.7 agg; not yet measured on Mac), warm-serve
   comparison (fresh vs warm first-row) so the 06:00 table is honest.

## Harness / rules

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; sync to `~/ai/src/radiance-mac`; build
  `cmake --build build --target libr4d -j8`; artifacts `~/m126/`; config `deploy/mac/mistral5-nano.yaml` (`:8020`).
- **Window:** AMD `:8010` stays UP (200). Mac daily `:8000` UP; stop over ssh, confirm 000; RESTORE
  at end (`cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh > /tmp/mac-daily-restore8.log 2>&1 &`,
  wait 200) even partial. **After restore, do one tiny generation check on DeepSeek `:8000`** (model
  id is `DeepSeek-V4.1-Flash`, not lowercase) because the shared build's new `libr4d.so` is loaded by
  the daily.
- Harbor gate `radiance-1214-hip` pre/post edits; no literal `git push ... main` / `-f`; push branch
  name; ls-remote == HEAD. kbench per row; quality 4/4; measure vs 125; report
  `docs/reports/126-mistral-metal-fusion2.md`; Result; ONE MEMORY line; hard stop 120 min.
