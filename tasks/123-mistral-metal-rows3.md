# 123 — Mistral on Metal rows #3: `mqa_attn_sparse` (+ `ple_conv` / `gdp_chunk` / `relu2_clamped`), logits exactness

**Status:** ready · **Size:** L · **Base:** `night/122-mistral-metal-rows2` (`613789a4`) · **Branch:** `night/123-mistral-metal-rows3` · **Date:** 2026-12-30

## Why

122 landed (`w2a8` draft_head + small-M `i8a8h`, bit-exact): decode **3.35 tok/s** @769 /
**2.76** @2046 (120: 1.23 / 0.83), prefill **12.84 / 6.91 tok/s** (+4 % only). Profile 769-tok
prefill (66.28 s): `mqa_attn_sparse` **34.20 s 51.6 %** (77 calls, host libref; 71 % at ~2k),
`ple_conv` 7.57 **11.4 %**, `gdp_chunk` 7.19 **10.9 %**, `relu2_clamped` 4.67 **7.0 %**,
`gemm_nt_q` 4.63 7.0 % (i8a8h prefill; w2a8 13.5 ms), `wres_write` 1.69, `rmsnorm_quant_fp8` 1.54,
`moe_gemm_q` 1.14, `gdp_update` 0.97, `wres_read` 0.74, `had_quant_act_i8g` 0.68,
`kv_store` 0.28, `rmsnorm` 0.26.

`mqa_attn_sparse` (head_dim 256, `kv_dtype fp8_ds`, 16 heads, 1 KV head) is still host libref.
HIP rows exist for reference: `mqa_attn_sparse_h256_bf16`, `mqa_attn_sparse_h256_fp8ds`
(`libr4d/r4d_rows.cpp` ~3342-3350).

## What

1. **`mqa_attn_sparse` Metal row** — port the HIP `h256_fp8ds` (+bf16 if cheap) path to Metal:
   MSL kernel + `.mm` launcher + `ROW_DEV` entry with the HIP declare conditions copied
   exactly. kbench gate vs ref (`rel_l2`/tol per the op; record honestly; aim bit-exact).
2. **`ple_conv` (11.4 %) + `gdp_chunk` (10.9 %) + `relu2_clamped` (7.0 %)** Metal rows — cheap
   prefill wins; port from HIP rows the same way.
3. optional: `logits_gemm` i8 exactness chase (1.7e-3 formula-level; outputs differ 2/4 prompts
   vs 119) — record, do not block.
4. Measure Mac `:8020` vs 122 rates (own ~800 / ~2k prompts; profile shares); quality sanity.
5. Deliver `docs/reports/123-mistral-metal-rows3.md`, Result, ONE MEMORY line, push fork
   `night/123-mistral-metal-rows3`. Harbor gate `radiance-1214-hip` before code edits.

## Harness

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; artifacts `~/m120/`; config
  `deploy/mac/mistral5-nano.yaml` (`:8020`); Mac daily `:8000` (stop over ssh
  `pkill -f serve-mac-daily.sh`; restore `cd ~/ai/src/radiance-mac && nohup
  ./scripts/mac/serve-mac-daily.sh > /tmp/mac-daily-restore5.log 2>&1 &`, wait 200).
- **Window:** AMD `:8010` MUST stay UP (`curl http://127.0.0.1:8010/health` == 200 before stopping
  Mac daily). Restore Mac daily at the end even if partial.
- Harbor hook: no literal `git push ... main` / `-f`; fork=GitHub; push branch name.
- Hard stop 120 min.
