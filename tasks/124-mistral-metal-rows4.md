# 124 — Mistral on Metal rows #4: `gdp_update` + remaining host ops, logits i8 exactness

**Status:** ready · **Size:** M/L · **Base:** `night/123-mistral-metal-rows3` (`874c18c3`) · **Branch:** `night/124-mistral-metal-rows4` · **Date:** 2026-12-30

## Why

123 landed the four prefill hotspots on Metal rows (`mqa_attn_sparse` h256 fp8_ds + bf16,
`ple_conv`, `gdp_chunk`, `relu2_clamped`): Mac `:8020` now **108.31 tok/s @769** (8.4× vs 122),
**126.84 @2046** (18.4×); decode 16 tok **8.22 / 9.24 tok/s**. Quality 4/4.

Remaining profiled cost: `gdp_update` still host on Mac (decode verify), `wres_write` ~1.69 s,
`rmsnorm_quant_fp8` ~1.54 s (122 profile), `gemm_nt_q` ~4.6 s, `moe_gemm_q` ~1.14 s, `wres_read`,
`had_quant_act_i8g`, `kv_store`, `rmsnorm`; `logits_gemm` i8 exactness unresolved (tol-pass,
outputs differ 2/4 prompts vs 119).

## What

1. Profile the current build (769 prefill + decode verify) and list host ops by share.
2. **`gdp_update` Metal row** (HIP ref `gdp_update_k128_bf16` in `libr4d/r4d_rows.cpp` ~4847) —
   port; declare exactly; kbench gate.
3. Next host ops by share: `wres_write`, `rmsnorm_quant_fp8`, `moe_gemm_q` (if host), `wres_read`
   — port the top ones the same way (HIP rows in `r4d_rows.cpp` ~5580, ~5819).
4. optional: `logits_gemm` i8 exactness chase (formula 1.7e-3; record; don't block).
5. Measure `:8020` vs 123 rates; quality sanity; report `docs/reports/124-mistral-metal-rows4.md`,
   Result, ONE MEMORY line, push fork `night/124-mistral-metal-rows4`.
6. Harbor gate `radiance-1214-hip` before code edits.

## Harness

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; artifacts `~/m120/`; config
  `deploy/mac/mistral5-nano.yaml` (`:8020`); Mac daily `:8000` (stop over ssh
  `pkill -f serve-mac-daily.sh`; restore `cd ~/ai/src/radiance-mac && nohup
  ./scripts/mac/serve-mac-daily.sh > /tmp/mac-daily-restore6.log 2>&1 &`, wait 200).
- **Window:** AMD `:8010` MUST stay UP; recheck 200 before stopping Mac daily; restore Mac daily
  at end even if partial.
- Harbor hook: no literal `git push ... main` / `-f`; fork=GitHub; push branch name.
- Hard stop 120 min.
