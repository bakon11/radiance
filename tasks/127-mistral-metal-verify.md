# 127 — Mistral on Metal: clean verification + fix 126's mixed result (p821 alternation, p2138 −8 %), gate + kbench, 4-conc

**Status:** ready · **Size:** M · **Base:** `night/126-mistral-metal-fusion2` (`b8fbff73`) · **Branch:** `night/127-mistral-metal-verify` · **Date:** 2026-12-30

## Why

126 landed the fused `wres_read_rmsnorm_quant_fp8` op, the moe_gemm_q expert map, and host-row
Metal ports (`embed_lookup_bf16`, `hc_enter_bf16`, `kv_store_fp8ds`), quality 4/4 both map on/off —
but its measurement is mixed and partly unverified:
- p821 prefill alternates **468.1 / 858.3 tok/s** run-to-run (vs 125's 542.90 / warm 807.75);
- p2138 **781.4 tok/s** is ~8 % **slower** than 125 (847.47);
- decode 45.6–53.8 (p821), 29.73 (p2138) vs 125 23.80 / 29.98;
- post-edit Harbor gate not confirmed; fused/host rows not kbenched; `gemm_nt_q` w2a8 and
  4-conc probe never done.

Time: now 04:10 CST, hard deadline 06:00 — this slice must be measurement + fixes, not new
architecture. Cap 85 min.

## What

1. **Clean re-measure** on `:8020` after fresh serve: p821 and p2138 prefill ×3 alternating reps
   (cold first + settle), decode 16 tok ×3; report every rep — the 468/858 alternation is the
   thing to nail (is it first-request cold cost, MLU/clock state, or the map path?).
2. **Fix the p2138 −8 %** if it reproduces: check `RADIANCE_MOE_MAP=0` vs 1 at 2046 prompt, and
   whether the fused wide-read+fp8 quant hurt the 2046 path; disable or gate the new op for the
   regressing shape if needed (fused op must stay correct).
3. **Close verification:** run Harbor gate `radiance-1214-hip` post-edit yourself (the child left
   a nohup gate; confirm pass digest); kbench the new rows (`wres_read_rmsnorm_quant_fp8` /
   `embed_lookup` / `hc_enter` / `kv_store_fp8ds`) at least max-cases 1; quality 4/4 once more.
4. If time: `gemm_nt_q` w2a8 small-M tune is optional (don't risk regression this close to 06:00).
5. **4-conc probe** (16 tok ×4 concurrent / aggregate) — AMD 627.7 agg, Mac not measured yet.
6. Report `docs/reports/127-mistral-metal-verify.md` with honest final Mac table (prefill/decode
   reps vs 125/124, AMD 121 targets), Result, ONE MEMORY line, push branch.

## Harness / rules

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; build in `~/ai/src/radiance-mac`
  (`cmake --build build --target libr4d -j6`); artifacts `~/m127/`; config `deploy/mac/mistral5-nano.yaml`
  (`:8020`). AMD `:8010` stays 200. Mac daily `:8000` up → stop, confirm 000; restore at end
  (`cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh > /tmp/mac-daily-restore9.log
  2>&1 &` wait 200) + tiny DeepSeek generation check (id `DeepSeek-V4.1-Flash`).
- Harbor hook: no literal `git push ... main` / `-f`; fork=GitHub; push branch name. STOP by 05:50.
