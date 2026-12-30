# 131 — Mistral Metal: fresh post-127 profile → next top-op attack (prefill + decode), w2a8 tune, 4-conc re-check

**Status:** ready · **Size:** L · **Base:** `night/128-deepseek-metal-indexer` (`13c8cb1a`) · **Branch:** `night/131-mistral-metal-next` · **Date:** 2026-12-30

## Why

129/130 fixed to the matched daily-line base: the `all_reduce` fusion is a net **loss**
(+0.04 % default; fused tail −3.23 %, wide −10.37 % at 130k) → PARK, AMD lever dead.
Back to **Mistral Metal optimization**. 127 final: warm prefill **847.0 @769 / 869.1 @2046**;
decode **45.0 / 29.7**; 4-conc 11.7 (nseq1) / 12.9–15.1 (nseq4) agg vs AMD 627.7. 125's
profile (pre-fusion) was moe_gemm_q 34 %, wres_read 24 %, rmsnorm 14 % — stale after
126/127's fused `wres_read_rmsnorm_quant_fp8`, moe map, hc_enter/kv_store changes.

## What (timebox 90 min)

1. **Fresh profile**: Mac `:8020` Mistral daily config; warm p821 (769) + p2138 (2046) prefill
   and 16-tok decode (`--profile-ops`), ≥2 reps, cold first excluded; record top ops and shares
   for both shapes. Confirm the 126/127 fusions are in the path.
2. **Attack the top remaining item** (in share order; skip already-fused pairs): possibilities
   `moe_gemm_q` restructure/tune (tile/simd-group/expert bucketing), remaining host ops
   (`embed_lookup` host, `hc_enter`, `kv_store_fp8ds` already Metal), `logits_gemm`,
   `mqa_attn_sparse`, `gdp_chunk`. Port a row to Metal or tune/fuse — one focused change.
   Acceptance: **≥5 % at p821 or p2138 (prefill or decode), no loss elsewhere**; kbench exact
   or tol; quality 4/4; gate `radiance-1214-hip`.
3. **`gemm_nt_q` w2a8 small-M tune** (pending since 127): measure decode-shape base vs tuned.
4. **4-conc re-check** with `max-num-seqs: 4` (`~/m127/cfg127_nseq4.yaml`): state whether wall
   is prefill-serialization dominated (4 × ~0.9 s) or decode scheduling; if a simple batch-prefill
   / scheduler tweak exists, try it; else diagnose only (don't blow the timebox).
5. report `docs/reports/131-mistral-metal-next.md`, Result, ONE MEMORY line, push branch.

## Harness / rules

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; `~/ai/src/radiance-mac`; build
  `cmake --build build --target libr4d -j6`; artifacts `~/m131/`.
- Daily `:8000` = Radiance now (TF removed, `tfdash`-launched, auto-boot). Stop it over ssh for
  the `:8020` window (confirm 000), restore via `cd ~/ai/src/radiance-mac && nohup
  ./scripts/mac/serve-mac-daily.sh > ~/mac_daily_restore131.log 2>&1 &`, wait 20–25 s, verify
  HTTP 200 + tiny DeepSeek generation (`timings` present; NOT `tensorfold` key). If a reboot
  happened: `launchctl print system/local.tfdash` should show running; don't kill `tfdash` job.
- **AMD `:8010` stays 200.** Harbor gate before edits; no literal `git push ... main` / `-f`;
  fork=GitHub; push branch name; ls-remote == HEAD. Hard stop 90 min (09:00 → 10:30).
