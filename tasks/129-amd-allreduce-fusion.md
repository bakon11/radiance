# 129 — AMD TP4 `all_reduce` engine fusion (12.92 % of 130k prefill, 8.56 % decode)

**Status:** ready · **Size:** L · **Base:** `night/128-deepseek-metal-indexer` (`13c8cb1a`) · **Branch:** `night/129-amd-allreduce-fusion` · **Date:** 2026-12-30

## Why

112 profile-ops at 130k on the current freeze `ds41-1214-v2140-ced-chunk12k-pool-20261229`
(`eebb369678e1eae9…`, 4-rank total 106,451.6 ms): `all_reduce` **12.92 %** (6,380 calls,
13,750.6 ms, 2,155 µs/call) — kernel covered by 91/93 `ar_oneshot`; the remaining lever is
**engine fusion** (collective folded into the adjacent op). Decode profile: `all_reduce` 8.56 %.
Top-4 at 130k: gemm_nt_ggml 21.83 %, index_score 19.77 %, moe_gemm_ggml 18.31 %, all_reduce 12.92 %.

Existing fused 4-rank junction rows in `libr4d/r4d_rows.cpp` (~5914-5980):
`ar_rmsnorm_quant_i8_4rank` (5932), `ar_mhc_post_collapse_rmsnorm_4rank` (5938),
`ar_mhc_post_collapse_rmsnorm_4rank_ti8` (5956), `ar_mhc_post_4rank` (5970),
`ar_mhc_post_4rank_ti8` (5976); comments at ~448: "Every row-parallel linear's output is
all-reduced and then normalised; fused, the all-reduce's bf16 output never exists. The unfused
fallback is `all_reduce` then `rmsnorm_had_quant_i8`."

## What (AMD only; window on this box; Mac daily stays up)

1. Quick profile-ops confirm at `:8011` (daily-down wrapper) current 130k P1 → list every
   `all_reduce` call site (by layer / geometry) and which pairs are still unfused
   (`all_reduce` → `rmsnorm_quant_i8` / `rmsnorm_had_quant_i8` / `ar_mhc_post` etc.) for TP4.
2. Engine-fuse: wire the graph to the existing 4-rank fused junction where an unfused pair is
   emitted; add the missing exact fusion where needed (generic, any-world rule: no shape
   special-casing beyond existing constraints). Keep generic shapes / plugins.
3. Gate `radiance-1214-hip` + ctest + review; e2e A/B at `:8011` vs current freeze: quality
   HE@164 + GSM@200 first, 130k spec-OFF cold prompt (baseline ~26.3 s; exact hashes
   `ff4bad565851cbeb…`), 48-token decode ×3. **Acceptance ≥5 % on 130k → promote candidate; else
   PARK** (kernel KEEP stands, daily untouched).
4. Restore `:8010` + watchdog (READY), verify answering; Mac daily `:8000` untouched 200.
5. report `docs/reports/129-amd-allreduce-fusion.md`, Result, ONE MEMORY line, push branch.

## Harness / rules

- AMD box daily `:8010` DOWN inside wrapper, `:8011` bench; restore by trap; watchdog active;
  daily `:8010` back 200 + watchdog active before ending. **Never touch Mac `:8000` (stays 200).**
- Harbor gate before edits, armed tree; no literal `git push ... main` / `-f`; fork=GitHub; push
  branch; ls-remote == HEAD. Hard stop 110 min.
