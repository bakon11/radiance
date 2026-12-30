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

## Result

**PARK.** Profile confirmed 6,380 all_reduce calls (81 geometry instances, 4-rank 13.74 s) with TP4
exact graph fusing only `ar_pcn_a` for T<=32 and omitting `ar_pcn_f` at 4 ranks. Wired TP4 exact
`ar_pcn_f`; extended `ar_mhc_post_collapse_rmsnorm` 3/4/6-rank rows to M<=65535 (two-shot tail
epilogue for rows>32, one-shot wide behind `RADIANCE_AR_PCN_WIDE=1`) and fixed the 4-rank ti8
`weights` ABI symbol plus the HIP `gemm_nt_ggml_gated` declare guard. Gate PASS `925e690a7b03a9cb`;
ctest 19/19. 130k prefill fusion is slower with the existing exact junction (tail 32.07 s / wide
33.70 s vs freeze 26.55 s) and the branch base itself is ~5 s behind the daily freeze because it
lacks the daily-line slice-87 gemm_nt_ggml form table (`gemm_nt_ggml` 41.4 s vs 23.1 s; engram row
2.85 vs 0.58 s). Quality held (HE 158/164 vs 159/164; GSM 198/200 vs 195/200); decode median 59.64
vs 59.94 tok/s; candidate 130k 31.62 s (same exact hashes) vs freeze 26.55 s. Acceptance >=5% not
met => PARK, daily untouched; :8010 restored READY + watchdog active.
