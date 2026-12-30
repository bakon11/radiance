# 130 — 129 re-run on the true daily-line base (night/115) — all_reduce fusion, apples-to-apples

**Status:** ready · **Size:** M · **Base:** `night/115-index-score-port` (`0752e275`, daily line) · **Branch:** `night/130-amd-ar-fusion-dailybase` · **Date:** 2026-12-30

## Why

129 parked because its A/B was confounded: it was built on the **main-line / Metal chain**
(`13c8cb1a`, 715e169d descendants) which is **128 commits behind the daily-line**
(`night/108-ced-checkpoint-gate`, 6e2c0f15) that built the daily freeze `eebb369678e1eae9…`.
Missing daily-line pieces alone cost ~5 s at 130k (`gemm_nt_ggml` 41.4 s vs 23.1 s; engram row
2.85 vs 0.58 s). So 129's fused 32.07 s / wide 33.70 s / candidate 31.62 s cannot be compared
with freeze 26.55 s: the fusion delta vs its own base is ~+0.45 s (slower). Need a matched-base
A/B before calling the lever good or dead.

## What (75 min cap)

1. Take the daily-line tip (`night/115-index-score-port` `0752e275`; if its 113-115 deltas make
   the base slow vs the freeze, also build `night/111-chunk-pool` as a secondary base arm).
2. Port 129's engine changes onto it, verbatim in substance: TP4 exact `ar_pcn_f` wiring
   (`world==4 && wire_exact`, test counts 2→5); `ar_mhc_post_collapse_rmsnorm` 3/4/6-rank rows
   to `M<=65535` with row-striding tail epilogue and one-shot wide behind `RADIANCE_AR_PCN_WIDE=1`
   (exact wire); missing `weights` param on 4-rank ti8 definition; HIP `gemm_nt_ggml_gated`
   guarded with `rad_op_declared`. Keep prefill fusion default **off** as 129 did.
3. Build, ctest (`ref_test|arch_test|deepseek41_test|config_test`), gate `radiance-1214-hip`,
   review. No daily touch until promotion.
4. e2e at `:8011`, daily config (chunk 12288 + pool 80000 + CED), **three arms**: freeze
   `eebb369678e1eae9…`; base build; base+129 changes (fusion off, then with
   `RADIANCE_AR_PCN_WIDE=1`). HE@164 + GSM@200 first, 130k spec-OFF cold (exact
   `ff4bad565851cbeb…`), 48-tok decode ×3. Acceptance ≥5% at 130k over **both** freeze and
   matched base → promote candidate; else PARK conclusively (report the matched-base delta).
5. Restore `:8010` + watchdog READY; verify; Mac `:8000` untouched (now Radiance, 200).
6. report `docs/reports/130-amd-ar-fusion-dailybase.md`, Result, ONE MEMORY line, push.

## Harness / rules

- Daily `:8010` down inside wrapper; bench `:8011`; restore by trap; `serve-ds41.sh` MODEL
  symlink `atomic-uncensored.rad` may be needed (129 learnt it).
- Harbor gate before edits; no literal `git push ... main` / `-f`; push branch; ls-remote==HEAD.
  Mac `:8000` never touched. Hard stop 75 min (now 07:40 → ~08:55).

## Result

**PARK.** Ported 129's engine changes verbatim in substance onto the daily-line tip
`night/115-index-score-port` `0752e275` (port commit `be6f5b35`): TP4 exact `ar_pcn_f`
(`world==4 && wire_exact`, test 2→5); `ar_mhc_post_collapse_rmsnorm` 3/4/6-rank rows to
`M<=65535` with row-striding tail epilogue and one-shot wide behind `RADIANCE_AR_PCN_WIDE=1`;
4-rank ti8 `weights` ABI param (with the matching default param added to `r4d.h`/`halo.h`/`r3dh.h`,
absent on this base); `gemm_nt_ggml_gated` guard N/A (row absent on 115). Prefill fusion default
stays off (`kArPcnMaxRows=32`). Clean-base gate `a3c6204fd8a342d0` and ported-tree gate
**`62ed8f668d4ff175` PASS**; ctest 4/4 suites (ref/arch/deepseek41/config) pass; full-slice review
recorded on the branch (merge). Matched-base e2e at `:8011` in one window (F freeze `eebb369678e1eae9…`,
B base `7fa10d49…`, C base+129): quality F HE 160/164 + GSM 196/200
(B 159/164 + 196/200 from the identical 115 source, not re-run in-window), C HE 159/164 +
GSM 196/200; spec-OFF 130k fixed F 26,326.4 ms / B 25,031.2 ms /
C 25,029.8 ms; 3-rep cold median F 26,598 ms / B 25,283 ms /
C 25,274 ms; all outputs exact `ff4bad565851cbeb…`, req `0abe58c8d915ea25…`,
`cached: 0`. Fusion-on vs matched base (130k fixed): C default +0.01 %,
fused tail T -3.23 %, fused wide W -10.37 %.
Decode median F 60.355 / B 60.453 / C 60.621 tok/s (same text `49e6c383…`); smoke OK/391 all arms.
Acceptance ≥5 % at 130k over **both** freeze and matched base: C vs F +4.98 %, C vs B +0.04 %
→ **PARK**; daily `:8010` restored READY + watchdog active, Mac `:8000` untouched. Report:
`docs/reports/130-amd-ar-fusion-dailybase.md`; artifacts `a-b-130/`.
