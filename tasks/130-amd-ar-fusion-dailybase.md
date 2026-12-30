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
