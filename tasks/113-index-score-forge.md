# 113 — Hyperloom forge pack for index_score (author pack + pilot campaign)

**Status:** ready · **Size:** M · **Base:** `night/112-profile-130k` (`05afb7af`) · **Branch:** `night/113-index-score-forge` · **Date:** 2026-12-29

## Why

112's fresh 130k profile on the promoted chunk12k-pool daily (4-rank total 106 451.6 ms): `index_score`
= 21 040.9 ms = **19.77 %** — the only ≥10 % op outside the five campaign ports (gemm_nt 87,
moe_gemm 89/89b, sparse sink 79, mhc_pcn 90, ar_oneshot 91/93). 99/100's block-8 gather skip covers
only **2.60 pp** of it; **17.16 pp** is the no-block path: `ratio=1` (width 409 601) 2 096 calls
@3.47 ms = 6.83 % + `ratio=2` (width 204 801) 6 288 calls @1.75 ms = 10.33 %. A 30–40 % kernel gain
on ~17 % share ≈ 5–7 % e2e → can clear the 5 % KEEP bar (moe_gemm_ggml precedent: 18 % share × 18 %
kernel → +10.5 % long_gen).

## What

Phase 0/1 in the study checkout (`~/llms/research/hyperloom-study`: Hyperloom 1.3.0 + `venv-1.3.0`,
`radiance-clean`):

- Author pack `tools/hyperloom/forge_index_score/` (driver.py, harness.hip, program.md, run_example.sh)
  on a study branch. Templates: `git show forge-moe-gemm-ggml:tools/hyperloom/forge_moe_gemm_ggml/driver.py`
  (also `forge-gemm-nt-ggml`), and `forge_ar_oneshot` files are on disk.
- Target: `index_score` in `libr4d/r4d_ds41_sparse.hip` (called from `arch/deepseek41/deepseek41.cpp`
  ~:1935–1955). Driver cases = production call mix from 112: no-block `ratio=1` (width 409 601) and
  `ratio=2` (width 204 801) forms, block=8 optional; exact oracle, SNR print, `case_ms` + `median_ms`
  lines. Geometry/args from the launch code.
- Pilot campaign: ONE daily-down window through the self-restoring wrapper (stop watchdog + daily,
  trap restores), short `--max-hours` (≤1 h), agent endpoint = M5Studio Mac `:8000` (`agent-env.sh`,
  Mac daily stays UP) or refuseless-fast (hosted, independent, `agent-env-refuseless-fast.sh`).

Phase 2: record result JSON + candidate commit; restore the daily; verify `:8010` + watchdog.

## Deliverable

`docs/reports/113-index-score-forge.md` — pack cases (geometry/args), campaign outcome (mean_case_speedup,
SNR, candidate commit), e2e estimate; if KEEP → 114 = port + gate + 130k A/B. Result in task, ONE
appended `MEMORY.md` line (never rewrite), push fork `night/113-index-score-forge` (own call, askpass,
no -f). No merge. Hard stop 90 min.

## Harness

- AMD box daily `:8010` (live traffic — wrapper owns restore). Mac `:8000` stays UP. Study paths and
  pitfalls: skill `hyperloom-kernelforge-ops`. No repo code → no gate.
- Harbor hook: never `git push ... main` or `-f` on the same command line; push branch by name;
  `fork` = GitHub; `ls-remote` == `rev-parse HEAD`.
