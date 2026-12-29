# 114 — index_score campaign retry with the 192.168.1.215:4000 router endpoint

**Status:** ready · **Size:** M · **Base:** `night/113-index-score-forge` (`cadc76af`) · **Branch:** `night/114-index-score-campaign` · **Date:** 2026-12-29

## Why

113 authored the `forge_index_score` pack (`radiance-clean` branch `forge-index-score` `bf6ed212`):
production mix `r1_noblock` (width 409 601) + `r2_noblock` (width 204 801), launch
`ds41_index_score_wm_kernel<2,true,false>`, oracle `ds41_index_score_kernel<1,true,R4dUnchained>`;
baseline OK SNR 87.20 dB allclose True, r1 3.840 ms / r2 1.897 ms (112 production 3.47/1.75 ms).
The pilot window (M5Studio `:8000` agent) landed **no edit** — 28 DSH steps of ISA/rocprof
investigation, analysis timeout 120 s twice — then was aborted on the hard stop (`iteration_count 0`,
`mean_case_speedup 1.0`, no candidate). M5 is too slow at long context (skill pitfall); Refuseless is
out of credits. Retry with the **192.168.1.215:4000 router** (deepseek-v4.1-flash; tool calling
verified; the same endpoint this session runs on): `agent-env-router4000.sh` written in the study root.

## What

One daily-down window (wrapper, `:8010` restored by trap) — a **complete** campaign, not cut short:
- Move the aborted `radiance-clean/forge_experiments` aside (`forge_experiments-index-score-113-...`)
  so the next campaign does not refuse (workspace-blocker pitfall).
- `AGENT_ENV=$STUDY/agent-env-router4000.sh`; deadline set ≥ 30 min ahead (Step-25
  `budget_reserve_sec=1800` trap — a deadline under 30 min kills the analysis instantly); `--max-hours`
  1 h, let the agent lane finish (one C-c max if aborting — double C-c kills restore).
- Re-verify the baseline once (SNR / r1 / r2) after the pack state is unchanged; then the KernelForge
  campaign; record result JSON + candidate commit.
- Restore the daily; verify `:8010` resident + watchdog timer active.

## Deliverable

`docs/reports/114-index-score-campaign.md` — endpoint/timing of the campaign, iterations and edits,
`mean_case_speedup` / SNR / candidate commit, e2e estimate (17.16 pp share; break-even ≥27.7 % no-block
time reduction ≈1.38×); KEEP → 115 = port + gate + 130k A/B. Result in task, ONE appended `MEMORY.md`
line (never rewrite), push fork `night/114-index-score-campaign` (own call, askpass, no -f). No merge.
Hard stop 90 min.

## Harness

- AMD box daily `:8010` (live traffic — wrapper owns restore). Mac `:8000` stays UP (unused).
  Study `~/llms/research/hyperloom-study`, venv-1.3.0, skill `hyperloom-kernelforge-ops` pitfalls.
  No repo code → no gate. Never `git push ... main` or `-f` on the same command line.
