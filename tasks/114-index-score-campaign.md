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

## Result

One full daily-down window `hl114b` (tmux + `with-daily-down.sh`, 05:51:43–06:23:18, deadline
`start+36 min`, `--max-hours 1.0`) ran the `forge_index_score` campaign on the 192.168.1.215:4000
router (`deepseek-v4.1-flash`). Router lacks `/v1/messages`, so the study
`gateway_route_patch` now honors `HYPERLOOM_DSH_GATEWAY_API=openai-responses` (base URL keeps
`/v1`) and `agent-env-router4000.sh` exports it; a direct DSH probe (0.6 s start, 8.2 s tool
turn) and the forge preflight passed. Baseline re-verified unchanged: SNR **87.20 dB**,
allclose True, `r1_noblock` **3.808 ms** / `r2_noblock` **1.895 ms** (median 2.851; anchor
2.8077). Analysis timed out at 120 s and 104 s (static fallback); Iteration 1 started 05:56:03
(`round_dispatch` admitted at `remaining_sec=1798.6 >= required 1338.0`), one lane, **52 DSH
steps**, one edit, converged. Edit = `libr4d/r4d_ds41_sparse.hip` **+9/−3** (branchless
`ds_bf16_bits`, direct high-half `ds_round_bf16`; semantics unchanged). **KEEP**
`mean_case_speedup` **1.277166×** (raw 2.8077 → **2.2032 ms**; case `r1_noblock` 2.931 ms /
`r2_noblock` 1.469 ms; SNR **87.2 dB**, allclose True), candidate commit **`4ab950b6`** on
study `forge-index-score` (parent `bf6ed212`); result `pilot-index-score-result.json`
(`experiment_id 078da327`, `best_iteration 1`, `iteration_count 0`, `remote_publication.state
published`). Window 1 (`hl114`, 05:13–05:41) was reverted (`REVERT_INTEGRITY`, Kept 0,
`mean_case_speedup 1.0`) because the lane's in-root `hipcc` left nine untracked `harness-*`
aux files the guard rejects; fixed by adding `harness*`, `*-hip-amdgcn-amd-amdhsa-gfx1201.*`,
`harness-host-*`, `*.hipfb` to `radiance-clean/.git/info/exclude`; its state is archived at
`forge_experiments-index-score-20261229-reverted` (result `pilot-index-score-114-router-reverted.json`).
e2e estimate: 17.16 pp no-block share × 21.68 % reduction ≈ **3.7 pp** (3.7 % of 130k wall) —
below the ≥5 % daily KEEP bar; break-even is ≥27.7 % reduction (≈1.38×). **Kernel KEEP → 115 =
port + gate + 130k A/B.** Daily restored: `RESTORE_RC=0`, READY 06:23:03, `:8010` health ok
resident, `serve-watchdog.timer` active/enabled, answers PASS. No gate (no repo code), no merge.
Report: `docs/reports/114-index-score-campaign.md`; log `pilot-index-score-114b.log`; result
`pilot-index-score-result.json`.
