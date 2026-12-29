# 115 — port index_score candidate 4ab950b6 + gate + 130k e2e A/B (Phase 3b)

**Status:** ready · **Size:** M · **Base:** `night/114-index-score-campaign` (`d90f9697`) · **Branch:** `night/115-index-score-port` · **Date:** 2026-12-29

## Why

114 KEEP: KernelForge candidate **`4ab950b6`** on study `forge-index-score` — one file
`libr4d/r4d_ds41_sparse.hip` (+9/−3: branchless `ds_bf16_bits` + direct high-half `ds_round_bf16`),
`mean_case_speedup` **1.277166×** (2.8077 → 2.2032 ms; r1 2.931 / r2 1.469 ms), SNR 87.2 dB
allclose True. Candidate parent blob for the file = `0ca6df573dd45621a53f92be10c827708f7e98ea`
(= base `night/114` blob, verified). e2e estimate ≈ **3.7 pp** (21.7 % no-block reduction × 17.16 pp)
— below the 5 % KEEP bar; Phase 3b must measure it (130k, decode) and decide.

## What

1. Port verbatim: `git -C /home/don/llms/research/hyperloom-study/radiance-clean show --format= 4ab950b6 -- libr4d/r4d_ds41_sparse.hip | git apply` in this worktree; confirm the diff touches only that file.
2. Build + gate `radiance-1214-hip` + ctest (deepseek41_test and the suite the gate requests).
   Review: `bun /home/don/llms/research/harbor/workflow/src/review.ts --repo "$PWD" --head night/115-index-score-port --base night/114-index-score-campaign --slice <abs task path> --profile <remote abl profile> --json` (read `verdict`; reject blocks).
3. **e2e A/B (`:8011`, daily-down wrapper, CURRENT freeze binary = A, 115 build = C):**
   quality first HE@164 + GSM@200 (match within noise), then 130k spec-OFF cold prompt (3 reps,
   baseline 26.3 s), 22k spec-OFF, 48-token decode ×3, exactness `ff4bad565851cbeb…` / req hashes.
   **Acceptance:** 130k e2e ≥5 % → candidate for promote (116 gauntlet); else **PARK** — kernel KEEP
   stands, daily untouched, table + PARK verdict in the report.

## Deliverable

`docs/reports/115-index-score-port.md` (diff, gate digest, ctest, review verdict, quality + A/C
table, verdict), Result in task, ONE appended `MEMORY.md` line (never rewrite), push fork
`night/115-index-score-port` (own call, askpass, no -f). No merge. Hard stop 120 min.

## Harness

- AMD box daily `:8010` (live traffic — wrapper owns restore). Mac `:8000` stays UP. Reuse
  `a-b-112/` (130k + decode probes/configs; 113/114 scripts), `a-b-102/` helpers, `a5-exp/`.
  Artifacts `a-b-115/`. Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip --repo "$PWD"`.
  Harbor hook: never `git push ... main` or `-f` on the same command line; push branch by name;
  `fork` = GitHub; `ls-remote` == `rev-parse HEAD`.
