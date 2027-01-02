# 190 — AMD `index_score` no-block round 2 (Hyperloom/KernelForge campaign + slice)

**Status:** pending
**Size:** XL
**Base:** `night/188-amd-mhc-prefill` @ `0fe6d1d7` (daily main188 line; 114/115 index-score port is already an ancestor)
**Branch:** `night/190-amd-index2`
**Date:** 2027-01-01

## Objective

Attack the remaining `index_score` no-block family — still the single largest untouched prefill
target (~13–14 pp of the 130k wall after 115's 21.7 % cut) — with a **second Hyperloom/KernelForge
campaign** on the current 188-base tree, then port any KEEP as a normal harbor slice.

Read the Hyperloom skill first: `/home/don/.hermes/skills/mlops/hyperloom-kernelforge-ops/SKILL.md`
(and its `references/forge-pack-authoring.md`, `port-slice.md`, `radiance-pilot.md`). Target kernel
`libr4d/r4d_ds41_sparse.hip` (`ds41_index_score_wm_kernel<2,true,false>` no-block family, r1/r2
widths C=73729/36865 M=256; the production 17.2pp form, NOT the block-8 keep-skip path). The
existing pack is `/home/don/llms/research/hyperloom-study/radiance-clean/tools/hyperloom/forge_index_score/`;
study venv `venv-1.3.0`; archive any stale `radiance-clean/forge_experiments` before a fresh run
(skill pitfall). Prepare a clean checkout at the 188 base (do not reuse dirty perf tree/build), adapt
driver cases to the production no-block forms, run one GPU campaign inside the self-restoring
daily-down wrapper on `:8010` (Mac `:8000` stays up, never both down; `scripts/night-one-up-guard.sh
amd-slot`; `with-daily-down.sh` + tmux/unit per skill; restore :8010 main188 at end). Prefer the
hosted fast agent endpoint (`agent-env-refuseless-fast.sh`) or router if reachable; keep the agent
independent of the daily. One campaign, ≤ ~1.5 h wall; abort cleanly with C-c if needed and restore.

Aiming for a KEEP with **≥1.15× kernel**, SNR ≥35 dB allclose True, exactness same as 115 base
(spec-OFF hash holds if rounding untouched; record if not). Port winner onto this slice branch
(`libr4d` kernel + optional table; keep generic fallback and block-8 path intact), host tests, gate
PASS final tip, then paired quiet e2e A/B on spare `:8011` (spec-OFF; same binary/env except candidate;
fresh cache_n=0; 130k and 64k): 130k prompt_ms ≤ base **−1.5 %**, 64k ≤ base **−0.8 %**; text_sha
recorded and quality HE 4/4 GSM 8/8 hold. If e2e < bar or campaign < bar, honest bench-only
**NO-CHANGE** report (no kernel change) or kernel-only PARK report (write numbers + verdict; daily
untouched). Push `fork night/190-amd-index2`; **no merge**; daily :8010 restored to main188 and
healthy; never leave daily down.

## How

1. Read skill + current branch files (`libr4d/r4d_ds41_sparse.hip`, `docs/reports/114/115` from repo
   if present); prepare `hyperloom-study/radiance-clean` clean at 188 base (git clean, no build),
   archive `forge_experiments`; compile driver pack CPU-only first.
2. Campaign with `venv-1.3.0`; capture result JSON + best commit; target no-block `index_score`;
   verify driver baseline passes SNR/allclose and cases cover production r1/r2 widths.
3. If KEEP: apply candidate diff (only kernel file / table; driver protected) to `night/190-amd-index2`,
   build gfx1201 Release to completion (plugins present), host ctests; gate `radiance-1214-hip` recipe
   `radiance-1214-hip-p190`; quote digest.
4. If e2e candidate: boot :8011 arms with exact 188-base vs 190 binary/home + same config; hold AMD
   daily under window/lease, restore immediately after; paired 130k/64k cold prompts; spec-OFF
   text_sha exact if possible; quality quick check; record prompt_ms and tok/s.
5. Write `docs/reports/190-amd-index2.md` (campaign result, kernel win, e2e table, verdict), fill
   Result + one MEMORY line; gate PASS final tree; push fork `night/190-amd-index2`; ls-remote == HEAD;
   no merge. If NO-CHANGE: report-only branch still needs gate PASS; restore daily.
6. Verify :8010 `/health` resident `DeepSeek-V4.1-Flash`, `serve-watchdog.timer` active, CURRENT
   unchanged main188; Mac :8000 untouched 200; lease free.

## Acceptance

- Hyperloom campaign result JSON recorded (baseline SNR, `mean_case_speedup`, candidate commit);
  kernel KEEP only if ≥1.15× and allclose true; kbench floors unchanged (no fixture hits index
  kernel; host tests pass).
- If landed: e2e spec-OFF 130k ≤ base −1.5 %, 64k ≤ base −0.8 %; text_sha hashes noted; HE 4/4
  and GSM 8/8 hold; generic block-8 and fallback intact; report + MEMORY; gate PASS final tip;
  fork branch pushed; daily restored main188.
- If no KEEP / e2e miss: honest PARK/NO-CHANGE numbers in report; gate PASS final tip; pushed; daily
  restored.

## Harness

- Worktree `/home/don/llms/models/research/radiance-r25m/.worktrees/night/190-amd-index2`;
  branch `night/190-amd-index2`; base `0fe6d1d7`; local AMD daily `:8010` live freeze
  `ds41-1214-v2140-main188-20270101` (keep up except window); Mac `:8000` daily up; one lease file
  `/home/don/.hermes/cache/scratch/daily_window.lease`; never both dailies down.
- Hyperloom study `/home/don/llms/research/hyperloom-study`; venv `venv-1.3.0`; pack
  `radiance-clean/tools/hyperloom/forge_index_score`; feed `env -u PYTHONPATH -u PYTHONHOME`; do not
  install torch in forge venv beside daily; archives `forge_experiments-*`; campaign wrapper
  `with-daily-down.sh`/tmux per skill; exact skill commands there. Agent endpoint check first.
- Harbor recipe file `/home/don/llms/research/harbor/workflow/recipes/radiance-1214-hip-p190.json`
  (basename `radiance-1214-hip-p190`); gate with `bun workflow/src/cli.ts gate radiance-1214-hip-p190
  --repo "$PWD"`; host ctests as usual; kbench/floors unchanged.
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C "$PWD" push
  -u fork night/190-amd-index2`; verify ls-remote == HEAD; no merge.
- Restore daily: `rm -f ~/llms/.cache/daily-hold` if stale; `cd ~/llms/models/research/radiance/ds41-daily
  && timeout 300 bash serve-ds41.sh`; `systemctl --user start serve-watchdog.timer`; health/OK/391.

## Result

Pending.
