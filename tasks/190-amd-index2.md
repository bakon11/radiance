# 190 — AMD `index_score` no-block round 2 (Hyperloom/KernelForge campaign + slice)

**Status:** parked — kernel KEEP 1.163835× SNR 87.20 allclose True ported + gated; e2e 130k −1.945% PASS, 64k −0.702% MISS (bar −0.8%) → PARK, no merge; daily untouched.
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

**Result (2027-01-01): PARK — kernel KEEP 1.163835× stands, e2e 64k misses −0.8% bar; not merged.**

- Campaign (Hyperloom/KernelForge round 2 on clean 188-base study `forge-index-score`, pack
  `9f45e242` + round-2 note `581bdf2e`; old experiments archived;
  `agent-env-router4000.sh` `deepseek-v4.1-flash`; tmux `hl190` inside `with-daily-down.sh`
  under lease; Mac `:8000` up; ~79 min wall): result JSON
  `/home/don/llms/research/hyperloom-study/pilot-index-score-190-result.json` — baseline
  `2.2521 ms` (r1 3.001875 / r2 1.500456), best `1.9372 ms` (r1 2.586536 / r2 1.287888),
  **`mean_case_speedup 1.1638354377680145×`** (3 measurements 1.16861 / 1.16281 / 1.16008),
  SNR **87.20 dB**, allclose True, `KEEP`, experiment `afdb7761`, iteration 1, coverage
  complete; candidate commit **`8d099f722889ed5293ba4c31fa39f0eccf7aa15b`** (+95/−9 one file).
  Analysis attempts timed out twice at 120 s (180k context); loop continued; final KEEP from
  implementer lane; intermediate epilogue dedup reverted.
- Port onto `night/190-amd-index2`: `git apply` clean (base blob `3827209e...` == parent),
  applied blob `7af3dc9b...`, commit `c94241cf`; full-head prologue specialization
  (`H == HT*16`) + `!a.keep && a.cbs == a.ratio` fast path in
  `ds41_index_score_wm_kernel`/`index_score_body`; generic fallback and block-8 gather path
  unchanged; no rounding/ABI change.
- Build gfx1201 Release complete (`build/bin/radiance`, arch/kernel plugins present); host
  ctests `ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$'`
  **4/4 PASS** (4.18 s). kbench rec145_index_gather base + candidate **80/80 exact** worst
  `rel_l2 0.000e+00`, coverage ratchet pass. Gate `radiance-1214-hip-p190`: code commit
  `c94241cf` **PASS `064c92e42dac5f25`** (configure 560 ms / build 524 ms); docs-tip re-gate
  **PASS `DOCS_GATE_DIGEST` on `DOCS_COMMIT`**.
- E2E `:8011` spec-OFF `arm-unprof136.yaml`, base 188 build vs 190 build, 3 paired fresh
  boots each: 130k `prompt_ms` 24977.90 → 24492.20 mean **−1.945%** (bar −1.5%) PASS,
  tok/s eff 5205.1 → 5308.3; 64k 12480.53 → 12392.93 mean **−0.702%** (bar −0.8%) MISS,
  tok/s eff 5134.6 → 5170.9 (64k server timings tps 5250.28 → 5288.30); `cached 0` all;
  `text_sha` exact all reps (`ff4bad56...` 130k, `04f55498...` 64k); req hashes
  `0abe58c8...` / `ea65d05c...`; quality spec-ON HE **4/4** GSM **8/8** both arms (details
  sha identical); daily restored after every arm (`RESTORE_RC=0`, health resident
  `DeepSeek-V4.1-Flash`, `OK`/`391` PASS, timer active).
- Report `docs/reports/190-amd-index2.md`; branch pushed to fork `night/190-amd-index2`
  (ls-remote == HEAD); no merge. Daily `:8010` healthy on
  `ds41-1214-v2140-main188-20270101`; Mac `:8000` untouched 200; lease free.
