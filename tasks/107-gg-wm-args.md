# 107 — locate the 2.14 prefill loss II: log the `gg_wm` launch args/strides (A′ vs C)

**Status:** complete — first concrete difference is **M**: 2.14's `ced_split_gate` refuses the CED split on the 12 288 checkpoint chunk (`!batch->n_checkpoints`), so C launches `q5_K` dense at M=6144 (grid 128x5) and `iq3_xxs` MoE at M=36864 (grid 864x18) where A′ tops out at M=2560 (54x5) / M=15360 (416x18). All shared-key launch args (`MT/MOE/ODD/f32out/N/K/x_ld/w_ld/grid/thr/lds`) are identical, call counts equal, row-work +11.47 % (band layers +42.4 % x1 chunk); hypothesis for 108 in report. Gate `c472a59fc7d43914` PASS, ctest 24/24, hashes exact; daily restored; no merge.

**Result:** `docs/reports/107-gg-wm-args.md`. Host-only `RADIANCE_GG_LOG=1` log (`libr4d/r4d_ds41_ggml.hip`, `gg_wm_log` + call in `gg_launch_wm_t`, commit `e003e65c`; same log on 2.13 twin `night/107-twin-213` `28a73c71` from `7cf46f12`): `gg_wm#<id>` one line per distinct key (T/MT/MOE/ODD/f32out/M/N/K/x_ld/w_ld/grid/thr/lds + w/wtab/x/y/w_es/y_ld) + `gg_wm_n#<id>` running count per call; 61/68 distinct keys, 6 456/6 448 launches (22k prompt). Gate `c472a59fc7d43914` PASS (configure 499 ms, build 190 099 ms), ctest `ref_test|arch_test|deepseek41_test|engine_e2e_test` 24/24 (29.26 s). Window `:8011` 22k spec-OFF fixed prompt (19 213 tok, `df50bee4…`/`ff4bad56…` all arms): A′ (2.13+log) **4 108.0** ms · C (107+log) **4 416.3** ms (+7.51 %), run1 4 102.4/4 414.0. Launch diff: every shared key identical in MT/MOE/ODD/f32out/N/K/x_ld/w_ld/grid/lds; C adds `q5_K` dense M=6144 (52 calls/shape, grid 128x5) and `iq3_xxs` MoE M=36864 (16 calls/shape, grid 864x18), with M=2560 counts 156→104 and M=15360 48→32; same total calls. Root cause: 2.14 `ced_split_gate` adds `!batch->n_checkpoints` (arch/deepseek41/deepseek41.cpp:3357); chunk 1 ends at the 12 288 checkpoint boundary, so C skips the CED split and runs 40 layers over 6 144 rows (A′: 21x6 144 + 20x2 560) → +65 536 layer-rows (+11.47 %), band layers +42.4 % rows/call — explains the +30–35 % q5_K/iq3 ratios and ~+11 % floor. Layout: arena 4.13→3.20 GiB, VRAM weights 22.85→23.78, host pool 14.89→13.96, ring skipped; x/y pointers shifted +0x200 mod 4096 (alignment class only). Hypothesis for 108: drop/relax `!batch->n_checkpoints` (or snapshot after pass 1); confirm cheaply with checkpoint-interval raised. Daily `:8010` restored, watchdog active. No merge. Final-tip gate re-run on `5886764c` (source unchanged from the gated tip): PASS digest `cd31ec9e23600392` (configure 641 ms, build 75 ms).

**Size:** M · **Base:** `night/106-2140-prefill-fix` (`36017731`) · **Branch:** `night/107-gg-wm-args`

## Why (what 106 left standing)

106 (`docs/reports/106-2140-prefill-fix.md`) ruled out the kernel body: after restoring the 2.13
`gg_wm_kernel` hot path, the device code for Q5_K dense/MOE, IQ3_XXS MOE and Q8_0 dense is
**instruction-identical to 2.13**, yet per-call time is still q5_K **+33 %**, iq3_xxs MoE **+30 %**,
and there is a **~+11 %/call floor** on unchanged kernels. CED is a 2.14 *win* (`RADIANCE_DS41_CED=0`
was +18.1 % worse), clocks (sclk 2.65–2.99 GHz, mclk 1 258), arm order, step schedule (6 144×3 + 768
+ 13) and the 2.13 plugin ABI are ruled out. Window: A 4 136.6 ms · B 4 440.7 · C 4 438.7 (22k);
decode 57.6 → 60.4/60.6 tok/s; hashes identical.

So the difference must be in **what the host hands the kernel** — launch args/strides/grid/lds — or in
the **memory layout** (arena 4.13 → 3.20 GiB/card, VRAM weights 22.85 → 23.78 GiB/rank, host pool
14.89 → 13.96 GiB, ring skipped). 106's named next step: print the real launch args/strides
(`A.x_ld`, `A.w`, `M/N/K`, grid, `lds`) for A vs C and compare the layout numbers.

## What

1. **Add an env-guarded host log** (`RADIANCE_GG_LOG=1`, default off, no behaviour change) at the
   `gg_wm` launch site(s) in `libr4d/r4d_ds41_ggml.hip` (the `gg_launch_wm_t`/`r4d_gg_launch_wm_q|iq`
   path and whatever builds `GgTiledArgs`): one line per distinct launch key — kernel type `T`, `MT`,
   `MOE`, `ODD`, `f32out`, `M`, `N`, `K`, `x_ld`, `w_ld`, grid (blocks, threads), `lds` bytes, and
   the device pointers of the weight slab / x / out if reachable. Dedupe by key so the log stays
   small (count + first occurrence). Keep it host-only — do not touch device code.
2. **Build the 2.13 twin** for comparison: same log patch on the 2.13 daily line (branch/worktree
   from `night/100-indexer-block-skip`, `7cf46f12`; cherry-pick the log commit). Build both
   (`-j8` max beside live `:8010`), gate `radiance-1214-hip` on the 107 tip (quote digest), ctest
   `ref_test|arch_test|deepseek41_test|engine_e2e_test`.
3. **Window (`:8011`, daily `:8010` down inside the wrapper):** run A′ (2.13 + log) and C (107 + log)
   with `RADIANCE_GG_LOG=1`, same fixed 22k spec-OFF prompt as 101/102/104/105/106 (19 213 tok,
   `text_sha256 ff4bad565851cbeb…`), capture both logs. Also record each arm's startup layout lines
   (arena, weights pool, host pool, prefill ring) from the same runs.
4. **Diff and name the difference:** for the regressed keys (q5_K dense/MOE, iq3_xxs MoE, q8_0 dense)
   compare `M/N/K/x_ld/w_ld/grid/lds` A′ vs C — identical or not, and the values. Compare pointer
   placement (are the weights in the same pool/region? is x in the arena vs elsewhere?). Report the
   first concrete differing parameter with numbers, then the hypothesis for 108 (fix).

## Deliverable

- `docs/reports/107-gg-wm-args.md` (log patch, per-key A′ vs C launch table, layout lines, first
  difference + hypothesis), Result in task, one appended `MEMORY.md` line (never rewrite), gate PASS
  on final tip, push fork `night/107-gg-wm-args` (own call, askpass, no -f). **No merge.** Hard stop 120 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` UP — windows take it down inside the wrapper
  (`serve-watchdog.timer` + service stop, wait no `radiance`, arms on `:8011`, restore daily,
  restart timer, verify `:8010` + watchdog). Mac `:8000` stays UP (4 slots).
- Reuse: `a-b-106/` scripts; `a-b-105/probe22k.py`; shared helpers
  `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/`. Artifacts `a-b-107/`.
- Gotcha: `systemctl --user stop` → second SIGTERM kills the graceful exit; one `kill -TERM` to the
  radiance pid if you need `~Engine` output. `rocprofv3` deadlocks the engine (106).
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip --repo "$PWD"`.
- Harbor hook: never `git push ... main` or `-f` on the same command line; push branch by name;
  `fork` = GitHub; verify `ls-remote fork refs/heads/night/107-gg-wm-args` == `rev-parse HEAD`.
