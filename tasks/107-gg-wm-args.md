# 107 — locate the 2.14 prefill loss II: log the `gg_wm` launch args/strides (A′ vs C)

**Status:** ready · **Size:** M · **Base:** `night/106-2140-prefill-fix` (`36017731`) · **Branch:** `night/107-gg-wm-args`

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
