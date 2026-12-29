# 106 — fix the v2.14.0 prefill regression (gg_wm body restore + CED-knob A/B)

**Status:** ready · **Size:** L · **Base:** `night/105-2140-prefill-diag` (`0bffbf72`) · **Branch:** `night/106-2140-prefill-fix`

## Why

105 (report `docs/reports/105-2140-prefill-diag.md`) attributed the v2.14.0 prefill loss (+6.5 % at
22k, 104) to two things, both from the 103 merge:

- **S1 (61 % of the delta, quant-consistent):** the GGUF-block WMMA family — `moe_gemm_ggml` +353 ms
  (+9.2 %/call), `gemm_nt_ggml` +348 ms (+8.2 %/call); q5_K +30–35 %, iq3_xxs MoE +30 %, q8_0
  +10–12 %. Suspect `libr4d/r4d_ds41_ggml.hip:3413` `gg_wm_kernel` (new `ODD` template arm
  :3758-3775, new prefetch clamp `pr0/prmax` :3546-3556) and/or the `R4D_GG_PART` TU split
  (`r4d_ds41_ggml_wm_q.hip` part 6, `wm_iq.hip` part 5, launchers :4375-4440).
- **S2 (the ~+11 %/call floor on unchanged kernels — `all_reduce` +294 ms, `mhc_*` +11–14 %,
  `attn_sparse_sink` +11.6 %):** 2.14's unified `step()` folded the CED split into a `pass` loop
  (`arch/deepseek41/deepseek41.cpp:3488-3510`) replacing the daily `step_ced()`/`ced_prefill_dispatch()`.
- **Keep the wins:** `index_score` −298 ms / −36 % (sparse `ds_kept` path), `embed_lookup_ggml` −33 ms,
  and the `prefill-staging: off` ring skip (decode +5 %, no prefill interaction).

## What

1. **Cheap CED check first (no build):** on `:8011` measure the fixed 22k cold prompt (spec-OFF,
   same prompt as 101/102/104/105) for three arms: A = CURRENT freeze
   `ds41-1214-v2130-indexer-block-20261228`; B = 103 build (`.worktrees/night/103-upstream-2140/build/bin/radiance`
   + copied `build/radiance_home`); **B0 = 103 build with `attention.ced_replay: 0`** (`RADIANCE_DS41_CED=0`).
   If B0 ≈ A, the floor is the CED fold (S2); if B0 ≈ B, the floor is not CED.
2. **Fix S1 in code (this is the main deliverable):** in this worktree compare 2.13's `gg_wm_kernel`
   (`git show 6a406d60:libr4d/r4d_ds41_ggml.hip`) with the merged one and restore the 2.13 hot path
   for the even-slab path where upstream added `ODD` / the per-slab prefetch clamp. If `ODD` must
   stay (it feeds the new q5_1/q8_0 odd-slab types), keep the template but hoist `pr0`/`prmax` once
   out of the prefetch lambda (no per-slab recompute) — whatever gets the kernels back to 2.13 speed.
   If the source restore alone does not recover it, the remaining suspect is the TU split: fold the
   `wm_q`/`wm_iq` parts back into one TU (compare `rocprof`/VGPR-occupancy lines if needed).
   Do not touch S3 (indexer/sparse/scheduler) and keep the decode win.
3. **Build + gate** (`radiance-1214-hip`) in this worktree; host `ctest` (at least
   `ref_test|arch_test|deepseek41_test|engine_e2e_test`) on the fixed build.
4. **GPU A/B window (`:8011`):** A (freeze), B (103 build), C (fixed build) — 22k and 130k spec-OFF
   cold prompt, 48-token decode, exactness `text_sha256 ff4bad565851cbeb…` on both prompts
   (`req_sha256 df50bee4…`/`0abe58c8…`), smoke. **Acceptance:** C's 22k ≤ ~4 250 ms (within ~3 % of
   A's 4 130.8 ms), 130k ≤ ~31.5 s, hashes identical, decode ≥ 59 tok/s. If C meets it → say
   "candidate for promote" (the next slice runs the daily gauntlet); if not, report the numbers and
   what is left.

## Deliverable

- `docs/reports/106-2140-prefill-fix.md` (CED pair table, code diff, gate digest, ctest totals, A/B/C
  table, verdict), Result in task, one appended `MEMORY.md` line (never rewrite), gate PASS on final
  tip, push fork `night/106-2140-prefill-fix` (own call, askpass, no -f). **No merge.** Hard stop 120 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` UP — windows take it down inside the wrapper (stop
  `serve-watchdog.timer` + `serve-watchdog.service`, wait no `radiance` process, arms on `:8011`,
  restore daily, restart timer, verify `:8010` + watchdog). Mac `:8000` stays UP.
- 105's scripts: `/home/don/llms/models/research/radiance/a-b-105/` (`probe22k.py`, `run_all105b.sh`,
  `arm-A-prof.yaml`, `arm-B-prof.yaml`, `diff_ops.py`); 104's: `a-b-104/`; shared:
  `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/`. Artifacts `a-b-106/`.
- **Harness gotcha (105):** `systemctl --user stop` gives the engine a second SIGTERM → `~Engine`
  skips the profile-ops table; for a graceful stop send ONE `kill -TERM` to the radiance pid.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip --repo "$PWD"`.
  Build beside live `:8010`: `-j8` max.
- Harbor hook: never put `git push ... main` or `-f` (any `-f` flag) on the same command line; push
  branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/106-2140-prefill-fix` ==
  `rev-parse HEAD`.
