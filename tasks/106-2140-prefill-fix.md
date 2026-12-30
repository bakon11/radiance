# 106 — fix the v2.14.0 prefill regression (gg_wm body restore + CED-knob A/B)

**Status:** complete — CED knob ruled out (`RADIANCE_DS41_CED=0` on 2.14: 5 201.5 ms, +18.1 % vs B); `gg_wm_kernel` even-path restore is exact (kernels instruction-identical to 2.13) but recovers nothing: C 22k 4 438.7 / 130k 32 171.0 ms ≈ B 4 440.7 / 32 180.9 (A 4 136.6 / 30 789.9); C/A +7.30 % / +4.49 %. Gate `9fcda5ff5d31f8c6` PASS, ctest 24/24, exact `ff4bad56…`, decode 60.58 tok/s. C misses acceptance (22k ≤ ~4 250, 130k ≤ ~31.5 s) → **not a candidate for promote**; loss is in the 2.14 host/engine context (see report). Daily `:8010` restored, watchdog active; no merge.

**Result:** `docs/reports/106-2140-prefill-fix.md`. CED check (22k spec-OFF, `df50bee4…`/`ff4bad56…` every arm): A 4 092.6 · B 4 402.9 (+7.58 %) · B0 (B + `RADIANCE_DS41_CED=0`) 5 201.5 (+18.1 % vs B) → floor is not CED; `ced_replay` stays 1. S1 fix `libr4d/r4d_ds41_ggml.hip` (4+/3−, prefetch clamp ODD-only, ODD template kept): C's GGUF WMMA kernels are instruction-identical to 2.13 (`gg_wm_kernel<Q5_K,3,dense,u16>` 4 715, `<Q5_K,3,MOE,u16>` 4 966, `<IQ3_XXS,3,MOE,u16>` 9 865, `<Q8_0,3,dense,u16>` 10 419 instr) yet per-op times and A/B/C walls are unchanged: A 4 136.6 / 30 789.9 ms, B 4 440.7 / 32 180.9, C **4 438.7 / 32 171.0** (C/A +7.30 % / +4.49 %, C/B −0.05 % / −0.03 %); decode 57.568 / 60.438 / **60.583** tok/s; hashes exact both prompts; smoke ok all arms. Gate `9fcda5ff5d31f8c6` PASS (configure 3 139 ms, build 809 527 ms), ctest `ref_test|arch_test|deepseek41_test|engine_e2e_test` 24/24 (29.43 s); re-run on final tip `2811ae51`: PASS digest `9d2f4aa4b2f2bab8`. Controls: reverse order C-first 4 406.8 / A-second 4 108.5; clocks same (sclk 2.65–2.99 GHz, mclk 1 258); step log identical (6 144×3 + 768 + 13); C profile-ops ≈ B; plugin swap impossible (ABI version mismatch). Verdict: not a candidate for promote; prefill loss is outside the WMMA kernel body (host/engine context) — next steps in report. No merge.

**Size:** L · **Base:** `night/105-2140-prefill-diag` (`0bffbf72`) · **Branch:** `night/106-2140-prefill-fix`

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
