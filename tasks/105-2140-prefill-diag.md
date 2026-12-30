# 105 — where does the v2.14.0 prefill regression come from? (profile-ops A/B, 22k)

**Status:** complete — profile-ops A/B on `:8011` locates the +6.5 % prefill loss: GGUF-block WMMA family `moe_gemm_ggml` + `gemm_nt_ggml` = +701 ms = 61 % of the +1 146 ms table delta (q5_K +30–35 %/call, iq3_xxs MoE +30 %, q8_0 +10–12 %, iq2_xxs +7–9 %, q6_K +4–5 %), plus a ~+11 %/call floor on every other per-layer libr4d op (all_reduce, mhc_*, attn_sparse_sink, swiglu), offset by 2.14's indexer win (`index_score` −298 ms, 2 240→1 464 calls). Suspects: `libr4d/r4d_ds41_ggml.hip:3413` `gg_wm_kernel` rewrite/`R4D_GG_PART` split, `arch/deepseek41/deepseek41.cpp:3488-3510` unified `step()`/CED fold; `prefill-staging: off` ring skip not implicated. Fix proposal for 106 written, not applied. Daily `:8010` restored + watchdog active; no merge.

**Result:** `docs/reports/105-2140-prefill-diag.md`. A = CURRENT freeze `ds41-1214-v2130-indexer-block-20261228` (`b06288aa…`), B = 103 build (`5a8f74aa…`, whole `build/radiance_home` copied) on `:8011`, same daily recipe + `profile-ops: true`, spec-OFF, 19 213-token fixed prompt (same `req_sha256 df50bee4…` / `text_sha256 ff4bad56…` both arms). Profiled wall 4 333.6→4 615.5 ms (+6.51 %); 4-rank per-op totals 16 740.3→17 886.0 ms (+6.84 %). Top regressions: `moe_gemm_ggml` +353.3 ms (+9.2 %/call), `gemm_nt_ggml` +348.1 (+8.2 %), `all_reduce` +294.4 (+11.4 %), `mhc_post_collapse_rmsnorm` +121.3 (+14.2 %), `attn_sparse_sink` +118.8 (+11.6 %), `mhc_mix` +117.2 (+11.3 %), `all_gather` +43.2, `swiglu_clamped` +43.0, `moe_gather` +42.5, `gemm_nt_f32` +27.7; top improvements `index_score` −298.0 (−36.3 %), `index_topk` −38.7, `embed_lookup_ggml` −33.1. Quant-consistent: q5_K +30–35 %, iq3_xxs +30 %, q8_0 +10–12 %, iq2_xxs +7–9 %, q6_K +4–5 %, engram q6_K flat (PCIe-bound). Suspects: S1 `libr4d/r4d_ds41_ggml.hip:3413` (`gg_wm_kernel` ODD template + prefetch clamp :3546-3556, slab loop :3758-3775; `R4D_GG_PART` launch split :4375-4440) for the GGUF-block family; S2 `arch/deepseek41/deepseek41.cpp:3488-3510` unified `step()` CED fold (`ced_split_gate` :3340, `ced_band_geom` :3293) for the uniform ~+11 % floor on unchanged kernels; S3 `libr4d/r4d_ds41_sparse.hip:2006`/`:252` is the indexer win, keep. `core/sched/scheduler.cpp`/`mem_iface.h` ruled out (same chunk geometry + call counts, cold prompt). B's ring skip (arena 4.13→3.20 GiB/card, +0.93 GiB/rank VRAM weights) plausibly does not interact: both arms `prefill-staging: off` read pooled experts in place, B reads fewer from host, and 104's B-on was slower. Harness gotcha: `systemctl --user stop` delivers a second SIGTERM (`SA_RESETHAND`) so `~Engine` skips the `--profile-ops` table; send one `kill -TERM` to the radiance pid to get the 4 rank tables. Fix proposal (106): isolate ggml WMMA body/TU first, then CED-off A/B; acceptance 22k ≤ ~4 250 ms, 130k ≤ ~31.5 s, hashes exact, decode ≥ 59 tok/s. No merge; daily `:8010` restored, watchdog active.

**Size:** M · **Base:** `night/104-2140-window` (`6112ff02`) · **Branch:** `night/105-2140-prefill-diag`

## Why

104 measured the v2.14.0 merged engine (103 build `5a8f74aa…`) vs the CURRENT daily freeze
(`b06288aa…`) on `:8011`: exact, decode **+5.05 %** (56.68 → 59.54 tok/s) but prefill **slower** —
22k spec-OFF 4 130.8 → 4 398.0 ms (+6.47 %), 130k 30 796.7 → 32 009.7 ms (+3.94 %); spec-ON 22k
+8.95 %, 130k +5.08 %. `prefill-staging: on` in B was slower still (4 605 / 33 516 ms) so the loss is
in the 2.14 prefill engine (ggml.hip / sparse / scheduler / CED step), not the ring skip. GLP-steered
prefill was not exercised (no control vector). Not a promote candidate until the loss is located.

## What (conductor GPU window, this box, `:8011`, daily `:8010` down inside the wrapper)

Profile-ops decomposition A/B (this is a *diagnostic*, not a timing run — `--profile-ops` syncs per op):
- Arm A: CURRENT freeze binary `ds41-1214-v2130-indexer-block-20261228/radiance` + its home.
- Arm B: `.worktrees/night/103-upstream-2140/build/bin/radiance` + a copy of its whole
  `build/radiance_home/`.
- Same daily-host.yaml recipe, port 8011, `profile-ops: true` added (flag exists: core/config.cpp:1807
  `--profile-ops`), spec-OFF, **22k cold prompt only** (19 213 tok, same fixed prompt as 101/102/104).
- Capture each arm's per-op table from its log (the profile-ops dump), normalise to ms and % of the
  22k prefill total, and diff A→B. Report the top 10 regressed ops (ms and %) and the top improved.
  If the table is keyed per kernel name (e.g. `gemm_nt_ggml`, `index_score`, `attn_*`, `ar_*`,
  `moe_*`), say which kernel family carries the +6.5 %.
- Then read the code: the 103 merge resolution in `libr4d/r4d_ds41_ggml.hip` (upstream +840 lines,
  `R4D_GG_PART` split), `libr4d/r4d_ds41_sparse.hip`, `libr3d/r3d_ds41_sparse.hip`,
  `core/sched/scheduler.cpp` (+219), `core/sched/mem_iface.h` (+163), the CED step (`step()` unified,
  `ced_prefill_dispatch` superseded) — name the 1–3 suspects that could explain the regressed op(s),
  with file:line. Do NOT fix in this slice; write the fix proposal for 106 (diff sketch, not applied).
- Also state whether B's `prefill-staging: off` skipping the prefill ring (arena 4.18→3.20 GiB/card,
  VRAM weights +0.93 GiB/rank) plausibly interacts with the regressed kernel.

## Deliverable

- `docs/reports/105-2140-prefill-diag.md` (per-op A/B table excerpt + top regressions/improvements,
  suspects with file:line, fix proposal), Result in task, one appended `MEMORY.md` line (never
  rewrite), push fork `night/105-2140-prefill-diag` (own call, askpass, no -f). **No merge.** Hard
  stop 45 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` UP — stop `serve-watchdog.timer` + `serve-watchdog.service`,
  daily down, wait no `radiance` process, arms on `:8011`, restore daily, restart timer, verify
  `:8010` + watchdog. Mac `:8000` stays UP (now 4 slots).
- 104's window scripts: `/home/don/llms/models/research/radiance/a-b-104/` (`run_all104.sh`,
  `arm-A.yaml`, `arm-B.yaml`); shared helpers in
  `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/`. Artifacts
  `/home/don/llms/models/research/radiance/a-b-105/`.
- Harbor hook: never put `git push ... main` or `-f` (any `-f` flag) on the same command line; push
  branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/105-2140-prefill-diag` ==
  `rev-parse HEAD`.
