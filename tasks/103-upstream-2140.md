# 103 — Merge upstream Radiance v2.14.0 onto the AMD daily line

**Status:** complete — upstream `v2.14.0` (`9de96b5f`) merged at `d51f8a85`; 19 conflicts resolved; gate `9bd31d837dac877a` passed; host tests 31/31 (197.94 s); daily `:8010` unchanged; pushed `fork` `night/103-upstream-2140` (no merge).

**Result:** `docs/reports/103-upstream-2140-merge.md`. Merge commit `d51f8a85` (parents `e33e8295` kickoff, `9de96b5f` v2.14.0). Conflict resolution kept both sides: upstream's unified `step()`/CED split + keep-for-any-block `ds_kept`, and the daily's `ced_replay`/`ced_band_rows`/`ced_force` knobs, `index_keep_on` block-8 gate, slice 100 KEEP WMMA gather, `pick_gy`, IQ2 i8 (`GgTiledArgs.xq/xs`, `R4D_GG_PART 5` launch entries) and 1214 tests. `radiance-1214-hip` gate digest `9bd31d837dac877a`; ctest 31/31 (100%, 197.94 s, incl. new `hyv4flash_dfly21_test`).
**Size:** L · **Base:** `night/102-prefill-span` (`6a406d60`) · **Branch:** `night/103-upstream-2140`

## Why

Upstream published **Radiance 2.14.0** (`v2.14.0` = `9de96b5f`, a single squash release commit on top of
`v2.13.0` `fdf733d9`; 1009 files, +84 720 / −22 899). DeepSeek areas: `arch/deepseek41/deepseek41.cpp`,
`ds41_vision.h`, `libr4d/r4d_ds41_ggml.hip` (+840), `r4d_ds41_sparse.hip` (+130), new
`r4d_ds41_ggml_gemv*.hip` / `ggml_md*.hip`, `core/sched/scheduler.cpp` (+219), `mem_iface.h` (+163), new
`core/runtime/`, new arch `ben2`, new `hyv4flash_dfly21` test. Our AMD daily line is v2.13.0 plus 229
commits of promoted work (task 86/88/92/98 upstream merges, CED prefill split, s87 GGML forms, s89b MoE
WMMA + `iq2w_kw` guard, DSpark MXFP4, 1214 config + literal image marker, task 100 indexer block skip).

Dry `git merge-tree --write-tree night/100-indexer-block-skip v2.14.0` → **19 content conflicts**:
`abi/rad_op_schemas.h`, `arch/deepseek41/deepseek41.cpp`, `core/rad_core.h`, `core/server/oai.cpp`,
`core/text/chat.cpp`, `core/text/tokenizer.cpp`, `libr3d/r3d_ds41_sparse.hip`, `libr3d/r3d_shapes.cpp`,
`libr4d/r4d_ds41_ggml.hip`, `libr4d/r4d_ds41_sparse.hip`, `libr4d/r4d_ds41_sparse_shapes.inc`,
`libr4d/r4d_ggml_wmma.hip`, `libr4d/r4d_moe_mxfp4.hip`, `libref/ref_shapes.cpp`, `libref/ref_sparse_kv.cpp`,
`tests/chatparse_test.cpp`, `tests/config_test.cpp`, `tests/deepseek41_test.cpp`, `tests/tokenizer_test.cpp`.

## What

1. In the slice worktree merge `v2.14.0` (`9de96b5f`) with `--no-ff`. Resolve each conflict keeping BOTH
   upstream 2.14 behaviour and the daily-line features (CED prefill split, DSpark hybrid/MXFP4, 1214
   config + literal image marker, s87 `r4d_ds41_gg_mr_forms.h` form table, s89b MoE IQ3_XXS WMMA decode
   path + IQ2 MoE fixes + `iq2w_kw(K) == 8` dx guard, task 100 indexer block-granular WMMA skip).
   Quote each resolved hunk and the blob evidence in the report.
2. Audit auto-merged files for silent loss in `arch/deepseek41`, `core/sched`, `core/engine*`,
   `core/format/checkpoint*`, `core/server`, `core/text/chat.cpp`, `core/rad_core.h`,
   `libr4d/r4d_ds41_ggml.hip`, `libr4d/r4d_ggml_wmma.hip`, `libr4d/r4d_ds41_gg_mr_forms.h` — grep the
   promoted markers above and state any that upstream superseded (never silently drop).
3. Gate `radiance-1214-hip` build in the worktree (build-only, daily stays up — do this AFTER 102's
   window has restored `:8010`; never build beside a live bench). Quote the gate digest.
4. Host tests from the gated build: `ctest --test-dir build -R
   'ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test|engine_e2e_test'
   --output-on-failure` plus any new 2.14 tests registered — quote totals.
5. Enumerate in the report what 2.14.0 brings for DeepSeek/engine/scheduler/chat/format (from
   `git diff v2.13.0..v2.14.0`) and anything daily-superseded.

## Deliverable

- `docs/reports/103-upstream-2140-merge.md` (merge commit + parents, conflict table + resolutions, blob
  proof, gate digest, ctest totals, 2.14 highlights), Result in task, one appended `MEMORY.md` line
  (never rewrite), gate PASS on final tip, push fork `night/103-upstream-2140` (own call, askpass, no
  -f). **No merge.** Hard stop 120 min.

## Harness

- This box (AMD 4×R9700). Build is CPU-only: run the gate + ctest; no GPU arm boot in this slice. Daily
  `:8010` up — if you need the box quiet, stop nothing (no GPU use). Mac `:8000` untouched.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip --repo "$PWD"`.
- Harbor hook: never put `git push ... main` or `-f` (any `-f` flag) on the same command line; push
  branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/103-upstream-2140` ==
  `rev-parse HEAD`. Task 98 (2.13 merge) is the template: `git show night/98-upstream-2130-merge:tasks/98-upstream-2130-merge.md`
  and report `docs/reports/98-upstream-2130-merge.md` on that branch.
