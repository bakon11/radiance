# 163b — fix the 163 review reject: haz on Metal only, wr ranges, gemm_nt_ggml / index_topk concurrency, test

**Status:** merged · **Size:** S/M · **Base:** `main` @ `8737007a` (163 merged) · **Branch:** `night/163b-haz-fix` (tip `4198c9b8`, review merge `2026-12-28T08-22-34-333Z-night-163b-haz-fix-1798445141460.json`, merged `6a7ce632`, gate `b2ec87b93dce522e`)

## Why (163 review reject — `2026-12-28T07-13-45-683Z-night-163-decode-barriers-1798437704868.json`)

The 163 concurrent-encoder change is merged (`b005c13d`) and live on the daily. The review found
four things to fix in place (small, direct edits — no redesign):

1. **`dev_op_hazard()` (`core/device/dispatch.cpp:1208`) is never called** → `Ctx::haz_live`
   (`core/runtime/issue.cpp:1458`) computes `haz_ranges()` on every device op on AQL/HIP too,
   despite the header promising "no range work then". Gate the range work on Metal (call
   `dev_op_hazard()` / check the backend flag) so non-Metal backends pay nothing.
   Also **`metal_op_range_locked` (`core/device/metal.cpp:445`) ignores its `wr` argument** and
   always records a write — record read-only vs write ranges correctly.
2. **`rad_kernel_concurrent` (`libr4d/r4d_ds41_ggml_metal_rows.cpp:671`) marks every
   `gemm_nt_ggml` row concurrent**, but the Metal launcher keeps per-stream deferred state in
   `g_g8s` (`libr4d/r4d_ds41_ggml_metal.mm:698-716`): on a partial-batch shape mismatch the
   flushing dispatch leaves `hz_cur_disp` true, the next slice drops the pending op's ranges,
   and a later barrier can clear them before the batch's eventual flush → its output write is
   unguarded. Either mark those rows serial/opaque or declare the per-stream scratch ranges.
3. **`index_topk` may write its `score` operand in place** in the large-K fallback while
   `kRadSo_121` (`abi/rad_op_schemas.h:490`) declares it IN-only; 163 newly makes that row
   concurrent so its range set misses the write. Fix the schema (INOUT) or drop the concurrent
   row.
4. Add a small **dedicated test for the hazard state machine** (host test; ranges → clash
   decision → barrier placement) and fix the report's "36 indirect dispatches" wording (it is
   inconsistent with 844 barriers / 44 encoder opens; measured counts are fine).

## Bar / acceptance

- All four fixed; rebuild + host tests pass.
- Re-run the paired quiet `:8020` same-build A/B (doc probe 120 tokens × 3 fresh reps, like
  163): **must hold ≥ +5 % tok/s vs `RADIANCE_DEC_CONC=0`** (163 got +5.14 %; if a fix
  costs more than ~1 % find out why — e.g. which rows went serial), tok/step and md5s unchanged.
- Report: append a "163b" section to `docs/reports/163-decode-barriers.md` (or a small new
  `docs/reports/163b-haz-fix.md`), Result in task, one MEMORY line, gate PASS on final tip,
  push fork `night/163b-haz-fix` (own call, askpass, no -f). **No merge.**

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Check `ps -axo pid,command | grep
  'bin/radiance'` before stopping anything: daily `:8000` may be up or down depending on whether
  slice 166 is still running — do NOT start `:8000`, only serve `:8020` and leave `:8000` DOWN.
  Never touch `:8010`. Build `scripts/mac/mac-build.sh` from the worktree. `:8020` from a copy
  of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to `build/radiance_home`),
  script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m163b/`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if trigger_test/text/quant/recipe
  test fails, delete its `.o` under `build-host/tests/CMakeFiles/` and rebuild with
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate (`tokenizer_perf_test` load-flaky,
  re-run once).
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/163b-haz-fix` == `rev-parse HEAD`. **Hard stop 60 min** — RC4 freezes 04:00
  and cuts 05:00 CST.

**Result (all four fixed; bar held — paired +5.38 % median, +5.25/+5.38/+10.11 % per rep):**

- **Fixes:** (1) `issue.cpp` gates `haz_live` on `dev_op_hazard()` (AQL/HIP/host pay no range
  work); `metal_op_range_locked` honours `wr`. (2) `gemm_nt_ggml` stays concurrent: on a
  partial-batch shape/type mismatch the `g_g8s` flush sets `replay`, and `gg_g8_flush`
  re-announces pending slices' x/y host ranges via `rad_metal_op_range` right before the
  flushing dispatch (clean 8-batches add nothing). (3) `kRadSo_121` `score` is `RAD_SO_IO`
  (large-K fallback writes it in place). (4) hazard state machine extracted to
  `core/device/hazard.h`; `tests/hazard_test.cpp` (standalone suite, 9 cases / 51 checks, passes
  host) covers ranges → clash → barriers; 163 report "36 indirect" wording corrected to the
  measurement-consistent 844 = 808 probe launches + indirect slot-GEMVs (rad_metal_encoder path)
  − 44 encoder-first dispatches. No kernel/MSL/math change; rollback `RADIANCE_DEC_CONC=0`.
- **A/B:** same binary, quiet `:8020`, doc probe 2347 tok greedy 120 × 3 fresh reps (cache 0),
  one boot/arm: off tok/s 53.69/53.10/56.77 step 47.55/48.08/48.04 vs dep 59.12/55.96/59.75 step
  45.11/45.62/45.64 → paired tok/s **+10.11/+5.38/+5.25 % (med +5.38 %), block +10.11 %**, step
  ms −5.14/−5.12/−5.00 %, md5 identical every rep (34ec3de0/71783d85/0a7af65c); tok/step equal
  on reps 2–3, rep 1 differed only in adaptive draft-depth segmentation (47 vs 45 steps, same
  md5; median tok/step 2.553 both).
- **Report** `docs/reports/163b-haz-fix.md`; artifacts `~/m163b/`; `:8020` killed, `:8000` left
  down, `:8010` untouched. Gate `radiance-mac` **PASS `d676023f457c0c4b`** on `c9c1d55d`; docs
  re-gated **PASS `12ac589eebaa29f2`** on `8e65c062` (final tip). Fork `night/163b-haz-fix`
  pushed; no merge.
