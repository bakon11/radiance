# 169 — root-cause the intermittent `ngram_ids` step refusal at 8 slots (M=34 / M=18, step ~524)

**Status:** merged · **Size:** M · **Base:** `main` @ `1088847b` (v2.13.0-rc4 + 167 + 168) · **Branch:** `night/169-ngram-m32-crash` (NO-CHANGE analysis; tip `7e67b6d0`, review merge, merged `f3c2ae1b`, gate `276bad5348f91669`)

## What

168 made 8 slots nearly ship-able (TTFT p50 0.93 s / max 2.78 s, agg 74.4) but **1 of 5**
48-request L8 runs died at step 524–526 with a `ngram_ids` step refusal: M=34 with 8 seqs
(159's earlier one was M=32 at step 525), another M=18 with 3 seqs whose `cu` operand was
garbled (`cu[0]=53950, cu[1]=-1444122334` — engine staging). The fixed M=32 geometry passes
now (test `op_ngram_ids_ds41_verify_m32`), and the `cu` operand sanity check passed on the
M=34 failure, so `ref_ngram_ids` (libref host op) refused on a **data-dependent** check —
168's report suspects: a row wider than 6 overflows `ctx-1+T > W`, or vsz/off constants
(`docs/reports/168-8slots.md` §3, `libref/ref_ngram.c` / `ref_registry.cpp`).

**Do:** read `ref_ngram_ids`'s refusal branches and the caller's row widths/spec geometry at
step ~524 (8 seqs, adaptive draft depth 4–8). Decide which guard can fire on a legitimate wide
verify (multi-row sequence with `T` rows, `ctx` near chunk end). If it is a guard that should
allow it: fix the guard or the caller; if it is a real overflow of a window buffer: fix the
cap/caller (168 added a scheduler `verify_rows_` cap — is it enough? 8 seqs M=34 with
`conv_width`?). Add a host test that reproduces the refusal deterministically (row widths from
the failing step if the child's log has them — `~/m168/`), plus check the garbled-`cu` staging
if cheap to see (same refusal class? a separate hazard? say which).

**Repro/stress bar:** quiet `:8020`, `max-num-seqs: 8`, 168's L8 48-req corpus (see 168 report /
BB corpus), **run until 6 consecutive 48/48 runs** or 35 min of runs; report fails/step. If the
failure is not reproducible, still land the code reasoning + the guard fix if you can show the
guard is unreachable — honest NO-CHANGE with the analysis is acceptable, but name the guard.

## Acceptance

- Root cause named (guard + arithmetic) or honest NO-CHANGE with the full refusal-path analysis.
- Fix if any (with a host test in `tests/ref_test.cpp`), no decode/prefill change (M≤16 path
  untouched, A/B spot check), gate PASS on final tip.
- Report `docs/reports/169-ngram-m32-crash.md`, Result in task, **append ONE line to MEMORY.md**
  (never rewrite the file), push fork `night/169-ngram-m32-crash` (own call, askpass, no -f).
  **No merge.** Hard stop 90 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (main `1088847b`,
  4 slots) — stop before serving `:8020`, leave it DOWN at the end (parent restores). Never touch
  `:8010`. Build `scripts/mac/mac-build.sh` from the worktree. `:8020` from a copy of
  `deploy/mac/mac-daily.yaml` (sed port 8020, `max-num-seqs: 8`, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. 168's artifacts on the Mac `~/m168/`
  (its probe runs/logs). Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if trigger_test/text/quant/recipe
  fails, delete its `.o` under `build-host/tests/CMakeFiles/` and rebuild with
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate.
- Note harbor hook: never put `git push ... main`/`-f` on a command line (even in a chain) — push
  the branch by name only. `fork` = GitHub; verify `ls-remote fork
  refs/heads/night/169-ngram-m32-crash` == `rev-parse HEAD`.

## Result

Done — **NO-CHANGE to serving behaviour** (analysis + refusal diagnostics + test; no decode/prefill
or kernel change). Refusal-path analysis names the guards and rules out 168's row-width suspicion:

- ds41 geometry (`heads=24 ngram=4 eos=2`, `n_spec=5`): `ctx=3`, `W=conv_width-1+n_spec=8`,
  `verify_rows_ = conv_window_entries - (conv_width-2) = 1+n_spec = 6`. Every draft path is capped
  at `n_spec=5` (DSpark `drf.depth=ctx->max_spec=5`, `block_steps_=5`, adaptive `depth_cfg_.max<=5`,
  `lookup_into`/`draft_ngram` depth `next_depth`/`step_window` = 5, scheduler chain cap 5), so
  `T = 1+n_draft <= 6` and `ctx-1+T <= 2+6 = 8 = W` **with zero slack**. The window guard
  (`ctx-1+T > W`) cannot fire on a legal verify; 168's `verify_rows_` cap is exactly the fit and is
  sufficient (rows are checked per sequence; M=34 over 8 seqs only needs each `T<=6`, e.g.
  `6,5,5,4,4,4,3,3`). All decode log lines have `n_tok/n_seq <= 6` (max exactly 6).
- The observed refusals are the **`cu` guard** (`bos<0||eot<bos||eot>M`) on corrupted/stale `cu`
  bytes read from the single-buffered step slab by the host-domain op: diag2's `cu[0]=53950` (not
  0, impossible for any staged `cu`) and `cu[1]=-1444122334` are garbage; `map.log` M=16 step 526
  after step 525 `n_tok=18` matches a stale 18-row `cu` (`eot=18 > M=16`). The garbled-`cu` M=18
  failure is the **same refusal class** (guard `cu`), not a separate hazard; the common defect is
  the engine-side slab/staging (RAW `cu` pointer into the slab read by a host op after stream
  drain; slab single-buffered and also written by the host advance `adv_row` on Metal). The
  `vsz/off` guard reads static checkpoint weights and would refuse every step if wrong.
- Changes: `libref/ref_ngram.cpp` (+22/-3) refusal diagnostics (prints `M W ctx n_seq`, every
  `[s bos eot na]`, `vsz0/off0/mult0` on the fatal path); `tests/ref_test.cpp`
  `op_ngram_ids_ds41_verify_m34` (M=34/8-seq OK + formula, 819 checks; `T=7` window refusal and
  stale-`cu` M=16 refusal pinned); no kernel/scheduler change. Mac `ref_test` runs it green.
- Stress: quiet `:8020` (daily `:8000` stopped, left down; `:8010` untouched), `max-num-seqs: 8`,
  BB L8 48-req corpus `~/m166/corpus/v1`, `RADIANCE_GG_TILED_M=1`: **6 consecutive 48/48** on the
  diagnostic build (walls 190–201 s, agg 73–74.4) and **6 consecutive 48/48** on the final tip
  (`~/m169/final/loop.txt`). No refusal in 12 consecutive runs; the staging hazard itself is not
  proven gone (NO-CHANGE, to be instrumented from the new refusal dump if it recurs).
- Report `docs/reports/169-ngram-m32-crash.md`; artifacts `~/m169/`; gate PASS (see §6 of the
  report for the final digest); :8000 left down, :8020 killed, :8010 untouched; branch pushed, no
  merge.
