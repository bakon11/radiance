# 169 — root-cause the intermittent `ngram_ids` step refusal at 8 slots (M=34 / M=18, step ~524)

**Status:** ready · **Size:** M · **Base:** `main` @ `1088847b` (v2.13.0-rc4 + 167 + 168) · **Branch:** `night/169-ngram-m32-crash`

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
- Note harbor hook: never put `git push ... main`/`-f` on a command line (even in a chain) —
  push the branch by name only. `fork` = GitHub; verify `ls-remote fork
  refs/heads/night/169-ngram-m32-crash` == `rev-parse HEAD`.
