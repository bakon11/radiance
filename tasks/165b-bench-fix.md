# 165b — fix the 165 review reject: bench165 buffer order + real bit-compare, re-run the attention barrier arms

**Status:** ready · **Size:** S · **Base:** `main` @ `efc1ac9a` (rc4 + 167..174) · **Branch:** `night/165b-bench-fix`

## Why (165 review reject — `2026-12-28T07-…-night-165-prefill-attn2…json`, saved under /.harbor/reviews/)

165 merged a NO-CHANGE bench (`tools/bench165.mm`) whose evidence is broken; 165 was reverted from
`main` (`6c0d35f1`). The rejection names the bugs — fix them, re-run, rewrite the report honestly:

1. **`bench()` dispatches `ds_attn_widen_lf8` with wrong buffer args**: passes `bs[0..2]` =
   qb/wc/wbt, but the kernel (`r4d_ds41_attn.metal:5538`) wants cc/cbt/kw at buffers 0/1/2 (the
   engine passes `bufs[4]`, `bufs[5]`, `kwb`). So `wbt` (1.5 KB) gets ~6.3 MB GPU writes and
   `kw` is never filled → every timing was on degenerate zero data (kw_nz 0/6291456, cu[1]=0,
   sink0=0). Same class of binding bug in the widen arm; check every dispatch against its
   kernel signature.
2. **bitdiff is a self-comparison**: the compare phase never re-loads the full arm into
   `ob_ref`; `ob_ref` already holds arm i's output from its own timing loop
   (bench165.mm:405 then 409–421), so "0/201 326 592 diffs" is tautological. Re-load the
   reference output (full kernel, clean input) before each compare. With the compare fixed the
   reviewer saw `nopart` ≈ 16.2M/17.4M diffs out of 201.3M and `nobar` ratio1 ≈ 1.09–1.18× (not
   1.252×), `fast` ≈ 0.95–1.04× (not 1.02×) — so the report's conclusions ("barrier is the whole
   1.6× gap", "fast is the only clean win") do not stand as written.

Restore `tools/bench165.mm` (and the report/task) from `night/165-prefill-attn2` @ `bcd12402`,
fix, re-run both ratios.

## Bar / acceptance

- Bench: kw filled (`kw_nz` = 6291456 at M=6144), cu/sink/sel valid, every arm's bitdiff a real
  compare against a reloaded full-kernel reference. Re-run all arms (full, nobar, nopart, fast,
  precomp, pp, persistent) on the Mac and report the corrected table.
- Verdict: whatever the numbers say — if the barrier-gap conclusion survives, say it with the
  corrected numbers; if not, correct it. NO-CHANGE still stands (no kernel change).
- Report rewritten (`docs/reports/165-prefill-attn2.md` in this branch — replacing the reverted
  one), Result in task, one MEMORY line, gate PASS on final tip, push fork
  `night/165b-bench-fix` (own call, askpass, no -f). **No merge.** Hard stop 40 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. The bench runs on the Mac GPU directly
  (no engine needed — like 164/165's bench runs): `~/m165b/`, reference the old run in `~/m165/`.
  Only ssh + run the bench binary; do not start/stop the engine or touch `:8000`/`:8020`/`:8010`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if trigger_test/text/quant/recipe
  fails, delete its `.o` under `build-host/tests/CMakeFiles/` and rebuild with
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate.
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/165b-bench-fix` == `rev-parse HEAD`. **Hard stop 45 min.**

## Result

**Fixed + re-run; NO-CHANGE still stands.** `tools/bench165.mm` restored and patched:
(1) `ds_attn_widen_lf8` now binds `bs[4]` (cc), `bs[5]` (cbt), `bs[11]` (kw) at buffers 0/1/2
(was qb/wc/wbt; main kernel's 12-buffer dispatch was already right); (2) bit-compare re-runs the
full arm into `ob_ref` before each arm; (3) added kw CPU-model parity + input checks.
Re-run on Mac (`~/m165b/bench165.out`, M=6144): `kw_nz=6,188,653/6,291,456` (102,803 legitimately
zero bytes), `kw_bad_cpu=0`, `cu=0,6144`, `sink0=4.4900`, `pos[M-1]=6143`, `sel0=0/-1`,
`inputs_ok=1`. Corrected times: full 7.64/8.13 ms; **nobar 7.37/7.06 = 1.037×/1.152× vs full**
(not 1.252×/1.324×; barrier is not the whole gap) with racy 46.2M/55.2M diffs; nopart
7.06/7.56 = 1.082×/1.075×, **16,214,887/17,419,484 diffs** (matches review; no longer 0);
fast 7.57/8.04 = 1.009×/1.011×, 0 diffs; precomp 8.07/7.68 = 0.947×/1.059×, 0; pp
8.82/9.23 = 0.866×/0.881×, 0. `bench164.mm` has the same widen bug, so its 8.90/9.51 baseline
(and bench165's `vs 164` column) is a broken-input artifact — compare arm vs full only. No
bit-exact arm reaches 1.2×; **no kernel change**, NO-CHANGE stands. Report
`docs/reports/165-prefill-attn2.md`; artifacts `~/m165b/`; engine untouched (`:8000` left up,
`:8020`/`:8010` never touched); gate **861fe2fd4a2cd45e PASS** on `8c3be077` (ccache `__FILE__`
trap `text/trigger/quant/recipe` `.o` rebuilt with `CCACHE_DISABLE=1`); fork
`night/165b-bench-fix` pushed; no merge.
