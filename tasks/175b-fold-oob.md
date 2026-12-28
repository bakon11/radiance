# 175b — fix the 175 review reject: `tg[16]` OOB write in `ds_pcn_mix_qfs4` + the rstd/slice-done race; daily crashed

**Status:** ready · **Size:** S/M · **Base:** `main` @ `5fee3613` (rc4 + 167..175 + 165b/165c) · **Branch:** `night/175b-fold-oob`

## Why (175 review reject + a real crash)

175 (merged `9bda7a45`) landed fold split-pcn (`ds_pcn_mix_qfs4`, −17 % fold family / step
−0.4 ms / decode +1.98 %) but the review rejected it on a real bug, and the daily segfaulted
during a BetterBench run at 12:34 CST on that build (`~/ai/daily.log`; daily now runs with
`RADIANCE_FOLD_SPLITPCN=0` rollback):

1. **`threadgroup float tg[16]`** (`libr4d/r4d_ds41_attn.metal:2544`) but the q stage writes
   `tg[i * 16 + sg]` for `QPT = 2` (`:2489` → indices 16–31): 64-byte threadgroup OOB write on
   every launch. The base `ds_pcn_mix_qfw` reserves `tg[16 * 2]` (`:2524`). Fix: size `tg` for
   the max QPT (e.g. `[16 * 2]`) and check every other QPT-indexed scratch in the new kernel for
   the same bound (the scratch stride Q+9 / the `rows*(Q+9)` layout too).
2. **Residual ordering race**: non-last pcn slices read `rstd` at `rowp+Q+7` after the last slice
   raises the row flag, but the last q TG's `fin` zeroes `Q+9` entries (incl. that `rstd` and the
   slice-done flag at `Q+8`) after all q TGs finish — no counter guarantees slow slices read
   first → a scheduled-late slice can read zero or spin. Fix (a done-counter before the zeroing,
   or don't zero `rstd` until all slice TGs signalled) and state it.
3. Confirm the crash: a repro (e.g. the crash dump/`~/ai/daily.log` context, or a burst) — say
   whether the OOB write plausibly explains it; no promise needed.

## Bar

- Quiet `:8020` same-build paired A/B (doc 120 tok greedy × 3 fresh reps): the 175 win must
  survive the fix — step **−0.35 ms or more** vs `RADIANCE_FOLD_SPLITPCN=0`, decode **+0.8 % or
  more**; tok/step equal; md5 identical-or-honest-drift as 175; 4-doc + image smoke;
  **plus a 48-request concurrent burst at 4 slots (BB-like) without a crash** (e.g. simple
  concurrent curl/python: 48 requests, all ok=true). rec175 fixture + floors re-checked if the
  kernel math changes (it shouldn't — sizing only).
- Report `docs/reports/175b-fold-oob.md` (or add to 175's), Result in task, append ONE MEMORY
  line (never rewrite), gate PASS on final tip, push fork `night/175b-fold-oob` (own call,
  askpass, no -f). **No merge.** Hard stop 60 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (rollback flag
  `RADIANCE_FOLD_SPLITPCN=0`) — stop before serving `:8020`, leave DOWN at the end (parent
  restores with the merged fix). Never touch `:8010`. Build `scripts/mac/mac-build.sh` from the
  worktree. `:8020` from `deploy/mac/mac-daily.yaml` copy (sed port 8020, max-num-seqs 4,
  radiance-home `build/radiance_home`). Artifacts `~/m175b/`; 175 artifacts `~/m175/`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line; push branch by name.
  `fork` = GitHub; verify `ls-remote fork refs/heads/night/175b-fold-oob` == `rev-parse HEAD`.
