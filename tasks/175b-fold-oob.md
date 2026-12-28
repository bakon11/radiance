# 175b — fix the 175 review reject: `tg[16]` OOB write in `ds_pcn_mix_qfs4` + the rstd/slice-done race; daily crashed

**Status:** merged · **Size:** S/M · **Base:** `main` @ `5fee3613` (rc4 + 167..175 + 165b/165c) · **Branch:** `night/175b-fold-oob` (tip `e658c235`, review merge, merged `64176cfb`, gate `02c7ed6704cec613`)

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

## Result

**MET.** Fixed both 175 reject bugs in `libr4d/r4d_ds41_attn.metal` only (no arithmetic change):
`ds_pcn_mix_qfs4`'s `threadgroup float tg[16]` → `tg[16 * 2]` (q stage writes `tg[i*16+sg]` for
QPT=2, indices 16–31; QPT is constexpr 2 and the only QPT-indexed shared array; scratch stride
`Q+9` slots 0..Q+8 matches `.mm`'s `rows*(Q+9)` and grid `rows*4+rows*NQ`=68 at rows=4). Race:
`fin` zeroed all `Q+9` entries incl `rstd` `Q+7` and the slice ready flag `Q+8` while late slices
still spun/read; `rowp[Q+2]` now counts S slice arrivals + S completions, each slice's tid0 reads
`rstd` once into `tg[0]` (broadcast) and signals at the read before its `y` pass, `fin` spins until
`Q+2 >= 2*S` before zeroing — no added barriers vs 175 (an earlier post-`y` signal cost
0.1–0.2 ms/step and was replaced). Evidence the race was live on 175: rec175 replay worst rel_l2
2.470e-03 → **1.337e-07** (same as `SPLITPCN=0`), and 175's fold rep1 md5 differed across its own
boots (`8e04f511` vs `1b1b67d8`); fixed fold md5s stable across 3 boots. Quiet `:8020` same-build
paired A/B doc 2346 tok greedy 120×3 (`~/m175b/out_ab3`, boot/arm): base 43.9/44.6/44.4 ms,
60.80/61.20/60.10 tok/s → fold 43.5/44.2/44.2 ms, 62.75/63.19/60.35 tok/s; **step −0.4 ms
median** (paired −0.4/−0.4/−0.2; bar ≤−0.35 met), **decode +3.21 % paired median** (block
60.80→62.75; bar +0.8 % met); tok/step equal rep3 (2.67/2.67), reps 1/2 gain one accepted draft
(2.67→2.73, 2.73→2.79) from the bf16 drift; md5 rep2 identical `53010bc8`, reps 1/3 drift
`92257d74/93ae9b85`→`95fb4e77` (coherent, honest). rec175 re-check 6/6 pass 1.337e-07 (no
re-record needed). **48-request concurrent burst at 4 slots: 48/48 ok=true**, alive + post-burst
request ok, wall 57.7 s, no crash (`~/m175b/burst.json`). Smoke: caps all true; 4 docs coherent +
image `Red`. Crash plausibility: daily.log first boot env only `RADIANCE_API_KEY` (split-pcn on),
SIGSEGV (no `.ips`) after a 200-tok chat done and the next same-shape stream started — the 64 B
OOB every launch + race are plausible contributors, not proven. Report `docs/reports/175b-fold-oob.md`;
artifacts `~/m175b/`; `:8020` killed, daily `:8000` left down, `:8010` untouched; fork
`night/175b-fold-oob` pushed, no merge. Gate: PASS `0f284466b783c105` on `0afb381c`.
