# 170 — decode kernel: row-shared `mhc_post_collapse_rmsnorm_fold` (4 rows share one `fn` read)

**Status:** ready · **Size:** M/L · **Base:** `main` @ `6f9355bd` (rc4 + 167 + 168 + 168b + 169) · **Branch:** `night/170-fold-rowshare`

## What

RC5 decode kernel work. RC4 daily 67.2 tok/s (BB). 167 map: the per-layer chain is 17 launches ×
40 layers; launch overhead is not the drain — **kernel time is**. `mhc_post_collapse_rmsnorm_fold`
is 77 calls/pass, **2.13 ms/step** (~27.6 µs each, ~300 GB/s): the fold's **4× `fn` re-read**
(608 → 152 MB/step if the 4 rows share one `fn` read) and the 4-TG pc phase are its bottleneck
(167 trials: atomics not the limit; a row-shared split-K fold is the next attempt, expect
~0.9–1.2 ms/step).

**Do:** read `ds_pcn_mix` (r4d_ds41_attn.metal:1856 `ds_pcn_mix_body`, :2012 `ds_pcn_mix`,
fold in `libr4d/r4d_ds41_ggml_metal_rows.cpp`) and the 4-row/split-K structure. Make the
`fn` (fold weight) read shared across the 4 rows (or whatever the real re-read pattern is —
verify from the kernel + profile first, 20 min). Land it as a new/tuned kernel path behind a
rollback env flag if risky; bit-exact or measured-drift-honest vs the old kernel (compare the
fold output for a probe matrix; report exact md5/Δ).

## Bar

- Quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps): fold family
  **≥ 35 % faster**, step **−0.8 ms or more** (expect 0.9–1.2), decode tok/s **+1.5 % or more**
  (honest if less); tok/step equal; md5 identical across reps; +5 % full slice is the stretch.
- Re-run the 167 base probe numbers as the control (base ~45.0–45.7 ms, 58.5–59.7 tok/s there;
  main has moved: use today's build as control).
- Quality: 4 doc prompts + 1 image smoke; if MSL math changed: rec170 kbench fixtures + floors
  equal base.
- Report `docs/reports/170-fold-rowshare.md` with the kernel structure found, the change, the
  A/B table; Result in task; append ONE MEMORY line (never rewrite MEMORY.md); gate PASS on
  final tip; push fork `night/170-fold-rowshare` (own call, askpass, no -f). **No merge.**
  Hard stop 100 min. NO-CHANGE with the measured map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (main `6f9355bd`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m170/`. 167 artifacts
  `~/m167/` (its probe scripts and base numbers).
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/170-fold-rowshare`
  == `rev-parse HEAD`.
