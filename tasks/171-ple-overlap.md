# 171 — remove the 2 PLE host-gather drains per verify pass (embed_lookup_planes host_join syncs)

**Status:** ready · **Size:** M/L · **Base:** `main` @ `5588d82f` (rc4 + 167/168/168b/169/170) · **Branch:** `night/171-ple-overlap`

## What

RC5 decode kernel/pipeline work. RC4 daily 67.2 tok/s; 167 map: step 45.6 ms = ~41.5 ms GPU
busy (verify 36.2 + drafter 5.4) + ~4 ms host/edges, and **2 `waitUntilCompleted` per verify
pass** are the PLE `embed_lookup_planes` host_join drains (162: they split pass 0 into 3
command buffers — GPU spans 25.9 / 12.7 / …; 167: ~2 × 0.9 ms host, forces 2 syncs per pass,
"engine pipeline change"). 170 falsified the fold kernel as a win (fn is L2-resident; fold cost
= dispatch ramp); this drain is the next biggest named engine-side item (~1–1.8 ms ≈ 2–4 %).

**Do:** read the PLE path — `embed_lookup_planes` / `host_join_wait` / `sync_locked` in
`core/device/metal.cpp`, `core/runtime/{issue.cpp,rowprefetch.*}`, `libr4d/r4d_rows.cpp`,
`core/runtime/ctx.*` (grep `host_join`, `embed_lookup_planes`). Understand in 20–30 min: what
does the host actually compute after the sync (which indices/tables are needed, 2 PLE layers),
and why it must wait for the GPU. Then ONE lever that removes/overlaps the sync:
- do the gather on the GPU (a small kernel reading the embedding table) instead of a host sync, or
- issue the GPU work that produces the index earlier and move the host gather off the critical
  path (e.g. double-buffer the step's PLE tables, or gather for layer k+1 while layer k runs), or
- if the sync is spurious (data already ready before the encoder), drop it.

Bar: quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps): step
**−0.8 ms or more** (target −1.5), decode **+1.5 % or more** (stretch +3 %); tok/step equal,
md5 identical across reps (or honest drift stated); pass 0 drop from 2 waitUntilCompleted to
≤1 (or fewer cb splits); 4-doc + image smoke; rec171 kbench fixtures + floors equal base if
MSL math changed. Report `docs/reports/171-ple-overlap.md`, Result in task, append ONE MEMORY
line (never rewrite MEMORY.md), gate PASS on final tip, push fork `night/171-ple-overlap`
(own call, askpass, no -f). **No merge.** Hard stop 100 min; honest NO-CHANGE with measured
map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (main `5588d82f`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m171/`; 167 probe
  scripts in `~/m167/` (`RADIANCE_LAUNCH_PROBE=1`, `RADIANCE_METAL_CBTIME=1`,
  `RADIANCE_STEP_TIMING=1`).
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/171-ple-overlap`
  == `rev-parse HEAD`.
