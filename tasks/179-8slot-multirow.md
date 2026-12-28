# 179 — 8-slot per-request decode: multi-row (M≤32) shared-weight GEMV (dense + MoE slot loop)

**Status:** ready · **Size:** L · **Base:** `main` @ `dacdfb39` (rc6 + 177/178) · **Branch:** `night/179-8slot-multirow`

## Why

8-slot serving is the last goal item (TTFT p99 tail: L8 p99 47.6 s at 4 slots). 168/168b proved
8 slots fixes TTFT on the probe (p50 0.988 / p99 2.848 s, agg 67.6 tok/s ≥ 58) but per-request
decode falls to **12.60 p50** (4 slots: 22.7; bar 21) — one dispatch lever (gg_tile 24..27 for
M 17..63, `RADIANCE_GG_TILED_M`) gave only +10 %. 168b's measured conclusion: *the MoE weight
band (33 % of the step) scales with T and is at its floor; closing the rest needs a multi-row
(M≤32) shared-weight dense GEMV kernel and the same for MoE's slot loop.* That is this slice.

## What

1. **Re-map the 8-slot step** at current `main` (rc6) on `:8020` (`max-num-seqs: 8`,
   `RADIANCE_GG_TILED_M` on): one 8-slot steady-state step profile (launch probe / RadMetalStats)
   → confirm the MoE weight band share and which families scale with the per-slot row count T
   (the shared expert / dense weight GEMVs and the MoE slot loop; the `ds_moe_gemm_mxfp4_v`
   drafter kernel got vectorized in 174 — check whether it covers this band).
2. **Multi-row (M ≤ 32) shared-weight dense GEMV**: one weight read serves up to 32 rows (the
   whole 8-slot verify T band) instead of per-row GEMV — the dense GEMV families that scale with
   T. Same for the MoE slot loop (batch the slots' shared-weight work into one launch).
   Bit-exact vs the M=1 kernel at equal inputs (md5/logprobs) or state exactly where it drifts
   (bf16 near-ties only, as in 175b).
3. **Bar** (quiet `:8020`, same build, 8-slot run like 168b's `probe_l8_ttft.py`): **per-request
   decode p50 ≥ 21 tok/s** (168b 12.60; 4-slot ref 22.7) with agg ≥ 58 tok/s, TTFT p50 ≤ 5 s /
   p99 ≤ 10 s unchanged-or-better; no `cu`-guard refusal (the 169 stale-`cu` refusal at 8-slot
   load must be absent in ≥2 consecutive 48-request L8 runs; if it recurs with the same dump,
   report it, don't chase it). Single-stream decode must not regress (−1 % max, md5 same).
4. If the full bar misses, land what pays with its rollback flag and say so honestly (e.g.
   per-req 16–18 tok/s + agg 62).

## Deliverable

- Report `docs/reports/179-8slot-multirow.md` (step map, kernel, paired 8-slot numbers, exactness,
  48-req L8 runs ×2), Result in task, append ONE MEMORY line (never rewrite), gate PASS final tip,
  push fork `night/179-8slot-multirow` (own call, askpass, no -f). **No merge.** Hard stop 120 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` UP (rc6) — stop it for
  the `:8020` serve, **leave it DOWN** at the end (parent restores). Never touch `:8010`. One
  engine at a time. `:8020` from `deploy/mac/mac-daily.yaml` copy: sed port 8020,
  `max-num-seqs: 8`; radiance-home `build/radiance_home`; `RADIANCE_BIN`/`serve-mac-daily.sh`.
  168b's probe scripts are in `~/m168/` (e.g. `probe_l8_ttft.py`); 168b artifacts in `~/m168b/`.
  Artifacts `~/m179/`. Build `scripts/mac/mac-build.sh` from the worktree.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild `CCACHE_DISABLE=1`.
- Harbor hook: never put `git push ... main` or `-f` on a command line; push branch by name.
  `fork` = GitHub; verify `ls-remote fork refs/heads/night/179-8slot-multirow` == `rev-parse HEAD`.
