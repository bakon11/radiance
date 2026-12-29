# 179 — 8-slot per-request decode: multi-row (M≤32) shared-weight GEMV (dense + MoE slot loop)

**Status:** merged (review merge; merged `94b4c57f`, gate `947463b053d1a078`; bar partial — dense 83→45 ms/step, 8-slot per-req 12.9→13.1, agg 69.9→72.7–75.6, TTFT p50 ~0.86 / p99 1.2–3.3 s; 21 MISS) · **Size:** L · **Base:** `main` @ `dacdfb39` (rc6 + 177/178) · **Branch:** `night/179-8slot-multirow`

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

## Result (bar partial — kernel lands and pays; per-req 21 tok/s MISS)

Step map at rc6 (quiet `:8020`, `--profile-ops`, 32-step dump diff): greedy 8-stream load is
M=32 (`draft-depth-lawless 3`), probe traffic (`probe_l8_ttft.py` temp 0.7) is M≈13–18
(adaptive depth drops under sampling). At M=32, baseline total 197.2 ms/step: dense GGUF GEMV
`gemm_nt_ggml` **83.02 ms (42.1 %)**, 562 calls / 3162 launches — chunked sites 6 weight reads
per call (ceil(M/6)), tiled sites 1 launch but slow (N=32768 K=1280 q6_K 14.16 ms/step, not
the 2.39 the 168 report quoted); routed MoE `moe_gemm_ggml` **72.69 ms (36.9 %)**, already 1
launch/call (`gg_slg_launch` slot-list indirect grid.z) at ~773 GB/s of expert weight (floor);
logits 12.60; fold 7.85; attn 6.50; gemm_nt 13.14; moe_gemm_q 6.42. Probe band total 107.1
ms/step: MoE 39.89 (37 %, 794 GB/s), dense 38.43 (36 %), logits 10.17, gemm_nt 8.27, fold
7.95, host sampling 3.90.

Kernel `gg_mrow_q8/q5/q6_{bf16,f32}` (`libr4d/r4d_ds41_ggml.metal` + `_metal.mm`): one warp
per (output column, 8-row block), 4 warps/TG, grid ceil(N/4)×ceil(M/8), gated M 7..32,
K ≤ 8192, ty 0..2 (logits ty2 f32); same unit chain/8-term group sums/5-step xor tree as
`gg_warr_row` so one weight decode serves 8 rows; `uint4` x loads with the alignment test
hoisted out of the body (per-row branch cost 1.9×). Rollback `RADIANCE_GG_MROW=0`. Isolated
bench vs chunk: 1.49–2.64× faster per dense call at M=32, 1.35–2.2× at M=16. Engine profile
(greedy M=32): dense 83.02 → **45.34 ms** (−45 %, launches 3162 → 562), logits 12.60 →
10.36, kernel-sum step 197.2 → **153.3 ms** (−22 %). Exactness: arithmetic order is the
chunk path's per row; bf16 outputs differ in 0.015 % elements (all 1 bf16 ulp; 0 at
K ≤ 1024), f32 logits 1-ulp low bits on 44 % — stated as near-tie drift only.

Quiet `:8020`, same build, `probe_l8_ttft.py --levels 8 --requests 48`: paired off 48/48
206.5 s agg 69.9 TTFT 884/1193 ms dec p50 **12.92**; on runs 48/48 ×3: 200.2 s / 72.7 /
847/2819 ms / **13.23**; 191.7 s / 75.6 / 874/1202 ms / **13.05**; 193.6 s / 74.8 /
857/3266 ms / **13.34**. Bar: per-req p50 ≥ 21 **MISS** (13.05–13.34, +1–3 % paired, +5 % vs
168b 12.60); agg ≥ 58 MET; TTFT p50 ≤ 5 s / p99 ≤ 10 s MET on the quiet runs (0.85–0.87 s /
1.2–3.3 s); no cu refusal in 2 consecutive 48-req L8 runs MET (both 48/48, clean logs);
single-stream 3/3 token md5 identical (`6cb97536`/`55451685`/`b2e5c399`), decode −0.16/−0.09/
−0.08 % MET. Step-time probes (`/metrics` steps, 8×300): greedy 241.6 vs 277.0 ms/step
(−12.8 %), sampling 228.5 vs 316.8 ms (−27.9 %). MoE slot loop needed no change (already one
launch, BW floor); the shared expert is in the dense family and got the kernel. Report
`docs/reports/179-8slot-multirow.md`, artifacts `~/m179/`. Mac: `:8020` killed, `:8000` left
down, `:8010` untouched. Gate PASS `2c060031da0a132a` on `6bf0e763`; fork
`night/179-8slot-multirow` pushed, no merge.
