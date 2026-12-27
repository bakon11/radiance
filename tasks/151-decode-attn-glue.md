# 151 — decode: sparse-attention simdgroup + glue wave fusion

**Status:** open · **Size:** M–L · **Base:** `mac/metal` @ `21e556af` (+ rebase before Mac turn) · **Branch:** `night/151-decode-attn-glue`

## What

RC1 decode step ~50.4 ms (55.5 tok/s combined, spec ON). After 143 folded the mhc family to 106
launches / 5.87 ms (11.6 %), what is left at the step: `attn_sparse_sink` ~9 % (5.6–7.0 ms, 43
calls in the 95/96 profile; re-measure) and **~1 000 tiny glue launches (~17 % of calls)** —
swiglu/unclamped, rmsnorm, scatter/gather, rope rows, post-conv — each launch paying its own
dispatch gap on a 50 ms step.

`docs/plans/decode-halving.md` (115, general design): 118 dense chains, 119 attn sgmm (`mv_mma`
16×16 simdgroup_matrix; `csa2_sgmm` sparse attention decode on 8×8 simdgroup_matrix with split-K
parts + merge, bit-equal to the scalar path), 120 glued waves (fused glue that keeps the glue's
bits: hc post into the next prenorm, swiglu+actq, kv row, join+hc post in the down reduce).
Research update (rc2-roadmap): llama.cpp #29335 — Metal attention is the weak spot under batch
but single-seq sparse attention on tensor tiles is the standard fix; mlx-lm #2027/2013 (DSA
sparse kernels fused).

**Goal: cut the non-MoE, non-mhc decode step ≥8 % (stretch ≥12 %) — one lever: (a) sparse
attention decode on simdgroup-matrix tiles for the verify band (`M = 1+depth`), or (b) fuse a
glue chain that the profile shows is a top-5 family (e.g. swiglu + act quant + next rmsnorm)
— with byte-identical output where possible.**

## How

1. Quiet `:8020` DECODE profile at tip (spec ON, short + 22k): the full family table of one step
   (calls, ms, share), name the top non-MoE families and the glue chains worth fusing. Spec-OFF
   band for the regression check.
2. Row-bench the candidate at the real shape from the committed `.metal` (bench command in the
   report): attn sgmm at the verify M vs the current `ds_attn_dec_*`; or the fused glue chain vs
   the two-three separate launches.
3. Wire ONE lever behind an env rollback knob (default on), gated on the band it was benched in;
   keep other M on the old path; bit-exact vs the shipping bitset if possible (else record
   22k spec-OFF md5 + short-answer content both arms).
4. kbench floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index`
   10/10, `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`, `rec140`, `rec141`); new kernel owes a
   kbench fixture (worst rel_l2 quoted).
5. Quiet `:8020` step A/B, 22k check; report `docs/reports/151-decode-attn-glue.md`, Result in
   this file, one MEMORY.md line, gate PASS on pushed tip, push `fork night/151-decode-attn-glue`,
   **no merge**.

## Acceptance

- One non-MoE/non-mhc family or glue chain cut so the step improves ≥8 % (stretch ≥12 %) vs
  same-window base; spec-OFF / 22k no regression >2 %; kbench floors; fixture; determinism
  recorded; gate PASS.

## Stretch (not acceptance)

- Step ≤44 ms spec-ON at the 22k profile row.

## Harness

- **fact 2035: `:8000` daily DOWN while any `:8020` serves** (stop listener, down whole window,
  restart once at end from `~/ai/src/radiance-mac-daily`:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`,
  ~50 s, /v1/models + smoke `Reply with exactly: back online.`).
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, `~/ai/src/radiance-mac/build/bin/radiance --config <tmp>`
  background, poll /v1/models ≤360 s, kill by PID. Profile: `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`.
- Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`__FILE__` trap → `CCACHE_DISABLE=1` text/quant/recipe `.o`).
- **LEASE: poll `/home/don/.hermes/cache/scratch/mac_free_150` (60 s) before ANY Mac work; host
  work first; touch `mac_free_151` when completely done.** Rebase onto mac/metal if the tip moved
  before your Mac turn; abort on conflict, note it. `git push` alone, no `-f`.
- **DEADLINE 06:00 CST 2026-12-27 (hard): report + gate + push by 05:30 CST. If your Mac turn
  starts after 04:00, do the smallest complete lever; if the flag hasn't arrived by 04:30, note
  blocked, touch your flag, report.**
- Do NOT cite TensorFold. Commit early.
