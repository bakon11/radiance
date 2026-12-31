# 182 — Mac full-scan `index_score` on wide BF16 NAX (32x32x128)

**Status:** ready
**Size:** L
**Base:** mac/metal @ 0538c750
**Branch:** night/182-mac-indexer-nax
**Date:** 2026-12-31

## Objective

After slice 145's candidate-block gather, the Mac long-context prefill growth term is still the
`index_score` full scan: 130k profile index_score 10 999.1 ms of 65 342.0 ms prompt (16.8 %;
ratio-2 layers 2/8/14, candidate producer layer 20, and every call under live width 32 768).
The untouched full-scan q4 kernel is 14.1 ms per row-part at M=256, ctx 130 099 (ratio 1) and runs
scalar FMA dots (32 heads × 128 dims per key per row).

Port the **wide BF16 NAX indexer** idea from mlx-serve PR #1574 (`idx_nax_wide`: 32x32x128 BF16
NAX matmul2d, 8 simdgroups, 24 rows per threadgroup, unrolled K=128) to a new Metal kernel
`ds_index_score_nax_wide` for the full scan when H=32, key format e4m3_ue8m0_32 (kf8), D=128,
block=0, Mv==M, M>=128, C>=32768, S==1. It stages 32 decoded keys (e4m3 + ue8m0 scale) in
threadgroup bf16 and scores 32 heads × 32 keys with `mpp::tensor_ops::matmul2d` per row, then
applies the head weights and bf16 rounding. Target >=1.8× on the row bench at M=256, C=130 099
(q4 14.1 ms → <=7.8 ms) and prompt_ms at 130k down >=3 % (65.2 → <=63.2 s) on a paired quiet A/B.

Reference: `~/.hermes/cache/scratch/nightprep/mlx_ref/idx_nax_wide.metal` (STRML, mlx-serve
#1574; 32x32x32 BF16 NAX descriptor with left/right; their full-scan speedup on an already NAX
baseline is 1.01–1.04×; our baseline is scalar, so the gain here is larger). `docs/reports/145-prefill-indexer.md`
and `142-longctx-prefill.md` carry shapes/numbers; `libr4d/r4d_ds41_attn.metal` lines 189–460
(q4 kernel + DsScoreA) and `_metal.mm` `index_score_m` lines 400–520 are the insertion points.

## Acceptance

- New kernel `ds_index_score_nax_wide` compiles on the Mac (Apple clang, Metal 4 `matmul2d`), with
  rollback env `RADIANCE_INDEX_SCORE_NAX=0` (default on) and `RADIANCE_INDEX_SCORE_Q4=0` kept as the
  old kernel. The gather path (`block=8`) stays on q4; small-M / generic / non-S==1 paths unchanged.
- Row bench `tools/bench182.mm` (Mac M5U, 9-rep median) at M=256, ratio 1 and ratio 2, ctx 64 150 and
  130 099: wide <= q4/1.5 at 130 099 (target <=7.8 ms), and exactness recorded: max |Δscore| <=
  1e-3·max(1,|score|), top-512 selected indices equal (nonfinite count equal), no NaN/Inf.
- Paired quiet engine A/B on a candidate serve (same binary/config, `:8020` or a free port, Mac daily
  `:8000` stopped for the window; Mistral `:8020` if it still runs may stay): 130k prompt_ms wide
  <= q4 arm −3 %, 64k prompt_ms <= q4 −2 %, with deterministic greedy content length/hash recorded
  for both arms (if content drifts, record both and the changed-token count).
- kbench floors on the final build: rec145_index_gather 80/80 exact, rec74 --op index 10/10 exact
  (small M stays q4), all existing floors as at base; host build/tests + Mac build + smoke gate PASS
  on the final tree; no merge until review verdict.

## Files

Bounded to: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `tools/bench182.mm`,
`tasks/182-mac-indexer-nax.md`, `docs/reports/182-indexer-nax-wide.md`, `MEMORY.md`. Anything else
needs a parent note. No deploy-config change (181 already put `max-num-seqs: 4` in `mac/metal`).
