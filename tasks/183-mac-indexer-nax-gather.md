# 183 — Mac `index_score` candidate-block gather on wide BF16 NAX

**Status:** ready · **Size:** L · **Base:** `night/182-mac-indexer-nax` @ `cb2660c4` · **Branch:** `night/183-mac-indexer-nax-gather` · **Date:** 2026-12-31

## Objective

Slice 182 put the full-scan BF16 NAX wide kernel (`ds_index_score_nax_wide`, 32x32x128) on the
`block == 0` path, cutting the 130k prefill from 43.6 s to 37.7 s. The candidate-consuming layers
(`l = 24, 28, 32, 36` at ratio 1, `block=8` with a `keep` mask from layers 20) still run slice 145's
q4 gather kernel `ds_index_score_q4` — its own row bench at ctx 130 099 is **2.064 ms** vs 14.1 ms q4
full scan (gather 6.93×) and leaves the indexer family's kept-block calls on scalar FMA dots.

Port the mlx-serve #1574 `idx_nax_wide_gather` idea (`/home/don/.hermes/cache/scratch/nightprep/mlx_ref/idx_nax_wide_gather.metal`)
to a new Metal kernel `ds_index_score_nax_gather_wide` for the long-reach, H=32, kf8, S=1, M>=128,
C>=32768, `block=8`+keep band. It must dot only the kept blocks (<=2048 a row) on the BF16 NAX
tensor path (`matmul2d`), decode the kf8 compressed key (e4m3*ue8m0) only for gathered keys,
write `-INFINITY` for unkept / unseen / invalid columns, and preserve the 145 contract at every kept
position (1e-3 relative; top-512 set equal). Default on with rollback `RADIANCE_INDEX_SCORE_NAX_GATHER=0`
(restores 145 q4 gather; `RADIANCE_INDEX_SCORE_NAX=0` and `RADIANCE_INDEX_SCORE_Q4=0` stay working).
Full-scan `block=0` wide (182) must stay untouched and byte-comparable; gather q4 remains the fallback
for smaller M / C / non-kf8 / non-S=1 paths.

## Acceptance

- New kernel compiles on Mac Apple clang / Metal 4 and runs only with `block=8`+keep, kf8, H=32, S=1,
  M>=128, C>=32768, default on (`RADIANCE_INDEX_SCORE_NAX_GATHER=0` rollback). No change to the 182
  `block=0` gate, its numbers, or q4 small-M/generic paths.
- `tools/bench183.mm` row bench at M=256, ratio 1 and 2, ctx 64 150 and 130 099: wide gather at least
  1.5× faster than slice 145 q4 gather at 130 099 (q4 2.064 ms target <=1.38 ms) and >=1.3× at 64 150;
  exactness recorded for all 4 cases: max |Δscore| <= 1e-3·max(1,|score|) on kept positions, every
  unkept position exactly `-INFINITY`, top-512 selected index sets equal (sorted-set symmetric diff 0),
  finite counts equal, no NaN/Inf.
- Paired quiet engine A/B (same slice binary, port 8021, fresh `cache_n=0` prompts, spec ON, daily
  `:8000` stopped for the window, Mistral `:8020` left): 130k prompt_ms wide gather <= q4-gather arm −3 %,
  64k <= −2 %, with greedy content length/hash/token ids recorded for both arms; if spec-ON boot drift
  appears record both and changed-token count. Report absolute prompt_ms and tok/s.
- kbench floors on the final build: rec145_index_gather 80/80 exact 0.0, rec74 --op index 10/10 exact
  (default and `RADIANCE_INDEX_SCORE_NAX=0`), pre-existing rec74 all-rows 29/30 unchanged, every other
  floor at base (rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec113 8/8, rec116 8/8, rec121 8/8, rec140 12/12, rec141 14/14).
- Final gate PASS on the final tree (build-host + build-mac + smoke-mac); daily `:8000` restored
  answering (`back online.`), Mistral `:8020` untouched, shared `~/ai/src/radiance-mac` untouched;
  fork branch pushed; no merge until review verdict.

## Files

Bounded to: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `tools/bench183.mm`,
`tasks/183-mac-indexer-nax-gather.md`, `docs/reports/183-indexer-nax-wide-gather.md`, `MEMORY.md`.
Anything else needs a parent note. No deploy-config change.
