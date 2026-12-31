# 183 — Mac `index_score` candidate-block gather on wide BF16 NAX

**Status:** done — row bench MET (2.08–2.31× vs 145 q4 gather; exact within 1e-3; top-512 sets equal); paired quiet A/B MISS (130k −1.52% vs −3% bar; 64k −1.18% vs −2% bar); gate PASS `a4fe2bef7ced6033` on `bb9e38d3`; no merge · **Size:** L · **Base:** `night/182-mac-indexer-nax` @ `cb2660c4` · **Branch:** `night/183-mac-indexer-nax-gather` · **Date:** 2026-12-31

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

## Result

- Code: `bb9e38d3` — `ds_index_score_nax_gather_wide` (+238 kernel lines) + host `P_SCORE_NAX_GATHER`
  gate/env rollback (+31) + `tools/bench183.mm` (+158). Baseline gate **PASS `0d12524f968a73c9`**
  (`6af96f34`); code gate **PASS `a4fe2bef7ced6033`** on `bb9e38d3`; docs follow-up after.
- Row bench M=256 quiet: 64k r1 **2.31×** (2.020→0.874 ms), r2 **2.11×** (2.161→1.026); 130k r1
  **2.20×** (2.070→0.939), r2 **2.08×** (2.184→1.049). maxabs ≤1.907e-6, maxrel ≤1.91e-6, viol 0,
  unkept_bad 0, finite equal, naninf 0, top-512 setdiff 0, bad_cases=0. Row acceptance MET.
- E2E paired quiet A/B (`~/m183/ab183_q4_quiet.out` / `ab183_wide_quiet.out`): 130k 37 466.4→
  36 898.7 ms (**−1.52%**, bar −3% **MISS**; md5 `b4892c85…` same); 64k 18 699.5→18 478.3 ms
  (**−1.18%**, bar −2% **MISS**; spec-ON drift q4 `Here's a continuation` md5 `67facdbc…` vs wide
  `Here are 3` md5 `cc6c3a48…`). 130k block8 family profile = 1 048.5 ms over 788 calls (~2.8% of
  prompt), so ~0.57 s max saving, matching measured 0.568 s. Localai MLX benchmark ran concurrently
  (~90% CPU) during A/B; both arms share it.
- Floors: rec145 **80/80 exact 0.0**, rec74 --op index **10/10 exact 0.0** default/NAX=0/NAX_GATHER=0,
  rec74 all-rows 29/30 pre-existing, all other floors base-equal.
- Daily `:8000` restored pid 5441 (`back online.`), Mistral `:8020` down at end (not touched),
  shared tree untouched; boot wrapper `tf-dash-proxy.py` now waits when :8000 held; fork push done;
  no merge. Artifacts `~/m183/`.
