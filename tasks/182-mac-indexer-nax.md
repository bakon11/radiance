# 182 — Mac full-scan `index_score` on wide BF16 NAX (32x32x128)

**Status:** done — wide BF16 NAX full-scan kernel + host gate + row bench (3.68x @130k, exact within 1e-3, top-512 sets equal) + paired quiet A/B (-13.59% 130k, -3.41% 64k) + kbench floors + final gate PASS `6adf483e57713da0` on `1caabe75` (baseline PASS `8d077ea4c744f689`). No merge.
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

## Result

Done (no merge; fork branch pushed). Code commits `8d20524a` (kernel + host gate + bench182),
`1caabe75` (bench top-512 set diff); report `docs/reports/182-indexer-nax-wide.md`.

- **Kernel/host:** `ds_index_score_nax_wide` in `libr4d/r4d_ds41_attn.metal` (256 threads =
  8 simdgroups x3 rows = 24 rows/TG; kf8 144 B keys decoded e4m3*ue8m0 and staged as threadgroup
  bf16, double-buffered; 32x32x128 `matmul2d` descriptor + `execution_simdgroup`; per-head bf16
  fold `wh = round_bf16(bf(w)*wscale)`, relu, xor2/4/16 reduce, final `round_bf16`; all columns
  written, `-INFINITY` beyond seen/invalid/C). `libr4d/r4d_ds41_attn_metal.mm`: optional MSL 4
  pipe `P_SCORE_NAX` (`index_score_nax`) loaded after core set; env `RADIANCE_INDEX_SCORE_NAX`
  default on (`=0` rollback, read once); `RADIANCE_INDEX_SCORE_Q4=0` kept; gate only for
  `nax_on && q4_on && block==0 && kf8 && H==32 && S==1 && M>=128 && Mv==M && C>=32768`; dispatch
  grid `(ceil(C/128), ceil(M/24))` threads 256, `args.parts = it_n = 4`; gather `block=8`, small M,
  generic and non-S==1 paths unchanged.
- **Row bench `tools/bench182.mm`** (Mac, 9-rep median, it_n=4): 130 099 ratio 1 q4 14.127 →
  wide **3.840 ms (3.68x; target <=7.8 ms MET)**; ratio 2 7.713 → 2.204 ms (3.50x); 64 150 ratio 1
  7.086 → 1.976 ms (3.59x); ratio 2 3.948 → 1.183 ms (3.34x). Exactness all 4 cases: max|Δ|
  3.8147e-06 (1 bf16 ulp), maxrel 3.81e-06 vs 1e-3 bound, 0 violated cells, unequal cells
  190/83/415/193 (≤0.0013 %), finite counts equal `M*C`, no NaN/Inf, top-512 sorted-set diff 0
  (positional reorder only; 14/8/27/14 positions), `bad_cases=0`.
- **Paired quiet engine A/B** (same slice binary `~/m182/src_slice/build/bin/radiance`, config
  `~/m182/ab182_q4.yaml` = mac-daily.yaml with port 8021 + slice radiance-home, default spec ON,
  max_tokens 4 temp 0, fresh `cache_n=0` prompts; daily :8000 stopped ~8 min, Mistral :8020 left):
  130k prompt_tokens 130 099: q4 **43 594.5** → wide **37 669.0 ms (-13.59 %, target -3 % MET)**,
  same content md5 `b4892c85…`; 64k prompt_tokens 64 083: q4 **21 909.8** → wide **21 162.1 ms
  (-3.41 %, target -2 % MET)**; 64k content drifts per spec-ON boot (q4 `Here are 3` md5
  `cc6c3a48…` 4 tok `[9544,477,223,21]`; wide `Here is a continuation` md5 `757acf6a…` 4 tok
  `[9544,344,260,47514]`; **3 of 4 tokens changed**).
- **kbench final build:** rec145_index_gather **80/80 exact 0.000e+00**; rec74 `--op index`
  **10/10 exact 0.000e+00** (default and `NAX=0`, small M stays q4); rec74 all-rows 30 checked
  29 passed 1 failed (pre-existing `mhc_mix hc=8`, worst 9.284e-08); all floors at base
  (rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144, rec93b_prefill 16/16,
  rec97_nax_i8 4/4, rec113 8/8, rec116 8/8, rec121 8/8, rec140 12/12, rec141 14/14;
  rec93b/rec97 printed no ratchet files in snapshot).
- **Gates:** baseline first run fail `7d235e5801089f47` on known load-flaky
  `tokenizer_perf_test` (`pathological_inputs_stay_linear` whitespace 10.21 > 9.0; solo PASS
  5.21); baseline clean rerun **PASS `8d077ea4c744f689`**; final gate **PASS `6adf483e57713da0`**
  on `1caabe75` (39 033 ms; build-host + build-mac + smoke-mac). Daily `:8000` restored pid 44653
  (`back online.`), Mistral `:8020` pid 30282 untouched, slice 8021 dead, shared
  `~/ai/src/radiance-mac` tree untouched.
- **Caveats:** wide kernel is not exercised by kbench fixtures (all M <= 65 < gate 128); its oracle
  is bench182 vs shipped q4 + engine A/B. Exactness is near-bit-exact (0.0012 % cells differ by
  1 bf16 ulp; bench score magnitudes tiny so maxrel uses max(1,|score|)); real large-score keys
  could see 1-ulp relative >1e-3 on rare cells. A/B is one boot pair per arm (warm cache bias
  possible on second arm); no deterministic spec-OFF arm was run; 130k md5 identical and top-512
  sets equal.
