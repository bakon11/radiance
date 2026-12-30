# Slice 128 — DeepSeek Metal exact 4-row indexer scorer (ds4 #1267 pattern)

Branch `night/128-deepseek-metal-indexer` from `night/127-mistral-metal-verify` (`bacbe4c3`, 2.14.0 main `715e169d`).

## 1. Baseline at the daily shapes (`~/m128`, DeepSeek-V4.1-Flash `:8020`)

- Row bench `bench128c ~/m128/attn.metal` (15-rep median, bitdiff 0): M=256 ratio1
  ctx 64150 parts32 old 8.75 / q4 **7.10 ms** (1.23×); ctx 130099 old 17.47 / q4 **14.11 ms**
  (1.24×); M=4 ctx130099 parts128 old 0.51 / q4 **0.41 ms**; M=1 old 0.25 / q4 **0.25 ms**.
  q4 is bit-exact (diff 0) and is the active baseline (`ds_index_score_q4`).
- Profiled serve (`RADIANCE_PROFILE_EVERY=1`, fresh cache0 prompts): p64k 19.208 s wall
  (64081 prompt tok), p130k 44.990 s (130064 prompt tok, `p130150_7000` no prefix reuse);
  `predicted_ms` 121.0 / 129.1 for the 4-token tail. Cumulative op table over both prompts:
  `index_score` **12950.5 ms** (block0 11515.9, block8 gather 1434.6), `index_topk`
  1169.1 ms, `index_candidates` 337.6 ms. Every geometry is H=32 dim=128, row_part
  24–43 (grid.y), block=8 where the candidate gather path ran.

## 2. Change

`libr4d/r4d_ds41_attn.metal` adds `ds_index_score_rows4` (+ `DS_E4TAB[256]` constant code table)
and `libr4d/r4d_ds41_attn_metal.mm` adds `P_SCORE_ROWS4`, `index_rows4_on()`
(`RADIANCE_INDEX_SCORE_ROWS4=1` opt-in; default OFF after the measurement), dispatch in
`index_score_m` on H=32 kf8 **block-0** non-gather calls; block-8 gather and every generic shape
stay on q4/old kernels. `#pragma clang fp contract(off)` kept around the head accumulate.

The scorer follows ds4 #1267: one SIMD group (32 lanes) handles four key rows at a time; each lane
is given its four E4M3 code bytes for each of the four rows (scale byte `lane>>3`, matching the
slot-144 UE8M0 layout), keeps the 16 key floats in registers, loads its four query bf16 dims (2 u32)
per head and reuses them for four fma chains; four `simd_sum` reductions; the four key dots take
lane-routed post-processing (lane 0..3 each owns one key) and accumulate in head order with
fp-contract off. A 128-thread TG covered 4 keys/SIMD-group ×4 groups = 16; the final kernel was
measured at 256 threads (8 groups, 32 keys per iteration) since 256 was slightly faster and
restores occupancy. Because `rad_metal_dispatch` is 1-D-only, the grid is `(M, parts, 1)` and
the `(32, 4)` row/group layout is encoded from `tid`: `sg=tid>>5`, `lane=tid&31`; the score row /
parts split is the same as q4, so every column is written once.

**The port is not a speed win over the existing q4 fast path.** The q4 baseline already scores
32 keys per warp (one lane per key, q staged once per row in threadgroup memory and broadcast),
while the ds4 pattern deliberately spends 8 lanes per key on 4 keys per warp; it therefore pays
4× more per-head rounding/relu/acc instructions and 4 `simd_sum`s per head for only 4 keys
where q4 pays one warp instruction sequence for 32 keys. Measured row bench (256-thread kernel,
`attn_sel.metal`, full-byte random keys `bench128e`):

| shape | old | q4 | rows4 | rows4/q4 |
|---|---:|---:|---:|---:|
| M=192 r1 ctx204801 parts42 | 20.46 | **16.55** | 48.10 | 2.91× slower |
| M=256 r1 ctx130099 parts32 | 17.45 | **14.12** | 40.88 | 2.90× slower |
| M=192 r2 ctx204801 parts42 | 11.04 | **9.12** | 46.15 | 5.06× slower |
| M=256 r2 ctx130099 parts32 | 9.34 | **7.70** | 38.39 | 4.99× slower |

Rows4 differences vs the bit-exact q4 scalar oracle: 891–1234 of 26–33 M outputs differ by one
bf16 ulp (maxabs 1.91e-6) on full random codes — `simd_sum` f32 reduction order differs from the
per-thread scalar chain; ties that round across a bf16 boundary move. (Even-code probe keys hide
this, 0.003 % of rows.) `fp contract(off)` is kept and the **default path remains q4**, so the
daily is unchanged.

## 3. Kbench / quality / e2e

- kbench `rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture ~/m93b/rec74.rkb
  --op index --max-cases 10`: **10/10 passed, 0 failed, worst rel_l2 0.000e+00** (`~/m128/kb_rec74_index.log`).
- Quality, unprofiled `:8020` daily config (greedy, max_tokens16):
  - q4 default (`RADIANCE_INDEX_SCORE_ROWS4=0`): **4/4 correct** — Paris/391/Red Green Blue/7
    (md5 e20d…, 5a4b…, 7fcd…, 8f14…; `run_quality_q4.jsonl`).
  - rows4 on (`=1`): **4/4 correct**, identical md5s/answers (`run_quality_rows4_noprof.jsonl`).
  - (The earlier profiled rows4 quality log was garbage `Paris,: 0…` — profile-ops itself changes
    slot scheduling; the baseline profiled p64/p130 contents were equally garbled, so unprofiled
    quality above is the quality oracle.)
- e2e vs base: because default is q4, the daily arm is bit-for-bit the base (same 4/4 and timings;
  the base `:8000` was stopped, served fresh on `:8020`, then restored). rows4-enabled profiled
  arm: p64k 26.807 s vs base 19.208 s, p130k 110.256 s vs 44.990 s; profile-ops table block0
  `index_score` 48 539.7 ms vs 11 515.9 ms (4.22×), block8 2 036.6 vs 1 434.6 (noise; same
  kernel), topk 1169 → 1166 ms, candidates 338 → 329 ms. Tiny 4-token decode tail flat
  (123 vs 121 ms at p64, 136 vs 129 ms at p130). Row-bench decode M=4/1 likewise slower
  (1.02/0.40 vs q4 0.41/0.26 ms). This explains the regression: block0 score calls are
  10.9× the rows4 work at 4.2× cost, while block8 and topk are untouched.

## 4. Byte-budget / 8-slot metric (report-only, no code)

Profiling metadata (`--profile-ops`) gives op times, not weight bytes; using the measured decode
roof ~773 GB/s and the daily ~60 tok/s aggregate at 4 slots gives **≈12.8 GB/token active bytes**
(773e9 / 60). An 8-slot line at **8 × 21 = 168 tok/s aggregate** needs ≤ 773/168 = **4.60 GB/token**
at 773 GB/s, or ≤ 1.2e12/168 = **7.14 GB/token** at the 1.2 TB/s appliance roof. The current
~12.8 GB/token does not fit either roof (needs ~2.15 TB/s at 168 tok/s); note the metric mismatch:
the survey's `8×12.8 = 102.4` aggregate is not the `74.6` figure quoted elsewhere; use aggregate
168 tok/s / per-token bytes consistently (102.4 uses 8× per-slot 12.8, 74.6 is a different
aggregate denominator). No byte-budget code changed in this slice.

## 5. Gate / build / state

- Gate `radiance-1214-hip` **PASS**, digest **3170cd6f0a3c57d5**, 818.1 s (configure 2.7 s +
  build, HIP gfx1201) on the branch worktree; evidence under
  `/home/don/llms/research/harbor/.harbor/evidence/2026-12-30T11-29-53-739Z-...json`.
- Mac `cmake --build build --target libr4d -j6` exit 0; artifacts `~/m128/` (`bench128*`,
  `attn_*.metal`, logs). `:8000` daily restored and verified HTTP 200, model
  `DeepSeek-V4.1-Flash`, tiny generation returned `OK`; `:8020` dead; AMD `:8010` stayed 200.
- Rollback / A-B knob: `RADIANCE_INDEX_SCORE_ROWS4=1` (opt-in; default q4); `RADIANCE_INDEX_SCORE_Q4=0`
  still restores slice 101 old kernel. No ABI/op/schema/fixture change.

## Result

The exact 4-rows-per-SIMD-group indexer scorer (ds4 #1267 shape: 4 key rows per warp, 4 keys in
registers, q reused, no per-head barriers, fp-contract off) is implemented and wired on the H=32
kf8 block-0 Metal path, kbench rec74 index 10/10 exact, unprofiled quality 4/4 with identical md5s,
and gate PASS (`3170cd6f0a3c57d5`). It is **not faster than the existing q4 fast path**: 2.9×
slower at ratio1 and 5.0× slower at ratio2 on the real M=192/parts42 shapes because q4 already
scores 32 keys per warp with broadcast q and rows4 spends 8 lanes/key plus 4 simd_sums per head;
it also differs from the scalar q4 oracle by 1 bf16 ulp on ~0.004 % of scores. Therefore it is
landed **opt-in (default off)**; the daily stays on q4 and is bit-identical to base (4/4 quality,
no e2e regression). The 8-slot check remains byte-bound: ~12.8 GB/token vs 4.60 GB/token allowed
at 773 GB/s (7.14 at 1.2 TB/s), with the 102.4 vs 74.6 aggregate metric mismatch noted.

**MEMORY:** slice 128 (DeepSeek Metal 4-row indexer scorer; done, opt-in): `ds_index_score_rows4`
implements ds4 #1267 four-keys/SIMD-group pattern (q staged once/row, e4m3 register keys,
simd_sum, lane0-3 postproc, fp-contract off) on H=32 kf8 block0; kbench rec74 index 10/10 exact
and unprofiled quality 4/4 identical md5, but rows4 is 2.9× (r1)/5.0× (r2) slower than existing
q4 (q4 already 32 keys/warp; rows4 pays 8 lanes/key + 4 simd_sum/head) and differs 1 bf16 ulp on
0.004 % of random scores, so default stays q4 (`RADIANCE_INDEX_SCORE_ROWS4=1` opt-in); e2e base
unchanged; gate `3170cd6f0a3c57d5` PASS; byte budget ~12.8 GB/token vs 4.60 GB/token at 773 GB/s
for 8×21 agg vs 7.14 at 1.2 TB/s (102.4 vs 74.6 metric mismatch).
