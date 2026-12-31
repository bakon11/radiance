# 182 — Mac full-scan `index_score` on wide BF16 NAX (32x32x128)

**Status:** done (no merge; review pending) · **Base:** mac/metal @ `0538c750` ·
**Branch:** `night/182-mac-indexer-nax` ·
**Code commits:** `8d20524a` (kernel + host gate + bench), `1caabe75` (bench top-512 set diff) ·
**Gates:** baseline **8d077ea4c744f689 PASS** (second run; first `7d235e5801089f47` failed on the
known load-flaky `tokenizer_perf_test`, see below); final **6adf483e57713da0 PASS** on
`1caabe75` (docs commit is this report + task Result + MEMORY line).

**Headline:** wide BF16 NAX full-scan kernel `ds_index_score_nax_wide` lands behind
`RADIANCE_INDEX_SCORE_NAX` (default on, `=0` rollback) for `H=32, kf8, Dm=128, block=0, S=1,
Mv==M, M>=128, C>=32768`; gather (`block=8`) stays q4. Row bench M=256, 9-rep median, ctx 130 099
ratio 1 **q4 14.127 → wide 3.840 ms (3.68x, target <=7.8 ms MET)**, ratio 2 7.713 → 2.204 ms
(3.50x); ctx 64 150 ratio 1 7.086 → 1.976 ms (3.59x), ratio 2 3.948 → 1.183 ms (3.34x).
Exactness: max |Δ| **3.8147e-06** (1 bf16 ulp), max rel 3.81e-06 (bound 1e-3), 0 violated cells,
top-512 index **sets equal** (sorted-set symmetric diff 0 on all 4 cases), finite counts equal, no
NaN/Inf. Paired quiet engine A/B (same slice binary/config, fresh `cache_n=0` prompts, port 8021,
daily `:8000` stopped, Mistral `:8020` left): 130k prompt_ms **43 594.5 → 37 669.0 ms
(-13.59 %, target -3 % MET)**, 64k **21 909.8 → 21 162.1 ms (-3.41 %, target -2 % MET)**;
130k content md5 identical both arms, 64k spec-ON boot drift recorded (4 tokens each, 3 of 4 token
ids changed). kbench final build: rec145_index_gather **80/80 exact 0.000e+00**, rec74 --op index
**10/10 exact 0.000e+00** (default and `NAX=0`), pre-existing floors unchanged; final gate
build-host + build-mac + smoke-mac PASS; daily `:8000` restored (pid 44653, `back online.`),
Mistral `:8020` pid 30282 untouched, shared `~/ai/src/radiance-mac` tree untouched.

## 1. What landed

`libr4d/r4d_ds41_attn.metal` (inside `namespace ds_nax` + one global entry):

- `nax_stage_keys`: each of 256 threads decodes 16 dims of one of 32 keys (`k_local = tid>>3`,
  `c_sub = tid&7`): kf8 entry `144 B = 128 E4M3 codes + 4 UE8M0 scale bytes`; scale byte index
  `c_sub>>1` covers 32 dims; `e4a(code) * ds_ue8m0(scale)` stored as bf16 (exact: E4M3 has 3
  mantissa bits, scale power-of-two). Validity uses `col = (kn*ratio)/cbs`, `blk = bt[col*btc]`,
  `off = (blk*cbs + (kn*ratio)%cbs)*slot`; invalid / `kn >= C` keys stage zeros and `kvalid=0`.
  Staging is double-buffered `threadgroup bfloat kt[2][32*128]` (16 KB) + `uchar kvalid[2][32]`.
- `[[kernel]] ds_index_score_nax_wide`: 256 threads = 8 simdgroups, `R_PER_SG=3`, `RB=24` rows a
  threadgroup; `l0 = tg.y*24`, `tile0 = tg.x*(a->parts*32)`; `a->parts = 4` (it_n) from host.
  `matmul2d_descriptor(32, 32, 128, false, true, false, multiply)` (`execution_simdgroup`, K=128
  unrolled), q row slice `extents(128,32) strides{1,128}`, kt slice `extents(128,32) strides{1,128}`.
  Head fold matches q4 order: each of 4 head dots `d0..d3` bf16-rounded (`ds_round_bf16`), ReLU,
  multiply `wh = ds_round_bf16(ds_bf(wrow[h*wc]) * wscale)` bf16-rounded, sum in lane then
  `simd_shuffle_xor` 2/4/16, final `ds_round_bf16`. `fm==0` lanes write scalar
  `srow[n*scs]`; `-INFINITY` for `n >= seen`, invalid key, or beyond C. Every row `< M` writes all
  its group columns (early `tile0 >= max_seen` fill + per-tile `n0 >= seen` fill up to
  `min(C, tile0+it_n*32)`); partial last tile/rows skipped cleanly.
- `simdgroup_index_in_threadgroup` / `thread_index_in_simdgroup` passed as `uint` kernel params
  (`ushort` lane param rejected by Metal parser); threadgroup arrays declared in the kernel itself
  (Metal forbids threadgroup declarations in non-qualified helpers).

`libr4d/r4d_ds41_attn_metal.mm`:

- `P_SCORE_NAX` ("index_score_nax") optional MSL 4 pipe loaded after the core set (skipped in core
  loop; `metal_pipe` returns `g_pipe_score_nax`; missing symbol → nil, graceful fallback).
- `index_score_nax_on()` reads `RADIANCE_INDEX_SCORE_NAX` once (default on; `=0` rolls back);
  `index_score_q4_on()` unchanged (`RADIANCE_INDEX_SCORE_Q4=0` old scalar `P_SCORE`).
- `index_score_m` dispatch: gate only when `nax_on && q4_on && block == 0 && kf8 && H == 32 &&
  S == 1 && M >= 128 && Mv == M && sc->shape[1] >= 32768 && metal_pipe(P_SCORE_NAX)`; sets
  `args.parts = it_n = 4`, grid `(ceil(C/128), ceil(M/24), 1)`, threads 256. Otherwise existing
  q4 / scalar mrun path.

`tools/bench182.mm`: standalone Metal row bench (q4 full scan grid `(M, 32)` vs wide grid
`(ceil(C/(it_n*32)), ceil(M/24))`, 256 threads), synthetic kf8 fixture matching bench145's stream
(keys `(sd>>16)&0x7e`, weights `0x3c00+...`, `wscale=1/64`, `bt[i]=i`, `pos=ratio*C-1`); needs only
`xcrun clang++ -O2 -std=c++17 -framework Metal -framework Foundation tools/bench182.mm -o bench182`
on Mac, compiles `.metal` at runtime (`MTLLanguageVersion 4<<16`). `it_n` arg default 4; outputs
per-case medians and exactness (maxabs, maxrel to max(1,|q4|), violated 1e-3 cells, unequal cells,
finite counts, top-512 positional diff / sorted-set symmetric diff / rows-diff).

## 2. Row bench (Mac, 9-rep median, it_n=4, quiet GPU; final kernel)

| ctx | ratio | C | q4 ms | wide ms | speed |
|---|---:|---:|---:|---:|---:|
| 64 150 | 1 | 64 150 | 7.086 | 1.976 | 3.59x |
| 64 150 | 2 | 32 075 | 3.948 | 1.183 | 3.34x |
| 130 099 | 1 | 130 099 | 14.127 | 3.840 | **3.68x** |
| 130 099 | 2 | 65 049 | 7.713 | 2.204 | 3.50x |

All 4 cases: `maxabs=3.8147e-06`, `maxrel=3.81e-06`, `viol=0`, `bad_cases=0`;
unequal cells (bitwise) 190 / 83 / 415 / 193 out of 16 422 400 / 8 211 200 / 33 305 344 /
16 652 544 (≤0.0013 % of cells, each 1 bf16 ulp); finite counts equal `M*C` both arms (no
NaN/Inf); top-512 positional diff 14 / 8 / 27 / 14, **sorted-set diff 0** all cases, rows-diff
1 / 1 / 2 / 1 (same 512-index set; a few near-equal scores reordered inside the set).
`it_n` sweep at 130 099 ratio 1 (5 reps): 2 → 3.940 ms, 4 → 3.840 ms, 8 → 3.870 ms,
16 → 3.966 ms; 4 fixed const. A later rerun under live daily load returned q4 17.222 / wide
5.282 ms (3.26x) at 130 099 ratio 1, still >1.5x — GPU contention matters; quote the quiet run.

Honest limits: bench score magnitudes are small (kf8 scale bytes random like bench145), so
`maxrel` vs `max(1,|score|)` is 3.81e-06; absolute delta is 1 bf16 ulp. On real model keys with
large scores, a 0.0012 % differing-cell rate at 1 ulp could exceed 1e-3 relative on those cells;
bit-exactness is near-exact, not guaranteed identical. Top-512 sets are equal on bench data; ties
at the cutoff in other data could still reorder.

## 3. Paired quiet engine A/B

Same slice binary `~/m182/src_slice/build/bin/radiance` built from this tree (mac-build.sh
`MAC_SRC=m182/src_slice`), config `~/m182/ab182_q4.yaml` = `deploy/mac/mac-daily.yaml` with
`port: 8021` and `radiance-home: /Users/hlabs1/m182/src_slice/build/radiance_home`; default spec
ON; max_tokens 4, temperature 0. Arm q4 = `RADIANCE_INDEX_SCORE_NAX=0`; wide arm = default
(`=1`). Fresh server boot per arm; fresh prompts (`cache_n=0` both; 64k prompt
`p64150_15000` rotated off 15000 so its prefix is disjoint from `p130150_0`, avoiding the prefix
cache hit 145 noted). Daily `:8000` stopped for the window, Mistral `:8020` left running.

| prompt | prompt_tokens | arm | cache_n | prompt_ms | wall_s | content (len) | md5 | tokens |
|---|---:|---|---:|---:|---:|---|---|---|
| 64k | 64 083 | q4 | 0 | 21 909.8 | 22.05 | `Here are 3` (10) | `cc6c3a485fa86b62502238edffc13963` | `[9544, 477, 223, 21]` |
| 64k | 64 083 | wide | 0 | **21 162.1** | 21.26 | `Here is a continuation` (22) | `757acf6a6c24448cfc3037589952e11d` | `[9544, 344, 260, 47514]` |
| 130k | 130 099 | q4 | 0 | 43 594.5 | 43.73 | `Here are the remaining` (22) | `b4892c858d370a8376d9c5674ed8e573` | same |
| 130k | 130 099 | wide | 0 | **37 669.0** | 37.80 | `Here are the remaining` (22) | `b4892c858d370a8376d9c5674ed8e573` | same |

- **64k delta: -3.41 %** (target <= -2 % MET); predicted_n 4 both. Spec-ON boot drift (as 145):
  contents differ; `/tokenize` on the daily `:8000` gives 4 tokens each, shared first token 9544,
  **3 of 4 tokens changed** (positions 2–4). 130k md5 identical both arms; predicted_n 4 / 4.
- **130k delta: -13.59 %** (target <= -3 % MET).
- prompt_ms is `timings.prompt_ms`; `ttft_ms`/`total_ms` included the 4-token decode. q4 43.6 s
  vs 145's 65.3 s is the base's later prefill config (178 chunk 12288 + span 2), not a slice
  effect; compare same-window arms only. Single pair of boots per arm (warm page cache on second
  arm possible; effect size >> noise for 130k, 64k gain ~0.75 s). No deterministic spec-OFF arm
  was run (time); 130k md5 identical and row-bench zero drift support the gain.
- Daily window: stopped ~01:43 CST, restore ~01:51 CST (~8 min); launchd auto-restarted daily
  after proxy renamed back, new pid 44653 on `:8000`, smoke answered `back online.`; Mistral
  pid 30282 `:8020` never touched; 8021 slice arm killed and free.

## 4. kbench floors on final build (Mac `~/m182/src_slice`, after final gate build)

- `rec145_index_gather.rkb --all-rows --coverage data/kbench_rows`: **80 checked, 80 passed,
  0 failed, worst rel_l2 = 0.000e+00** (libref 1024-position + full-norm reference; 40 cases).
- `rec74.rkb --op index`: **10 checked, 10 passed, 0 failed, worst rel_l2 = 0.000e+00** both
  default and `RADIANCE_INDEX_SCORE_NAX=0` (small-M stays q4; gate M>=128).
- `rec74.rkb --all-rows`: 30 checked, 29 passed, 1 failed, worst rel_l2 = 9.284e-08 — the
  pre-existing `mhc_mix hc=8` exact-fail (rel 1.055e-08), not this slice.
- Same-as-base floors: rows_ggml 22/22 (1.824e-06); rec78 40/40 (4.418e-05, 40 capped);
  rec91c_attn_m3 56/56 (1.404e-04); rec91c_attn 144/144 (4.236e-04); rec93b_prefill 16/16
  (1.886e-02); rec97_nax_i8 4/4 (1.886e-02); rec113_dec256 8/8 (1.652e-05); rec116_slots 8/8
  (7.785e-05); rec121_attn_dec 8/8 (5.307e-05); rec140_attn_dec 12/12 (5.307e-05);
  rec141_fuse 14/14 (1.952e-04). `rec93b_prefill` / `rec97_nax_i8` printed "no ratchet"
  (coverage ratchet files absent from this snapshot; same outputs as 145's floor list).
- Note: no kbench fixture exercises the wide kernel (all are M ≤ 65 < gate 128); libref parity
  for wide is only implied by the row-bench q4 comparison + kbench q4/gather parity.

## 5. Gates and state

- Baseline gate first run (`harbor-182-base.json`): **fail 7d235e5801089f47**, build-host exit 8,
  1/203 failed `tokenizer_perf_test` — `pathological_inputs_stay_linear` whitespace 125KB→500KB
  ratio 10.21 > bound 9.0 under parallel ctest + host load. Solo rerun:
  `./rad_suite_tokref -perf_ --suite tokenizer_perf_test` PASS, whitespace 5.21. Known flake
  (122/163/MEMORY); tests not edited.
- Baseline gate clean rerun (`harbor-182-base2.json`): **pass 8d077ea4c744f689** (195 839 ms),
  build-host + build-mac + smoke-mac pass; built the isolated base snapshot
  `~/ai/src/radiance-mac-182-base` (unused for the A/B arms because same-binary env pairing was
  cleaner; remains intact).
- Final gate (`harbor-182-final.json`): **pass 6adf483e57713da0** (39 033 ms) on `1caabe75`,
  build-host (ctest all pass, 2 skipped same as base) + build-mac + smoke-mac
  (`radiance-on-mac-ok`). Docs (this report, task Result, MEMORY line) are committed after the
  gate; their content is non-build.
- Mac isolation: every slice build used `MAC_SRC=m182/src_slice`; shared
  `~/ai/src/radiance-mac` tree and daily binary untouched; Mistral `:8020` untouched; AMD box
  never touched; `~/m182/src_slice` has final source; `~/m182/bench182` compiled; `~/m182/ab182_q4.yaml`,
  `~/m182/ab182_q4.log`, `~/m182/ab182_wide.log`, `~/m182/ab182_q4.out`, `~/m182/ab182_wide.out`,
  `~/m182/run182.py`, `~/m182/kbfloors.sh`, `~/m182/prompts` left for replay.

## 6. Rollback / caveats

- Rollback: `RADIANCE_INDEX_SCORE_NAX=0` returns q4; `RADIANCE_INDEX_SCORE_Q4=0` returns the old
  scalar `P_SCORE` kernel (with NAX default on, wide gate still requires q4_on, so Q4=0 alone
  disables wide too → old kernel). No config/deploy change; no merge until review verdict.
- Host gate excludes gather (`block=8`), small M, non-S==1, generic paths — all unchanged.
- The wide kernel is not exercised by any kbench fixture; its correctness oracle is bench182 vs
  the shipped q4 kernel (near-exact, top-512 sets equal) and the paired 130k/64k engine A/B.
- `it_n=4` is a compile-time host const passed via `args.parts`; no tuning knob/env.
- 64k spec-ON greedy content drifts per boot (q4 `Here are 3` vs wide `Here is a continuation`,
  both 4 tokens, 3 changed tokens); before promoting, a deterministic spec-OFF pair if required
  can confirm md5 parity; 130k md5 was already identical.
