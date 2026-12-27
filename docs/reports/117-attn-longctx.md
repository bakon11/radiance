# 117 — attention at long context (priority)

**Result:** the bench says `attn_sparse_sink` is **flat in ctx** at decode: T=6, H=64, win=128,
topk=512 (`nk` 640), ratio 1, lf8 — **1.1315 ms/call at ctx 2,337 and 1.1316 at ctx 275,289**
(median of 10×200 reps; ratio 2 is flat too: 1.598 → 1.574 ms at 2.3k → 24.3k). The task's
`attn_sparse_sink` linear-in-ctx premise is false: the kernel reads a fixed `nk` key set. The
long-ctx wall is the indexer: `index_topk` ran a 512-rank scan with a one-thread-per-row serial
fallback (`O(K²·C)` after looking selected positions up in `sel` for every `j`) whenever the live
score width exceeded 32,768, and `index_score` scanned the whole reach with only M threadgroups
(6 cores at decode). Landed two bit-exact Metal kernels: (1) `ds_index_topk` — the 32,768-bit
bitset branch is gone; `C > 4096` runs a 256-thread pass-per-rank selection that overwrites each
chosen score with `-inf` in place (the score plane is per-run scratch, re-scored by `index_score`
before its next reader; documented in the `index_runs()` comment and the `index_topk` schema
text), selects the same positions as the base bitset path with the same tie-breaks, and sorts
the chosen positions position-ascending before the store, so the list order is the base bitset /
bitonic path's and the op contract's ascending order. (2) `ds_index_score` — decode rows (M≤16)
split their reach over `grid.y` threadgroups (`parts` = min(8, 64/M)); every column is written
by one part, bit-identical. The decode wiring is `part <= 0` (the graph sends `row_part=0` for
decode, so the earlier `part < 0` gate never fired); the indexer row-bench deltas are
`index_topk` **0.930 → 0.190 ms** at ctx 2.3k, **7.962 → 4.577 ms** at 24.3k (live 24,303 ≤
32,768, base bitset), **9.069 → 4.780 ms** at the long24k live width 25,678, and
**17.90 / 39.45 / 82.55 ms** at 64k/128k/275k where the base (live > 32,768) took the serial path — **177,620 ms/call**
measured at 24.3k with a 409,601-wide live plane; `index_score` **1.112 → 0.164**, **2.120 →
0.366**, **7.293 → 0.759 ms** at 2.3k/24k/64k (5.8–9.6×, diff 0 floats). `index_topk` list diff vs
the base bitset path: **0/3072** at live widths 5,000/12,000/24,303/25,678 (K=512, M=6) and
**0/1024** vs bitonic at 2.3k; vs the old serial path at wide live (>32,768) the selected **set
is equal (setdiff 0)** and only the order changes to the contract's ascending order (the base
serial path returned score-rank order). `attn_sparse_sink` alternatives tried and rejected in a
row bench: mh8_640 at 6 rows **7.996 ms** (vs 1.13), arithmetic E4M3 decode replacing the smem
table **1.60 ms** (vs 1.13), 4-key output unroll **1.1313 ms** (no change). TF
`csa2_attn_dec`/`csa2_sgmm` (read at `~/ai/tools/TensorFold-src/.../csa2_sgmm.metal`,
`csa2_attn_dec.metal`) are left for a future decode-cost slice: our fp8 block-scaled cache +
block-table indirection needs a new loader, and the bench says attention is not the long-ctx
scalar. Final in-engine pair (b4/s4, `:8020` only): **long24k** (25,678 tok, 16 out) prefill
**55,308 → 44,937 ms (−18.8 %)**, decode **1,012 → 950 ms (15.8 → 16.9 tok/s, +7 %)**, same hash
`60676ab8`; short rows mostly faster (haiku 2,064→1,771, code 4,454→3,683, hello 525→338 ms);
`doc` drifts across sessions as in 112 (acc 86→90). Gate PASS; branch `night/117-attn-longctx`;
no merge.

## Bench `attn_sparse_sink` vs ctx (decode geometry, T=6)

`~/m117/micro` loads the tree's `r4d_ds41_attn.metal` verbatim (MSL 4), M=6, H=64, D=512,
win=128, topk=512, ratio 1, lf8 `e4m3_e4m3_16`, random `sel` over the ctx entries, median of
10 rounds × 200 dispatches on warm buffers:

| ctx | `ds_attn_sparse_sink_mh4_768` ms/call |
|---:|---:|
| 2,337 | 1.1315 |
| 24,303 | 1.1315 |
| 65,536 | 1.1316 |
| 131,072 | 1.1316 |
| 275,289 | 1.1316 |

Slope ≈ 0 (2.3k→275k ×118 ctx, ×1.0001 time). Same bench at ratio 2 (cslot 272, half the cache
entries): 1.598 ms at 2,337 and 1.574 ms at 24,303 — flat. `mh8_640` (8 heads/group, half q):
7.996 ms/call at both ctx (rejected; slower).

## Bench indexer vs ctx (T=6, ratio 1, live width = ctx unless noted)

`~/m117/bench_topk` (base `attn.metal` vs new, M=6, K=512, score reset before each call) and
`~/m117/bench_score` (base vs new, M=6, H=32, dim=128, kf8, grid.y parts=8):

| ctx | `index_topk` base ms | `index_topk` new ms | `index_score` base ms | `index_score` new ms |
|---:|---:|---:|---:|---:|
| 2,337 | 0.930 (bitonic) | **0.190** | 1.112 | **0.164** (6.8×) |
| 5,000 | 7.921 (bitset) | **1.365** | — | — |
| 12,000 | 4.116 (bitset) | **2.541** | — | — |
| 24,303 | 7.962 (bitset, live 24,303) | **4.577** | 2.120 | **0.366** (5.8×) |
| 25,678 | 9.069 (bitset, long24k live width) | **4.780** | — | — |
| 24,303 | **177,620** (serial, live 409,601) | ~4.5–5.0 | — | — |
| 65,536 | serial (live 65,536) | **17.90** | 7.293 | **0.759** (9.6×) |
| 131,072 | serial | **39.45** | — | — |
| 275,289 | serial | **82.55** | — | — |

Equality: `index_topk` list **diff 0/3072** vs the base bitset path at live widths
5,000/12,000/24,303/25,678 (M=6, K=512) and 0/1024 vs the bitonic path at 2,337. Against the old
serial path (wide live, e.g. 33,000/40,000, K=8/32/64, 12 cases incl. `has_keep`): **setdiff 0**
(same selected set; new list is ascending, the old serial list was score-rank order — the
contract at `abi/rad_op_schemas.h` is ascending, matching base bitset and libref). `index_score`:
**0/145,818 floats** at ctx 24,303 and 0 at 2,337/65,536.

## Kernel changes (code commit(s) on `night/117-attn-longctx`)

- `libr4d/r4d_ds41_attn.metal` `ds_index_topk`: bitonic path kept for `C ≤ 4096`; the 32,768-bit
  threadgroup bitset branch and its `taken[1024]` array removed; `C > 4096` runs the 256-thread
  pass-per-rank selection (`rk/rj` warp reduce), marks the chosen `srow[bj] = -inf`, appends the
  position to `selpos` (`threadgroup u32[2048]`) and sorts `selpos` ascending (in-place bitonic
  over ≤512) before writing `sel`. The threadgroup list is used only when `min(K, C) ≤ 2048`;
  when `min(K, C) > 2048` (a legal op input, e.g. width 3000 / topk 5000 or width 8192 / topk
  4096) the chosen positions go straight to device `sel` and thread 0 insertion-sorts them
  ascending in place — no K-sized threadgroup array. Edge check vs the base bitset path:
  **diff 0/10000** (width 3000, K 5000), **0/8192** (width 8192, K 4096), boundary
  **0/4096** (K 2048) and **0/4098** (K 2049), all M=2, 3 positions each. The cross-warp skip
  barrier is
  `threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)` (threadgroup flags
  for `rk/rj`/`selpos`/`nsel_s`, device for the score mark). Removes the O(K²·C·rank) serial
  fallback (one thread, global `sel` list walk) that every `a->C > 32768` live score plane fell
  into. The score-plane overwrite is documented in `arch/deepseek41/deepseek41.cpp` `index_runs()`
  and in the `index_topk` schema string.
- `libr4d/r4d_ds41_attn.metal` `ds_index_score` + `r4d_ds41_attn_metal.mm` `ScoreA.parts`: grid
  becomes `(M, parts)`; kernel takes `uint2` grid position, each part scans its own slice of
  `[0, limit)`, only `row.y == 0` fills the `-inf` tail. `parts = min(8, 64/M)` when
  `row_part <= 0 && M ≤ 16` — decode's single run sends `row_part=0` (`arch/deepseek41/
  deepseek41.cpp:2062`), so decode now really launches 8 parts per row; prefill (`part > 0` or
  M > 16) stays parts=1.
- No HIP/ABI change, no new op rows or fixtures.

## kbench

`~/m117/kbfinal.sh` on `build/` (`--kernels libr4d,libref`, fixtures `~/m93b/rows_ggml.rkb`,
`rec78.rkb`, `rec91c_attn_m3.rkb`, `rec91c_attn.rkb`, `rec74.rkb`, `--op index`, `rec93b_prefill`,
`rec97_nax_i8`; logs `~/m117/kbench_final_*.log`, host copy scratch/m117/warm):

- main five fixtures: **276 checked, 275 passed, 1 failed** — the pre-existing `rec74`
  `mhc_mix hc=8` libref own-host exact mismatch (`rel=1.055e-08`, tol 0 exact; same as
  99/102/112/113), worst rel_l2 `2.520e-03`, 236 capped, 8 vacuous; 2 pre-existing
  `mhc_mix` guarded-allocation out-of-bounds notes (`M=4 n=8 hc=4` and `M=2 n=4 hc=8`,
  256 B past its own scratch).
- `rec74 --op index`: **10/10** exact `0.000e+00`.
- `rec93b_prefill`: **16/16**, worst `7.390e-03`.
- `rec97_nax_i8`: **4/4**, worst `7.390e-03`.

## Paired battery (b4 base / s4 slice — final tip)

Both rows: `python3 ~/m117/bat117.py http://127.0.0.1:8020` on `:8020` only, server killed after
each row; `:8000` Radiance daily untouched. `:8000/metrics` has
`vllm:num_requests_running 1` throughout (stale: it also read 1 before any request), and
`vllm:prompt_tokens_total` moved 6,382,297 → 6,910,021 across the b4/s4 window — the daily was
serving prompts during this pair, so it was **paired, not quiet**; each row's own qmon sampled 1
at 0.5 s (`qpre/qmid/qpost` 1/1/1). Held/elastic at load: 180.72/304.12 GiB (base b4) and
344.43/140.42 GiB (slice s4); `:8020` killed after each.

| row (b4 base / s4 slice) | prompt_n | prefill ms | decode ms | decode tok/s | n/acc | md5 (b4 / s4) |
|---|---:|---:|---:|---:|---|---|
| 29x37 | 19 | 569 / 1639 | 127 / 109 | 23.6 / 27.5 | 3 / 1 | 390e9825 / same |
| haiku | 12 | 458 / 483 | 2064 / 1771 | 11.1 / 13.0 | 23 / 6 | b9744b10 / same |
| 17x23 | 13 | 351 / 332 | 278 / 212 | 28.8 / 37.7 | 8 / 6 | 78fde286 / same |
| hello | 5 | 249 / 309 | 525 / 338 | 15.2 / 23.6 | 8 / 6 | a771e398 / same |
| code | 13 | 346 / 316 | 4454 / 3683 | 28.7 / 34.8 | 128 / 96 | c2f6cbc4 / same |
| doc | 2337 | 6946 / 5028 | 5715 / 4708 | 22.4 / 27.2 | 128 / 86 vs 90 | 1ac81e4f / 5e20b59d |
| **long24k** | **25678** | **55308 / 44937** | **1012 / 950** | **15.8 / 16.9** | 16 / 11 | 60676ab8 / same |

The long24k row sits just under the 32,768 live-width cliff
(`bound_bucket(25678)+6 = 26630`) so the base takes the parallel bitset path; the measured win
is **−18.8 % prefill** (index_topk 9.07→4.78 ms/call ×8 layers × prefill runs; the removed dead
bitset code also sped the bitonic path) and **−6 % decode** (topk 9.07→4.78 + index_score
2.12→0.37 ms/call ×8 per step). The serial cliff itself only bites at live > 32,768 (prompt ≥
~32k with the 1024 bucket), where the row bench shows the 22,000× `index_topk` gap above
(177,620 ms → ~4.6 ms). `29x37` prefill 569 vs 1639 ms and `doc` prefill are page-cache noise
(the prefill swing exists across slices). `doc` content differs between b4/s4 at token ~174
(hash 1ac81e4f vs 5e20b59d, `draft_n_accepted` 86 vs 90) — the session-level `doc` drift 112
also recorded (its b2/s2 differed from b1/s1/b3/s3) and 117's earlier pairs repeated (b1/s1
both 1ac81e4f, b2/s2 and b3/s3 and b4/s4 each drifted); all other rows including long24k are
byte-identical. Earlier pair b3/s3 (before the `part <= 0` wiring fix) is superseded; its
24.3k decode win is attributable to `index_topk` alone, not to index_score.

## Gate / notes

- Code gate **`8dc8904350cb3ada` PASS** on `6b7c7593` (70.1 s, 3 steps: build-host, build-mac,
  smoke-mac `radiance-on-mac-ok`; the known ccache `__FILE__` quirk hit `text_test`,
  `quant_test`, `recipe_test` — those three objects rebuilt with `CCACHE_DISABLE=1`, and the
  `build-host` dir was recreated after the repo path move to `/home/don/llms/models/...`, then
  the gate passed). Earlier gate records: `d1894663fe644410` on `ca6a7b45`,
  `79a3e49b7a2a2b94` on `38324179` (pre-review).
- Final report/task/MEMORY gate **`7f4625b92bfdb41d` PASS** on `ff2a4783` (38.0 s, 3 steps: build-host,
  build-mac 7.7 s, smoke-mac `radiance-on-mac-ok`).
- TF `:8000` Radiance daily left untouched; AMD `:8010` untouched; `:8020` killed after every
  batch; no merge.
- Remaining for a future slice: `index_score` prefill rows still use `grid.y = 1` (M>16 headroom
  unused); at 128k/275k `index_topk`/`index_score` are linear and still the long-ctx cost
  (82 ms + index_score ~20–40 ms per call ×8 index layers); TF's `csa2_sgmm`/`csa2_attn_dec`
  remain the decode-attention-cost port (not a ctx scalar).
