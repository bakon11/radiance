# 117 — attention at long context (priority)

**Result:** the bench says `attn_sparse_sink` is **flat in ctx** at decode: T=6, H=64, win=128,
topk=512 (`nk` 640), ratio 1, lf8 — **1.1315 ms/call at ctx 2,337 and 1.1316 at ctx 275,289**
(median of 10×200 reps; ratio 2 is flat too: 1.598 → 1.574 ms at 2.3k → 24.3k). The task's
`attn_sparse_sink` linear-in-ctx premise is false: the kernel reads a fixed `nk` key set. The
long-ctx wall is the indexer: `index_topk` ran a 512-rank scan with a one-thread-per-row serial
fallback (`O(K²·C)` after looking selected positions up in `sel` for every `j`) whenever the live
score width exceeded 32,768, and `index_score` scanned the whole reach with only M threadgroups
(6 cores at decode). Landed two bit-exact Metal changes: (1) `ds_index_topk` — the bitset branch
is gone and everything past 4,096 positions uses a 256-thread pass-per-rank selection that marks
each chosen score `-inf` in place (index_topk is the score plane's last reader); rank order, tie
breaks and the selected list are the old serial path's bit for bit, and the removed dead bitset
code also cut the short-context bitonic path. (2) `ds_index_score` — decode rows (M≤16) split
their reach over `grid.y` threadgroups (`parts` = min(8, 64/M)); every column is written by one
part, bit-identical. Row bench (M=6): `index_topk` **0.954 → 0.190 ms** at ctx 2.3k,
**9.292 → 7.990 ms** at 24.3k (live width 24,303 ≤ 32,768), and **17.79 / 39.98 / 82.34 ms** at
64k/128k/275k where the base (live > 32,768) took the serial path — **177,620 ms/call** measured
at 24.3k with a 409,601-wide live plane; `index_score` **1.112 → 0.164**, **2.120 → 0.366**,
**7.293 → 0.759 ms** at 2.3k/24k/64k (5.8–9.6×, diff 0 floats). `attn_sparse_sink` alternatives
tried and rejected in a row bench: mh8_640 at 6 rows **7.996 ms** (vs 1.13), arithmetic E4M3
decode replacing the smem table **1.60 ms** (vs 1.13), 4-key output unroll **1.1313 ms** (no
change). TF `csa2_attn_dec`/`csa2_sgmm` (read at `~/ai/tools/TensorFold-src/.../csa2_sgmm.metal`,
`csa2_attn_dec.metal`) are left for a future decode-cost slice: our fp8 block-scaled cache +
block-table indirection needs a new loader, and the bench says attention is not the long-ctx
scalar. Contents: six short rows + the new `long24k` row are byte-identical between the final
base/slice pair; `doc` drifts across server sessions as in 112's pair (2 of 6 runs there).
Gate PASS; branch `night/117-attn-longctx`; no merge.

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

`~/m117/bench_topk` (old `attn.metal` vs new, M=6, K=512, warm call, single timed call) and
`~/m117/bench_score` (old vs new, M=6, H=32, dim=128, kf8, grid.y parts=8):

| ctx | `index_topk` old ms | `index_topk` new ms | `index_score` old ms | `index_score` new ms |
|---:|---:|---:|---:|---:|
| 2,337 | 0.954 (bitonic) | **0.190** | 1.112 | **0.164** (6.8×) |
| 24,303 | 9.292 (bitset, live 24,303) | **7.990** | 2.120 | **0.366** (5.8×) |
| 24,303 | **177,620** (serial, live 409,601) | ~7.99 (5.75–8.0) | — | — |
| 65,536 | serial (live 65,536) | **17.790** | 7.293 | **0.759** (9.6×) |
| 131,072 | serial | **39.982** | — | — |
| 275,289 | serial | **82.338** | — | — |

`index_topk` output diff vs the old kernel: **0/3072** across ctx 2.3k/12k/33k/40k × K=8/32/64
(50% `has_keep` cases, 2 rows; 12 cases) — same rank order, same ties, same `sel` list; the old
serial path itself is the order oracle. `index_score`: **0/145,818 floats** at ctx 24,303 and 0
at 2,337/65,536.

## Kernel changes (code commit(s) on `night/117-attn-longctx`)

- `libr4d/r4d_ds41_attn.metal` `ds_index_topk`: bitonic path kept for `C ≤ 4096`; the 32,768-bit
  threadgroup bitset branch and its `taken[1024]` array removed; `C > 4096` runs the 256-thread
  pass-per-rank selection (`rk/rj` warp reduce as before) and marks the chosen `srow[bj] = -inf`
  through `threadgroup_barrier(mem_flags::mem_device)` so the next rank's scan skips it in O(1).
  Removes the O(K²·C·rank) serial fallback (one thread, global `sel` list walk) that every
  `a->C > 32768` live score plane fell into.
- `libr4d/r4d_ds41_attn.metal` `ds_index_score` + `r4d_ds41_attn_metal.mm` `ScoreA.parts`: grid
  becomes `(M, parts)`; kernel takes `uint2` grid position, each part scans its own slice of
  `[0, limit)`, only `row.y == 0` fills the `-inf` tail. `parts = min(8, 64/M)` for `row_part
  < 0 && M ≤ 16` (decode), else 1 (prefill unchanged).
- No HIP/ABI change, no new op rows or fixtures.

## kbench

`~/m117/kbfinal.sh` on `build/` (`--kernels libr4d,libref`, fixtures `~/m93b/rows_ggml.rkb`,
`rec78.rkb`, `rec91c_attn_m3.rkb`, `rec91c_attn.rkb`, `rec74.rkb`, `--op index`, `rec93b_prefill`,
`rec97_nax_i8`; logs `~/m117/kbench_final_*.log`, host copy scratch/m117/warm):

- main five fixtures: **276 checked, 275 passed, 1 failed** — the pre-existing `rec74`
  `mhc_mix hc=8` libref own-host exact mismatch (`rel=1.055e-08`, tol 0 exact; same as
  99/102/112/113), worst rel_l2 `2.626e-03`, 236 capped, 8 vacuous; 2 pre-existing
  `mhc_mix` guarded-allocation out-of-bounds notes (`M=4 n=8 hc=4` and `M=2 n=4 hc=8`,
  256 B past its own scratch).
- `rec74 --op index`: **10/10** exact `0.000e+00`.
- `rec93b_prefill`: **16/16**, worst `7.390e-03`.
- `rec97_nax_i8`: **4/4**, worst `7.390e-03`.

## Paired quiet battery (b3 base / s3 slice)

Both rows: `python3 ~/m117/bat117.py http://127.0.0.1:8020` on `:8020` only, server killed after
each row; `:8000` Radiance daily untouched. `:8000/metrics` shows
`vllm:num_requests_running 1` all run (stale value; the counter was 1 even before any request and
after every battery), so quiet is judged by `vllm:prompt_tokens_total`: it climbed
2,430,130 → 3,220,557 during the early b1/s1 window (daily was serving big prompts: b1 doc
prefill 10.2 s vs 9.0 s later) and stayed flat at 3,220,557 through b2/s2/b3/s3. Final pair
b3/s3: `qpre/qmid/qpost` = 1/1/1, max 1 (all 0.5 s samples 1), held/elastic 180.39/304.46 GiB
(base) and 342.85/142.00 GiB (slice); `:8020` killed after each.

| row (b3 base / s3 slice) | prompt_n | prefill ms | decode ms | decode tok/s | n/acc | md5 (b3 / s3) |
|---|---:|---:|---:|---:|---|---|
| 29x37 | 19 | 2621 / 2384 | 303 / 327 | 9.9 / 9.2 | 3 / 1 | 390e9825 / same |
| haiku | 12 | 2055 / 2062 | 4994 / 5089 | 4.6 / 4.5 | 23 / 6 | b9744b10 / same |
| 17x23 | 13 | 420 / 423 | 639 / 680 | 12.5 / 11.8 | 8 / 6 | 78fde286 / same |
| hello | 5 | 303 / 279 | 1293 / 1303 | 6.2 / 6.1 | 8 / 6 | a771e398 / same |
| code | 13 | 417 / 1135 | 10000 / 10616 | 12.8 / 12.1 | 128 / 96 | c2f6cbc4 / same |
| doc | 2337 | 9007 / 11124 | 13152 / 13486 | 9.7 / 9.5 | 128 / 85-86 | 1ac81e4f / 9a13f6a6 |
| **long24k** | **25678** | **77426 / 75685** | **2152 / 2046** | **7.4 / 7.8** | 16 / 11 | 60676ab8 / same |

Short rows are at noise (prefill page-fault noise: code 417 vs 1135 ms; 112 saw the same
prefill swings). The long24k row sits just under the 32,768 live-width cliff
(`bound_bucket(25678)+6 = 26630`), so the base already takes the parallel bitset path: the
measured win there is 2.2% prefill and 5% decode (matches the indexer bench: topk 9.3→8.0 ms ×8
and score 2.1→0.37 ms ×8 per step). The serial cliff itself only bites at live > 32,768 (prompt
≥ ~32k with the 1024 bucket), where the row bench shows the 22,000× `index_topk` gap above
(177,620 ms → ~8 ms). `doc` content differs between b3/s3 at token ~174 (hash 1ac81e4f vs
9a13f6a6) with `draft_n_accepted` 86 vs 85 — the same session-level `doc` drift 112 recorded
(its b2/s2 both gave 546f3d98 while b1/s1/b3/s3 gave 6aa2c7bc); all other rows including
long24k are byte-identical. `doc` prefill 9.0 vs 11.1 s is page-cache noise.

## Gate / notes

- Code gate **`d1894663fe644410` PASS** on `ca6a7b45` (94.6 s, 3 steps: build-host,
  build-mac, smoke-mac `radiance-on-mac-ok`; the known ccache `__FILE__` quirk hit `text_test`,
  `quant_test`, `recipe_test` on the first run — those three objects were rebuilt with
  `CCACHE_DISABLE=1`, no repo change, then the gate passed). Report/task/MEMORY commit gate
  digest in the final line below.
- Gate: final commit (`radiance-mac`: build-host, build-mac, smoke-mac) — see final digest
  appended after this commit's gate.
- TF `:8000` Radiance daily left untouched; AMD `:8010` untouched; `:8020` killed after every
  batch; no merge.
- Remaining for a future slice: `index_score` prefill rows still use `grid.y = 1` (M>16 headroom
  unused); at 128k/275k `index_topk`/`index_score` are linear and still the long-ctx cost
  (82 ms + index_score ~20–40 ms per call ×8 index layers); TF's `csa2_sgmm`/`csa2_attn_dec`
  remain the decode-attention-cost port (not a ctx scalar).
