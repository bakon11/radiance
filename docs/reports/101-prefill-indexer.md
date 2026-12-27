# 101 — Prefill ≥ 1000: indexer fast path (`index_score` / `index_topk` / `gemm_nt_f32` + `gemm_nt` c4)

**Result:** the prefill indexer now runs one threadgroup per row for `index_score`
(`libr4d/r4d_ds41_attn.metal`) and enables the existing parallel bitonic `index_topk`
path for M>8 (`if (C <= 4096 && K <= 4096)`, was `a->M <= 8 && ...`); `index_score_m`
dispatch is now `mrun(..., true, M, 1, 256)` (was `false, C, M, 32`). Both are
bit-exact to the old kernels (row bench bitdiff 0, `~/m101/bench101`). The profile
also showed `gemm_nt_f32` is compressor/router, not the indexer `q_b` (that is bf16
`gemm_nt` N=4096 K=1280): both `gemm_nt_f32` (router N384 K5120, compressor N1024 K5120)
and `gemm_nt` bf16 share the one-warp-per-column m8 kernel now replaced by a one-warp
4-column (16 columns a threadgroup) register tile (`ds_gn_c4_body` in
`libr4d/r4d_ds41_dense.metal`, host grid `(N+15)/16` for the two m8 pipelines
`P_GF6`/`P_GB6` in `r4d_ds41_dense_metal.mm`), keeping the per-column lane k order and
wave sum identical (bitdiff 0; rows_ggml/kbench/doc hashes unchanged). Row bench first:
score 1.65–6.94× wall, topk 2.60–10.17× wall (`bitdiff 0`/`diff 0`); `gemm_nt_f32`
1.65–1.71× at M=2304 (0.88× at M=33, production host f32 M=33 chooses mt=4 and does not take c4), bf16 `gemm_nt`
1.66× at wq_b (M2304 N4096 K1280), `bitdiff 0`. Paired quiet warm battery:
`b6` (100-tip base) doc prefill **2337/3374.70 ms = 692.51 tok/s**, `s6` (slice)
**2337/3073.34 ms = 760.41 tok/s** (+9.8 %, +301.36 ms; stretch ≥750 met); held
184.14 / 300.68 vs 184.07 / 300.75 GiB, TF `requests_running` 0 pre/mid/end sampled
max 0 (`b6.quiet.json`, `s6.quiet.json`). Six contents byte-identical across base/slice
rows (five stay m90; doc **394/`45578d2c89643b3b4b1839d6aac4690a`** = 100 baseline).
Profile before/after: `index_score` **600.11 → 64.18 ms (−89.3 %)**, `index_topk`
**620.08 → 17.60 ms (−97.2 %)**, `gemm_nt_f32` **636.82 → 504.79 ms (−20.7 %)**,
`gemm_nt` **917.04 → 728.89 ms (−20.5 %)**; `index_candidates` 21.18 → 21.62
unchanged. Code commit `79155431` gate **`54f5f9143a46faa7` PASS**; report/task/MEMORY
commit `63bdebf5` final gate **`b0ceb7bf1aab9660` PASS** (26.8 s, cited in Result by the
following citation commit). Branch `night/101-prefill-indexer` (base `night/100-dense-uncomp` @ `45ed4cc2`);
no merge.

## Code diff (the whole change)

- `libr4d/r4d_ds41_attn.metal`: `ds_index_score` replaced by the threadgroup-per-row
  form (256 threads/TG, shared q load, 32-head register dot, same per-head lane order
  and wave sum as the decode band; H=32 bf16 fast path, fallback left bit-identical).
  `ds_index_topk`: the parallel bitonic fast path guard drops `a->M <= 8`; still
  `C <= 4096 && K <= 4096` (and existing bitset path `C <= 32768`), so M=256 prefill rows
  use the parallel path instead of the serial pass-per-rank bitset path.
- `libr4d/r4d_ds41_attn_metal.mm`: `index_score_m` dispatch `mrun(..., true, M, 1, 256)`.
- `libr4d/r4d_ds41_dense.metal`: add `ds_gn_c4_body<WT,MT,GUARD>` (one warp 4 columns,
  16 cols/TG, MT=8 rows in registers, x read once per lane per 4 columns; column lane k
  order and wave sum identical to m8; `GUARD` handles M tail) and use it for the two m8
  kernels `ds_gemm_nt_bf16_m8` / `ds_gemm_nt_f32_m8` (all other m1/m2/m4.. and t1/t4
  instantiations unchanged).
- `libr4d/r4d_ds41_dense_metal.mm`: grid x is `(N+15)/16` when `which` is `P_GF6`/`P_GB6`,
  else the old `ng=(N+3)/4`; `args.ng` stays old for selection/tie logic.

## Profile first — shapes (`prof_after100.log`, Mac `~/m100/prof_after100.log`)

- `index_score`: 480 calls, 600.11 ms total (sum of dev `total ms` over all dumps), one
  call per `(row_part, indexer layer)`; geometry `heads=32 dim=128 ratio=1 width=409601
  dtype=bf16 key_format=e4m3_ue8m0_32 row_part=0..8`, and ratio=2 `width=204801`.
  Doc hot call row_part=8: 3.48–3.53 ms/call; row count per run is `R = ceil(T/n)` with
  `irows = 256` (`kScorePlane`, `kScoreRunMin`), live reach width `C ≈ 2305` at
  doc-2337 (profile label keeps parent `width=409601`, kernel reads live reach only).
- `index_topk`: 480 calls, 620.08 ms; geometry `width=409601/204801 topk=512 ratio=1|2
  block=8`; 1.888 ms/call at ratio1 block=8 (13.540 ms for no-block), 0.910 ms/call at
  ratio2. Old path selected the serial bitset path for M>8.
- `gemm_nt_f32`: 887 calls, 636.82 ms; only sites `blk.*.attn_compressor_kvg.weight`
  (N=1024 K=5120, ~6.94 ms total per 2 calls = 3.47 ms/call) and
  `blk.*.glm_router.weight` (N=384 K=5120, ~2.65 ms total per 2 calls = 1.33 ms/call).
  Indexer `blk.*.indexer.attn_q_b.weight` is bf16 `gemm_nt` N=4096 K=1280 (~7.39 ms per
  weight), not f32. `gemm_nt` family 917.04 ms total (includes indexer `q_b`, `proj`,
  `dspark.fc` N5120 K15360, compressor kv etc).
- `index_candidates`: 21.18 ms total (~0.35 ms/call), left unchanged (0.44 ms delta is
  profile noise; not worth a new path).

## Bench first (`~/m101/bench101`, `bench_dense5`, `bench_bf`; Mac)

Logs: `~/m101/bench101.log`, `~/m101/bench_dense_f32.log`, `~/m101/bench_dense_bf.log`
(host copy `~/.hermes/cache/scratch/m101/mac101_final3/`). Live score width C=2305/1153
with parent stride `sr=409601` (the plane stride; production view keeps it).

- score: `r1p8 C=2305` 3.586→0.517 ms (6.94×); `r1p0` 0.430→0.152 (2.82×);
  `r1c2 C=2338 M=33` 0.733→0.317 (2.31×); `r2p8 C=1153` 1.937→0.339 (5.71×);
  `r2p0` 0.265→0.160 (1.65×); all `bitdiff 0` on 590080/295168/77154 floats.
- topk: `r1p8 keep=0` 2.340→0.325 ms (7.19×), `keep=1` 3.318→0.326 (10.17×);
  `r1p0 keep=1` 0.364→0.140 (2.60×); `r2p8 keep=0` 1.659→0.230 (7.20×),
  `keep=1` 2.195→0.235 (9.35×); `r1c2 M=33` 1.761→0.222 (7.95×);
  all `diff 0` on 131072/16896 sel entries.
- `gemm_nt_f32` c4: M2304 N384 K5120 2.745→1.660 ms (1.65×, bitdiff 0/884736);
  M2304 N1024 K5120 7.021→4.102 (1.71×, bitdiff 0/2359296); M256 N1024 0.959→0.630
  (1.52×); M33 N384 K5120 0.216→0.245 (0.88×, second chunk only; production host f32 M=33 picks
  mt=4 path and stays on old kernel).
- `gemm_nt` bf16 c4: M2304 N4096 K1280 bf16 out 7.546→4.534 ms (1.66×, bitdiff
  0/9437184); M33 0.249→0.235 (1.06×); M256 0.995→0.634 (1.57×); M2304 N512 K5120
  y-f32 3.619→2.187 (1.65×, bitdiff 0/1179648); M2304 N128 K512 0.242→0.215 (1.13×,
  bitdiff 0/294912).
- Wall bench includes dispatch/command-buffer overhead; profile device times below show
  the larger kernel-only ratios (e.g. topk 1.888→0.052 ms/call).

## kbench (`~/m101f/snap`, `~/m101f/kb101.sh > ~/m101f/kbench_final.log`)

Snapshot: `m101f/snap` radiance + rad-kbench + radiance_home (`libr4d.so` MD5
`425bf40c7134413e32ae4d0c849327c7`); base `m100f/snap` `libr4d.so` MD5
`34b4e06999ca3728570df921a41c0852`. Command in `kb101.sh`: `rad-kbench --home
m101f/snap/radiance_home --kernels libr4d,libref --fixture <rkb> --all-rows`; rec74
index `--op index`.

- rows_ggml **22/22**, worst 1.824e-06; rec78 **40/40**, 4.418e-05; rec91c_attn_m3
  **56/56**, 3.261e-09 (4 vacuous); rec91c_attn **144/144**, 1.161e-04 (4 vacuous);
  rec74 **29/30** (pre-existing fail), worst 2.626e-03; rec74 `--op index` **10/10**,
  worst 0.000e+00; rec93b_prefill **16/16**, 7.390e-03; rec97_nax_i8 **4/4**, 7.390e-03.

## Quiet battery (paired base + slice, warm held-180 window; `~/m98/bat98b.sh`)

Commands: `BIN=.../radiance CFG=.../mac-daily.yaml bat98b.sh <tag> /Users/hlabs1/m101`.
`~/m101/pair101e.log`; Mac JSON `b6.json`, `s6.json`, `b6.quiet.json`, `s6.quiet.json`
(host copy `~/.hermes/cache/scratch/m101/mac101_final3/`). Warm prep: 2×220 GiB
anonymous touch + `dd ... count=180000 MiB` (repeated after TF live activity; see below).
Both rows: `qpre=0 qmid=0 qpost=0 maxq=0`, samples 37 zeros37 (b6) / 36 zeros36 (s6),
`:8020` killed after; `bat98b.sh` stop=0.

| row | held GiB | elastic GiB | doc prompt_ms | doc tok/s | doc predicted_ms | code predicted_ms |
|---|---:|---:|---:|---:|---:|---:|
| base `b6` | 184.14 | 300.68 | 3374.70 | 692.51 | 3280.60 | 2442.49 |
| slice `s6` | 184.07 | 300.75 | 3073.34 | **760.41** | 3309.51 | 2430.81 |

Delta doc prefill **−301.36 ms (−8.93 %; 692.51→760.41, +9.81 %)**. Doc decode
predicted_ms +28.91 ms (+0.88 %, noise; same text/content; code decode −11.68 ms).
Decoded doc text content is identical between b6 and s6 (394 chars). Earlier warm window
`b2` (base 3381.76 ms = 691.06) vs `s2` (3158.56 ms = 739.89; pre-c4 index-only build)
and final-build `s3` (3077.12 ms = 759.48, held 168.88/315.94) show the c4 addition
accounts for the extra ~81 ms prompt drop (~740→~760).

### Six contents (deterministic across b6/s6, s3, s2; five stay m90)

- `29x37` 4 / `390e982518a50e280d8e2b535462ec1f`; `haiku` 87 /
  `b9744b105e723358c8b28c2b4e0405ca`; `17x23` 28 /
  `78fde286d6e432c45c766b7b08d46512`; `hello` 26 /
  `a771e39869e1d51f4502a605d202385f`; `code` 480 /
  `c2f6cbc45129cc5d1c841fc71514343d`.
- `doc` **394 / `45578d2c89643b3b4b1839d6aac4690a`** (unchanged from 100; bit-exact).

## Profile before/after (`~/m101/prof101.sh`, doc 2337, max_tokens 4, `:8020` only)

Before: `~/m100/prof_after100.log` (held 180.63/304.19 GiB, `prof_after100`). After:
`~/m101/prof_after101.log` + `.summary` (held 168.81/316.01 GiB, up=1 qpre=0 qpost=0,
prompt_ms 4972.43; host copy `mac101_final3/`). Family sums parsed by regex over all
numeric dev/host rows (`calls total ms us/call site ... op`):

| family | before ms | after ms | delta |
|---|---:|---:|---:|
| index_score | 600.11 | 64.18 | **−535.93 (−89.3 %)** |
| index_topk | 620.08 | 17.60 | **−602.48 (−97.2 %)** |
| index_candidates | 21.18 | 21.62 | +0.44 (noise) |
| gemm_nt_f32 | 636.82 | 504.79 | **−132.03 (−20.7 %)** |
| gemm_nt | 917.04 | 728.89 | **−188.15 (−20.5 %)** |
| all families total | 25460.26 | 23392.61 | −2067.65 (−8.1 %) |

Device-time call lines confirm kernel-only speedups: `index_topk width=409601 topk=512
ratio=1 block=8` 18.881 ms/10 calls (=1888 µs/call) → 0.520 ms/10 calls (=52 µs/call);
`index_score row_part=8` 3.483–3.533 ms/call → 0.359–0.369 ms/call (and row_part=8
calls 0.36 ms vs old 3.5); `gemm_nt_f32` compressor N1024 K5120 6.945→5.470 ms per
2 calls; router N384 K5120 2.654→2.099 ms per 2 calls; `gemm_nt` bf16 m8 shapes
also drop ~20 %. Profile table prompt_ms 5402.6 (before, 100 report) → 4972.43 (after,
this run); all-family total −8.1 %; the delta is dominated by the indexer and m8
families; `token_map`/`embed_lookup_ggml` drift (-208/-130 ms) is memory-state noise
(held differs 180.63→168.81). Note profile ops sums cover all dumps; benchmark and
battery cite their own JSON.

## Gate

- Code commit `79155431`: first gate failed only the 4 ccache `__FILE__` tests 69
  `text_test`, 84 `quant_test`, 86 `recipe_test`, 103 `front_test`; those four objects
  (`build-host/tests/CMakeFiles/rad_suite_{text,format,server}.dir/{text,quant,recipe,
  front}_test.cpp.o`) rebuilt with `CCACHE_DISABLE=1` (no repo change); gate then PASS
  **`54f5f9143a46faa7`** (3 steps / 177 tests pass).
- Report/task/MEMORY commit `63bdebf5`: gate PASS **`b0ceb7bf1aab9660`** (26.8 s,
  3 steps; smoke-mac ok) — digest cited in Result/report/MEMORY by the following
  citation commit (as in 98/99/100).

## Risks / limits

- All arithmetic is bit-exact vs base on bench shapes (`bitdiff 0`, `diff 0`), kbench
  suites, and doc text hash 394/45578d2c (unchanged); no text drift. `gemm_nt_f32` is
  router/compressor, not indexer `q_b`; indexer `q_b` is bf16 `gemm_nt`, improved by the
  same exact c4 kernel (no bf16/half matmul2d conversion attempted; router precision
  left exact). `index_candidates` left untouched (21 ms total, ~0.4 ms/call).
- c4 f32 at M=33 is 0.88× slower on a standalone forced-m8 launch; production host
  f32 M=33 chooses mt=4 and does not use c4, so no row regression measured; for very
  small N bf16 c4 still 1.06× faster (M33) / 1.13× (N128).
- Battery pair `b5` was invalidated by TF live activity (qmax=1) and `b4`/`s4` hit a
  held-326 window; the warm window was re-prepared after TF unwound (two touches+dd) and
  `b6`/`s6` are the valid paired row (held 184.14 vs184.07, all q=0). `prof_after101`
  ran at held 168.81 vs before 180.63, so cross-run absolute totals include a memory
  state shift; matched-state battery delta is the primary evidence.
- kbench rec74 remains 29/30 (pre-existing failing row, worst 2.626e-03); rec91c
  m3/attn have 4 vacuous cases each as before.

## Files changed

- `libr4d/r4d_ds41_attn.metal`
- `libr4d/r4d_ds41_attn_metal.mm`
- `libr4d/r4d_ds41_dense.metal`
- `libr4d/r4d_ds41_dense_metal.mm`
- `docs/reports/101-prefill-indexer.md`
- `tasks/101-prefill-indexer.md`
- `MEMORY.md` (one slice line)
