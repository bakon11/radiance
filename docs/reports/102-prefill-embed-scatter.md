# 102 — Prefill ≥ 1000: embed lookups + moe_scatter fast path

**Result:** `moe_scatter` is now a block-parallel stable counting sort (three kernels
`ds_moe_scatter_count` / `ds_moe_scatter_prefix` / `ds_moe_scatter_place` in
`libr4d/r4d_ds41_moe.metal`, scratch hook + dispatch in `r4d_ds41_moe_metal.mm`);
`embed_lookup_planes` decodes rows with NEON in `r4d_host_embed_planes`
(`libr4d/r4d_ds41_ggml_metal_rows.cpp`); `mhc_mix` adds a bit-exact two-rows-per-TG
fused kernel `ds_mhc_mix_r2` (`libr4d/r4d_ds41_attn.metal` / `_metal.mm`) for the
no-scratch path. Bench first (`~/m102/bench_final.log`): scatter T=13824 ne=384
3.367→0.155 ms (**21.7×**, bitdiff 0; inv 3.538→0.156 = 22.7×); planes M=49152
scalar 1.809→NEON 0.488 ms (**3.71×**, hash equal; tab 1.933→0.519 = 3.72×);
mhc rows=2304 hc=4 iters=20 0.951→0.545 ms (**1.75×**, bitdiff 0); `gg_embed_bf16`
q6_K M=2304 E=5120 kernel **0.136 ms** (unchanged code). Paired quiet warm battery
(`~/m102/pair102.log`, TF `tensorfold:requests_running` 0 pre/mid/qpost, sampled max 0,
`:8020` killed): base `b1` held 174.28/310.54 GiB doc **2337/3087.05 ms = 757.03 tok/s**;
slice `s1` held 174.31/310.50 **2337/2975.49 ms = 785.42 tok/s** (−111.56 ms, −3.61 %),
`s1b` held 174.32/310.50 **2337/2948.56 ms = 792.59 tok/s** (−138.49 ms, −4.49 %).
Six contents byte-identical across b1/s1/s1b, doc **394/`45578d2c89643b3b4b1839d6aac4690a`**
unchanged (bit-exact). Stretch ≥750 met (792.59), ≥800 missed by 7.4 tok/s (not
acceptance), ≥1000 missed. Code commit `10afbf92` gate **`ebce1a28f58a62e8` PASS**;
report/task/MEMORY commit final gate digest cited by the following citation commit.
Branch `night/102-prefill-embed-scatter` (base `night/101-prefill-indexer` @ `f4812141`);
no merge.

## Profile first — shapes, per op (`prof_after101.log`, warm `prof_warm_base2.log`)

After-101 all-dump sums (task text): `embed_lookup_ggml` 877 ms / 29 calls,
`embed_lookup_planes` 692 / 40, `moe_scatter` 698 / 800, `mhc_mix` 355. The warm
two-request profile (`profw.sh`, hello max_tokens 4 then doc max_tokens 4, `:8020`)
final-table shapes and why each costs what it does (base held 174.30 / elastic
310.52 GiB; slice held 172.66 / 312.16):

- **`embed_lookup_ggml`** — Metal q6_K row decode, `gg_embed_bf16`
  (`libr4d/r4d_ds41_ggml.metal`), grid `(E/8=640, M=2304)`: one thread per
  (block slice, row) reads the whole 210 B q6_K block to decode its 8 bf16 outputs.
  Cost = 23.6 MiB output store + ~53 MiB of block reads (warps broadcast the same
  block; redundant lane loads mostly hit cache) → memory-bandwidth bound; standalone
  bench **0.136 ms**. Profile warm per call 18.46 ms (base) / 4.99 ms (slice,
  unchanged code) — dominated by host sync/page/event accounting, not decode math.
  **Left unchanged** (optimising 0.136 ms of math buys <0.1 ms/call; ROI zero).
- **`embed_lookup_planes`** — host row `r4d_host_embed_planes`
  (`r4d_ds41_ggml_metal_rows.cpp`, `cHostEmbedPlanes`), Engram PLE gather: geometry
  `n_embd=256 n_vocab=768022850 group=32 dtype=bf16 #47/#586 per_layer_token_embd`;
  mapped tier rows (`cd` 128 B codes, `sc` 8 f16 scales), host gather with row
  prefetch (`madvise`) ahead. Cost = page faults/reads from the huge mapped table;
  row decode scalar loops add ~1.8 ms per 49k rows. Profile per call 30.83 ms → 18.91 ms
  (host clock includes faults/refetch; NEON removes decode part).
- **`moe_scatter`** — Metal `ds_moe_scatter` (`r4d_ds41_moe.metal`), routing
  counting sort: geometry `n_expert=384 top_k=6 expert_base=0`, T=M·top_k = 2304·6 =
  **13824 slots**, 43 sites × prefill; old kernel one threadgroup/one thread does two
  serial stable passes over all T slots (count+place) + protect reorder, 384 counters.
  Cost = serial single-thread O(T) with per-slot `ds_sort_place` loop; bench
  **3.367 ms** at T=13824/ne=384. Profile base per site `#256` 3.645 ms/9 calls
  (≈0.405 ms/call incl. decodes); family 143.10 ms / 381 calls.
- **`mhc_mix`** — Metal `ds_mhc_mix` (`r4d_ds41_attn.metal`), hyper-connection
  router: geometry `n=5120 hc=4 iterations=20 eps=1e-20 hc_eps=1e-06 #blk.hc_*_fn`,
  rows=M=2304; each row reads fn 24×20480 f32 = **1.97 MB** (MIX=24 dot products +
  norm), wave/8-partial sums exact, then thread 0 runs 20 iters of 4×4 matrix
  normalization. Cost = fn bandwidth per row (~4.5 GB at rows=2304) + serial iters;
  fused kernel bench **0.951 ms** at rows2304. Production `mhc_mix_m` takes the
  **split arm** whenever the caller supplies scratch (8×32-thread warpgroups per row),
  so profile stays ~0.84 ms/call prefill; family base 73.38 ms / 762 calls.

## Bench first (`~/m102/bench_final.log`, Mac)

- scatter v3 (`bench_scatter3 moe_new3.metal`): T=13824 ne=384 inv=0
  **old 3.367 → new 0.155 ms (×21.7, bitdiff 0)**; inv=1 3.538→0.156 (×22.7, bitdiff 0);
  tiny T=6 ne=128 0.027→0.029 (×1.0, parity). v2 one-thread-per-expert was only
  3.367→2.140 (×1.6) so v3 (3 kernels, B=27 blocks, one thread per expert per block,
  B·ne ints scratch for counts + B·ne bases) was kept; stable order = per block then
  expert then original index, bit-identical to the serial scatter.
- mhc (`bench_mhc mhc_new.metal`): rows=2304 hc=4 iters=20 **old 0.951 → r2 0.545
  ms (×1.75, bitdiff 0)**; odd rows=2303 0.948→0.546 (×1.74, bitdiff 0); 4-rows/TG
  was slower (×0.66) and dropped.
- planes NEON (`bench_planes 49152 mode nth tab`): scalar 1.809 → NEON nth=8
  **0.488 ms (×3.71)**; tab=1 1.933→0.519 (×3.72); nth=16 0.363 ms best but not wired
  (production keeps `nth` cap 8); tab0 hash `4eb32b4cb4aa5587`, tab1
  `5fb80c1b65cbaa03`, scalar/NEON equal. NEON matches scalar rule bit-for-bit:
  nibble `vzip` → code/table → f32 mul scale (then mult) → RTNE bf16 (NaN quiet bit).
- embed (`bench_embed base_ggml.metal gg_embed_bf16 q6_K 2304 4`): **0.136 ms**,
  hash `e780f29d99ffaf06`; kernel alone as above.

## Code diff (the whole change)

- `libr4d/r4d_ds41_moe.metal`: add `DsScat2A` + `ds_moe_scatter_count`,
  `ds_moe_scatter_prefix` (threadgroup hist/prefix + trailing fill), and
  `ds_moe_scatter_place` (per-block base run, places sorted/inv in original order).
  Old `ds_moe_scatter` kept bit-identical.
- `libr4d/r4d_ds41_moe_metal.mm`: `P_SCAT_CNT/P_SCAT_PRE/P_SCAT_PLACE` pipes;
  `mrun` gains an optional `groups` flag; `moe_scatter_m` uses the 3-kernel path
  `B=ceil(T/512)` blocks, `tpt=ceil(ne/32)*32` (≤512) when `a->scratch` ≥
  `B*ne*2*int32` and resolves via `mspan`, else falls back to the old kernel;
  `r4d_rad_moe_scatter_scratch` now returns that `B*ne*2*4` from `M`,`top_k`,`n_expert`.
- `libr4d/r4d_ds41_ggml_metal_rows.cpp`: `#include <arm_neon.h>` (guarded
  `__ARM_NEON`/`__aarch64__`) + `host_bf16x8` / `host_embed_emit16<TAB>` /
  `host_embed_row256<TAB>`; fast host path uses NEON only for `E==256 && G==32 && ss==1`
  (the plugin row geometry), scalar fast path and all fallbacks unchanged.
- `libr4d/r4d_ds41_attn.metal`: add `ds_mix_body2<HC>` (two rows per 256-thread TG,
  fn loaded once per pair; same lane chain, 8-partial order, sc/ base / iters exact)
  + `ds_mhc_mix_r2`; old `ds_mhc_mix` and split part/fin kernels unchanged.
- `libr4d/r4d_ds41_attn_metal.mm`: add `P_MIX2` pipe (`ds_mhc_mix_r2`) and dispatch
  it in `mhc_mix_m` for `rows>=2` when the **split arm does not engage** (no scratch);
  split arm (caller scratch) remains the production prefill/decode path; `mhc_mix_m`
  otherwise identical.

## kbench (`~/m102/snap`, `~/m102/kbench_final.log`, `~/m102/kb102.sh`)

Snapshot: `~/m102/snap` `radiance` + `rad-kbench` + `radiance_home` (`libr4d.so` MD5
`acca2ae5515295936c63140555a521f7`; base `~/m101f/snap` `425bf40c7134413e32ae4d0c849327c7`).
Command: `rad-kbench --home radiance_home --kernels libr4d,libref --fixture <rkb> --all-rows`;
rec74 index `--op index`.

- rows_ggml **22/22**, worst 1.824e-06; rec78 **40/40**, 4.418e-05; rec91c_attn_m3
  **56/56**, 3.261e-09 (4 vacuous); rec91c_attn **144/144**, 1.161e-04 (4 vacuous);
  rec74 **29/30** (same pre-existing fail, worst 2.626e-03); rec74 `--op index`
  **10/10**, 0.000e+00; rec93b_prefill **16/16**, 7.390e-03; rec97_nax_i8 **4/4**,
  7.390e-03. Extra: `kernels_moe.rkb --op moe_scatter` **20/20** passed (0.000e+00),
  so the new scatter path matches libref on the fixture's scatter cases.

## Quiet battery (paired base + slice, warm held-174 window; `~/m98/bat98b.sh`)

Commands: `BIN=/Users/hlabs1/m101f/snap/radiance CFG=/Users/hlabs1/m101f/snap/mac-daily.yaml`
and `BIN=/Users/hlabs1/m102/snap/radiance CFG=/Users/hlabs1/m102/snap/mac-daily.yaml`
`bat98b.sh <tag> /Users/hlabs1/m102` via `~/m102/pair102.sh` (`pair102.log`). Final
paired attempt (14:00:37Z start): `b1.json`, `s1.json`, `s1b.json`, each `.quiet.json`
(qpre=0 qmid=0 qpost=0 maxq=0; samples 125/127/123 all zeros; `:8020` killed after,
stop=0; warmups 0). Host copies: `~/.hermes/cache/scratch/m102/b1.json` etc.

| row | held GiB | elastic GiB | doc prompt_ms | doc tok/s | doc predicted_ms | code predicted_ms |
|---|---:|---:|---:|---:|---:|---:|
| base `b1` | 174.28 | 310.54 | 3087.05 | 757.03 | 3312.80 | 2432.78 |
| slice `s1` | 174.31 | 310.50 | 2975.49 | 785.42 | 3323.85 | 2443.85 |
| slice `s1b` | 174.32 | 310.50 | 2948.56 | **792.59** | 3322.83 | 2440.98 |

Delta doc prefill **−111.56 ms (−3.61 %)** for `s1`, **−138.49 ms (−4.49 %)** for
`s1b`; doc decode predicted_ms +11.06/+10.03 ms (+0.33 %, noise); code predicted_ms
+11.07/+8.20 ms (+0.5 %, noise). Other tags (prompt_ms base→s1/s1b): `29x37`
1866.97→2169.42/1867.83; `haiku` 222.96→222.38/223.11; `17x23`
152.86→153.10/153.26; `hello` 71.14→71.36/71.27; `code` 152.85→153.23/153.26
(only cold first request `29x37` drift +303 ms on `s1` from memory state; s1b
returns to base parity; doc is the paired target).

### Six contents (deterministic across b1/s1/s1b; all = m90/101)

- `29x37` 4 / `390e982518a50e280d8e2b535462ec1f`; `haiku` 87 /
  `b9744b105e723358c8b28c2b4e0405ca`; `17x23` 28 /
  `78fde286d6e432c45c766b7b08d46512`; `hello` 26 /
  `a771e39869e1d51f4502a605d202385f`; `code` 480 /
  `c2f6cbc45129cc5d1c841fc71514343d`.
- `doc` **394 / `45578d2c89643b3b4b1839d6aac4690a`** (unchanged from 101; bit-exact).

## Profile before/after (`~/m102/profw.sh`, warm, doc 2337, `:8020` only)

Base `~/m101f/snap` → `prof_warm_base2.log` (held 174.30 / elastic 310.52 GiB,
prompt_ms hello 2202.98, doc 3689.39); slice `~/m102/snap` → `prof_warm_slice.log`
(held 172.66 / 312.16, hello 183.81, doc 3295.06). Final cumulative table family sums
(base / slice; call counts differ by one captured step per site — base 381 scatter
calls vs slice 338 — so quote both raw and per-call; profile total is not a matched
window, as in 101):

| family | base ms / calls | slice ms / calls | per-call base→slice |
|---|---:|---:|---:|
| `moe_scatter` | 143.098 / 381 | 11.676 / 338 | 0.376 → **0.0346 ms (×10.9)** |
| `embed_lookup_planes` | 554.916 / 18 | 302.516 / 16 | 30.83 → **18.91 ms (×1.63)** |
| `embed_lookup_ggml` | 295.303 / 16 | 69.835 / 14 | 18.46 → 4.99 ms (unchanged code; memory-state/sync noise) |
| `mhc_mix` | 73.383 / 762 | 72.075 / 676 | 0.0963 → 0.1066 ms (unchanged/noise) |
| `token_map` (event artifact) | 1507.596 / 9 | −0.282 / 8 | cold-page/profile artifact |
| all families total | 5401.976 | 3235.165 | −2166.81 ms (includes token_map artifact; not code-only) |

Device lines confirm scatter: base `#256` 9 calls 3.645 ms (0.405 ms/call), slice
`#36` 8 calls 0.377 ms (0.047 ms/call) — prefill call ~3.37→0.155 ms bench; the
43-site family raw total drops by 131.42 ms. Planes host rows drop per call because
NEON decode is cheaper; page faults still dominate host clock. mhc unchanged because
production uses the scratch split arm, not the fused/no-scratch r2 path. An attempt
to force `P_MIX2` for `rows>=32` (`prof_warm_slice2.log`, bit-exact, reverted) cut
steady mhc calls to ~0.8 ms but added a **51.6 ms one-time first-dispatch** on `#11`
(52.15 ms/9 calls) so the paired battery showed no gain (−~10 ms vs 793.34); reverted
to keep the production split arm and no first-use risk.

## Gate

- Code commit `10afbf92`: first gate failed only the ccache `__FILE__` tests
  (69 `text_test`, 84 `quant_test`, 86 `recipe_test`; plus `front_test` as in 101);
  those four objects (`build-host/tests/CMakeFiles/rad_suite_{text,format,format,server}.dir/{text,quant,recipe,front}_test.cpp.o`)
  rebuilt with `CCACHE_DISABLE=1` (no repo change, 177/177 pass); rerun gate PASS
  **`ebce1a28f58a62e8`** (27.1 s, 3 steps, smoke-mac ok).
- Report/task/MEMORY commit `a937ee9c` final gate **`bfba4c1791fa0206` PASS**
  (30.6 s, 3 steps, smoke-mac ok) — digest cited in Result/report/MEMORY by the
  following citation commit (pattern as 101). No merge.

## Risks / limits

- Bit-exact across bench (`bitdiff 0`, hash equal), kbench suites (identical pass
  counts/worst values), and all six battery contents (doc 394/45578d2c unchanged);
  no text drift. The new scatter path is only used when the runtime supplies scratch
  covering `B*ne*2*int32`; otherwise the old serial kernel runs (same bits).
- `embed_lookup_ggml` 149 ms warm delta is overwhelmingly host sync/page/event cost,
  not kernel math (0.136 ms standalone); optimizing it has no measurable doc impact
  and was intentionally skipped. NEON planes `nth=16` measured 0.363 vs 0.488 ms at
  M=49152 but not wired; first-touch faults dominate. mhc fused r2 helps only the
  no-scratch path; production prefill uses the scratch split arm; forcing r2 pays a
  ~51.6 ms first-dispatch latency.
- Profile base/slice runs are not a matched memory window (held 174.30 vs 172.66;
  `token_map` 1507.6 vs −0.282 event artifact; call counts 381 vs 338); per-call
  ratios plus the matched-window paired battery are the primary evidence.
- Battery cold first request `29x37` prompt_ms drifted +303 ms on `s1` (2169.4) while
  `s1b` matched base (1867.8); doc prefill (the acceptance target) improved on both
  slice rows. Stretch 800 missed by 7.4 tok/s (792.59 max paired).

## Files changed

- `libr4d/r4d_ds41_moe.metal`
- `libr4d/r4d_ds41_moe_metal.mm`
- `libr4d/r4d_ds41_ggml_metal_rows.cpp`
- `libr4d/r4d_ds41_attn.metal`
- `libr4d/r4d_ds41_attn_metal.mm`
- `docs/reports/102-prefill-embed-scatter.md`
- `tasks/102-prefill-embed-scatter.md`
- `MEMORY.md` (one slice line)
