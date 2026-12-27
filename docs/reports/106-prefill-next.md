# 106 — Prefill next: post-103 profile → per-expert narrow NAX MoE tiles (BM=16/32/64)

**Result:** the fresh post-103 profile still puts `moe_gemm_ggml` first (970.6 ms, 29.6 % of
the doc-prefill dump; held 142.15 GiB, TF frozen). A probe of the real routed row counts
(`RAD_MOE_HIST`, removed before commit) showed the routing is heavily skewed: per layer
249–320 of 384 experts get **≤32 rows** (typically ~70 %), 21–113 get none, while 34–67
carry >64 rows (max 473–1852). The `gg_nax_moe_i8` kernel (`libr4d/r4d_ds41_ggml_i8.metal`)
is now a `<T, BM>` template and the iq2/iq3 kernels pick **BM=16/32/64 per expert** from
`off[e+1]-off[e]`, one uniform branch per threadgroup (the M=16/32 cooperative layouts were
probed on the M5 and use the same `n/m` formula as M64). Bench first (`~/m106/bench6.log`):
old vs new on the real layer-0 counts is **1.17× gate_up iq2 / 1.15× iq3 / 1.15× down**,
**bitdiff 0** on 64.6M/71.8M outputs and on every edge shape (partial N=200, K=512/256,
small/sorted counts). Paired quiet battery, same held window (TF frozen SIGSTOP, 141.54 vs
141.55 GiB; pair 2 141.99 vs 141.56), TF/`:8020` quiet 0 throughout: base `b1` doc prefill
**2337/2591.51 ms = 901.79 tok/s** → slice `s1` **2337/2477.82 ms = 943.17** (−113.68 ms,
−4.39 %); pair 2 `b2` 2583.03 **904.75** → `s2` 2476.74 **943.58** (−106.29 ms, −4.12 %).
Decode/code unchanged (pred 3273.44 vs 3272.74; code 2400.12 vs 2400.91). Six contents
**byte-identical base vs slice** (five m90; doc 393/`1ac81e4f`, 103's baseline — no new
text drift). Profile after (held 141.57): `moe_gemm_ggml` **970.6 → 859.1 ms (−11.5 %)**;
all other families unchanged (planes 73.1 ms there because the battery left the page cache
warm). Code commit `4963b02d` gate **`c5f14c750bb65f53` PASS**. Branch
`night/106-prefill-next` (base `mac/metal` @ `718574b8`, i.e. 8a90f573 + 104 docs); no merge.
Stretch ≥1000 missed (best paired 943.58).

## Profile of the current tree (before the change)

`~/m102/profw.sh ~/m106f/snap ~/m106/prof_after106.log` (doc prompt 2337, `max_tokens 4`,
spec ON, `:8020` only, `RADIANCE_PROFILE_EVERY=1`), after two 220 GiB demote touches with TF
`:8000` frozen (`SIGSTOP`): **held 142.15 GiB / elastic 342.69 GiB** (not the warm ~149
battery window; weights-from-disk inflation), `prompt_ms 3356.24` (doc). Table delta at the
doc-prefill dump (dump 1→2, includes one decode step's calls as well; the same extraction as
103's per-step delta):

| family | calls | ms | share |
|---|---:|---:|---:|
| `moe_gemm_ggml` | 160 | **970.6** | **29.6 %** |
| `embed_lookup_planes` (host) | 4 | 760.4 | 23.2 % |
| `gemm_nt_ggml` | 1124 | 615.4 | 18.7 % |
| `attn_sparse_sink` | 83 | 423.4 | 12.9 % |
| `gemm_nt` | 88 | 140.2 | 4.3 % |
| `gemm_nt_f32` | 89 | 100.5 | 3.1 % |
| `embed_lookup_ggml` | 3 | 93.4 | 2.8 % |
| `mhc_mix` | 166 | 66.2 | 2.0 % |
| `rope_rows_roundtrip` | 107 | 29.2 | 0.9 % |
| `mhc_post_collapse_rmsnorm` | 159 | 24.6 | 0.7 % |
| `moe_gather` | 83 | 23.6 | 0.7 % |
| `index_score` | 88 | 10.4 | 0.3 % |
| rest | — | ~25 | <1 % |
| **table delta total** | | **3284.4** | |

`embed_lookup_planes` is host page-fault clock on the mapped 768M-row PLE table (4 calls =
190 ms/call cold); in the warm post-battery profile it is 73.1 ms — memory-state, not a
compute lever. `moe_gemm_ggml` is the largest compute block and the target. MoE splits
gate_up 645.6 ms / down 324.9 ms (40 sites each; geometry `N=4608 K=5120` / `N=5120 K=2304`,
`type=iq2/iq3`, `ne=384`, `top_k=6`, `T=14022`, `a_order=token` / `sorted`).

### Real routing is skewed — BM=32 only if it fits the expert

A temporary env-gated probe printed `off[]` counts for the doc request (removed before
commit; 48 lines `MOEHIST` in `~/m106/hist.log`): layer 0 `zero=21 le32=257 le48=301
over64=59 max=473`; across layers `le32=249..320`, `zero=21..113`, `over64=34..67`,
`max=473..1852`. So **most experts get ≤32 rows but the big experts carry most rows**.
Bench (standalone `~/m106/bench`, `i8_bench*.mm`):

- uniform 36.5 rows/expert: BM=32 alone **0.73×** (two 32-row tiles re-stage weights twice),
  BM=48 1.00–1.05× (48-row MMA is not 25 % cheaper than 64);
- 21 rows/expert: BM=32 **1.38×**;
- per-expert hybrid with the real count vector: **BM=32 only 1.13×**, **BM=16/32/64 1.15–1.18×**
  (two-launch split was slower, 0.85×, because the grid is `nb×ne` = 36×384 and empty
  threadgroups cost ~2.8 ms; one kernel with a per-expert branch is needed).

## Code diff (the whole change)

- `libr4d/r4d_ds41_ggml_i8.metal`: `gg_nax_moe_i8` is now `template <int T, int BM>` — the
  descriptor is `(BM,128,32)`, `sm_a/sm_xsc/tok_s` sized `BM`, `NG = BM/8` float4 acc groups
  (compile-time 2/4/8), x staging `it < BM/16`; the scale apply/store uses the one layout
  formula `m = (g>>2)*32 + mbase0 + 8*(g&1)`, `n = nbase0 + 64*((g>>1)&1)` that probes show
  for BM=16/32/64; `wv1` is skipped for BM=16 (`if constexpr (BM > 16)`, nbase0 up to 127).
  The `gg_nax_moe_i8_iq2/iq3` kernel wrappers compute `hrows = off[tg.y+1]-off[tg.y]` and
  call `<T,16>` / `<T,32>` / `<T,64>`. Same kernel names, host unchanged.
- `libr4d/r4d_ds41_ggml_metal.mm`: comment only (the gate and dispatch are unchanged).

## Bench first (`~/m106/bench6.log`, Mac)

`bench6.mm` loads old (`i8_old.metal` = pre-slice file) and new (`i8_final.metal`) as two
Metal libraries and runs the iq2/iq3 kernels on identical random iq weights/x/sorted/off
(real counts for the doc shapes; 5 reps, min):

| shape | old ms | new ms | speedup | bitdiff |
|---|---:|---:|---:|---:|
| gate_up doc iq2, T=14022 N=4608 K=5120 ne=384 | 14.20 | **12.14** | **1.169×** | 0 / 64,613,376 |
| gate_up doc iq3, same | 15.34 | **13.34** | **1.150×** | 0 / 64,613,376 |
| down doc iq2, T=14022 N=5120 K=2304 sorted | 7.30 | **6.36** | **1.148×** | 0 / 71,792,640 |
| `eq row 0..64` T=1560 N=200 K=512 ne=24 (fixture-like) | 0.18 | 0.16 | 1.137× | 0 / 312,000 |
| `small partial N` T=192 N=200 K=512 mixed 0..65 | 0.14 | 0.14 | 0.986× | 0 / 38,400 |
| `small partial N sorted` iq3 | 0.15 | 0.15 | 1.014× | 0 / 38,400 |
| `tiny K256` T=420 N=300 K=256 | 0.16 | 0.16 | 1.007× | 0 / 126,000 |

The narrow paths are bit-identical (same per-row K order and scale apply), so the battery
contents do not move. Layout probes: `~/m106/layout/{probe.metal,dump4.mm}` (M=16/32/48/56:
coverage 2048/4096/6144 counts, formula above verified on 4096/4096 outputs for M=32 and by
`bench6` bitdiff for M=16/32/64).

## kbench (`~/m106f/snap`, `~/m106/kb106.sh > ~/m106/kbench_final.log`)

Snapshot `~/m106f/snap` (`libr4d.so` MD5 `c7488e9703b28030e366097d1c13d12b`). Same fixtures
and command as 103 (`rad-kbench --home radiance_home --kernels libr4d,libref --fixture <rkb>
--all-rows`; rec74 `--op index`):

- rows_ggml **22/22**, worst 1.824e-06
- rec78 **40/40**, worst 4.418e-05 (40 capped)
- rec91c_attn_m3 **56/56**, worst 3.261e-09 (180 capped, 4 vacuous)
- rec91c_attn **144/144**, worst 1.161e-04 (4 vacuous)
- rec74 **29/30** (same pre-existing fail), worst 2.520e-03; rec74 `--op index` **10/10**, 0
- rec93b_prefill **16/16**, worst 7.390e-03 (MoE cases 4/5: 65 rows/expert → BM=64 path)
- rec97_nax_i8 **4/4**, worst 7.390e-03 (same, BM=64 path)

The BM=16/32 branches are exercised by the standalone bench (bitdiff 0, real counts include
both), not by a kbench fixture; the existing fixtures reach only the BM=64 branch.

## Paired quiet battery (`~/m106/warm/pair106.log`, `pair106.sh`)

TF `:8000` was frozen with `SIGSTOP` (pid 91151, `tf_state 000`, metrics unreachable counted
as 0 by `bat106.sh` = `bat104.sh`) for both rows and restored after (`kill -CONT`; `/v1/models`
401, `requests_running 0 waiting 0`). Two 220 GiB demote touches before the pair; no touches
between rows, `:8020` killed after every row, AMD `:8010` untouched. Base is `~/mup13f/snap`
(mac/metal code = 8a90f573, tree identical to 718574b8 apart from docs), slice is
`~/m106f/snap`. Command: `~/m106/bat106.sh <tag> ~/m106/warm`.

| row | held / elastic GiB | UTC | q pre/mid/post/max | doc prefill 2337 ms → tok/s | doc pred ms | code pred ms |
|---|---:|---|---|---:|---:|---:|
| base `b1` | 141.54 / 343.31 | 05:17:02→05:17:13Z | 0/0/0/0 | 2591.51 → **901.79** | 3272.74 | 2400.91 |
| **slice `s1`** | 141.55 / 343.29 | 05:17:26→05:17:37Z | 0/0/0/0 | 2477.82 → **943.17** | 3273.44 | 2400.12 |
| base `b2` | 141.99 / 342.86 | 05:18:12→05:18:23Z | 0/0/0/0 | 2583.03 → **904.75** | 3272.65 | 2400.59 |
| **slice `s2`** | 141.56 / 343.29 | 05:18:36→05:18:47Z | 0/0/0/0 | 2476.74 → **943.58** | 3268.85 | 2398.30 |

Pair 1: **−113.68 ms (−4.39 %), +41.4 tok/s (+4.59 %)**. Pair 2: **−106.29 ms (−4.12 %),
+38.8 tok/s (+4.29 %)**. All rows `qpre=qmid=qpost=maxq=0` (samples 109/34/102/34, all
zeros), drafts identical (`doc 205/86`, `code 160/96`), no decode/code regression.

### Six contents (base and slice byte-identical)

- `29x37` 4 / `390e982518a50e280d8e2b535462ec1f`; `haiku` 87 /
  `b9744b105e723358c8b28c2b4e0405ca`; `17x23` 28 / `78fde286d6e432c45c766b7b08d46512`;
  `hello` 26 / `a771e39869e1d51f4502a605d202385f`; `code` 480 /
  `c2f6cbc45129cc5d1c841fc71514343d` (all five = m90).
- `doc` **393 / `1ac81e4fc297371aca248a33f43b4906`** (103's baseline, unchanged).

## Profile before/after (`~/m106/prof_after106.log` / `prof_after106_new.log`)

Before = base snapshot held 142.15 / 342.69 GiB (cold page cache: hello prompt 2420.9 ms,
doc 3356.2 ms, planes 760.4 ms). After = m106f snapshot held 141.57 / 343.28 GiB, run right
after the battery (warm page cache: hello 167.7 ms, doc 2518.2 ms, planes 73.1 ms). Because
the cache state differs the absolute totals are not comparable; the matched family delta is:

| family | before ms | after ms | delta |
|---|---:|---:|---:|
| `moe_gemm_ggml` | 970.6 | **859.1** | **−111.5 ms (−11.5 %)** |
| `gemm_nt_ggml` | 615.4 | 600.8 | −14.6 (no code change) |
| `attn_sparse_sink` | 423.4 | 423.7 | +0.3 |
| `gemm_nt` | 140.2 | 141.7 | +1.5 |
| `gemm_nt_f32` | 100.5 | 100.4 | −0.1 |
| `embed_lookup_planes` | 760.4 | 73.1 | memory-state (page cache) |
| `embed_lookup_ggml` | 93.4 | 59.4 | memory-state |
| table delta total | 3284.4 | 2436.5 | cache state + MoE |

The MoE drop (−11.5 %) matches the bench 1.15–1.17× and the paired battery's −4.2..−4.4 %
(a 29.6 % family × 11.5 % ≈ 3.4 % + run variance).

## Gate

- Code commit `4963b02d`: first gate failed only the known ccache `__FILE__` tests 72
  `text_test`, 88 `quant_test`, 90 `recipe_test` (4 objects incl. `front_test` rebuilt with
  `CCACHE_DISABLE=1`, 177/177 pass, no repo change); rerun gate **`c5f14c750bb65f53` PASS**
  (29.3 s, 3 steps: build-host, build-mac, smoke-mac `radiance-on-mac-ok`).
- Report/task/MEMORY commit `0b5bd915` final gate **`03c3e1bfe8582394` PASS** (33.6 s, 3 steps;
  build-host, build-mac, smoke-mac) — digest cited here by the following citation commit
  (pattern as 102/103). No merge.

## Risks / limits / next candidate

- The gain is conditional on skewed routing: with the uniform 36.5-row distribution the
  hybrid is only ~1.00× (no hurt; BM=64 for experts ≤16 wasted but branch picks 16/32).
  If routing flattens, gain shrinks toward zero; BM=64 path is unchanged.
- BM=16/32/64 are bit-identical to the old M=64 kernel on bench shapes (real counts +
  partial N + K=256/512) and on all six battery contents; no new text drift. The M=16/32
  cooperative layouts were probed on this M5; a different GPU would need the same
  `n/m` formula to hold (the layout is defined by MPP, same descriptor).
- Kbench fixtures only exercise the BM=64 branch (65 rows/expert); the narrow branches are
  covered by `~/m106/bench6.log` (host copy `~/.hermes/cache/scratch/m106/artifacts/`).
- Fresh profile ran at held ~142 (not the warm battery window); `embed_lookup_planes`
  760 → 73 ms is page cache, so only the MoE family delta is quoted.
- Next lever if another slice runs: `gemm_nt` 140.2 ms + `gemm_nt_f32` 100.5 ms are still
  warp-FMA (c4) kernels, not `matmul2d`: `dspark.fc` alone is 78.7 ms in one prefill call
  (`N=5120 K=15360 bf16`), indexer `q_b` 48.5 ms (`N=4096 K=1280`), router `N=384 K=5120`
  (`gemm_nt_f32`) 83.9 ms. A 64×128×32 bf16/float `matmul2d` dense path (like slice 93/100
  for ggml) would cut most of ~240 ms (~7 % of the doc prefill). `gemm_nt_ggml` 615 ms is
  already NAX 64×128 at ~50 TFLOP/s; attention 423 ms is NAX. omlx #5031 (MLX per-layer
  `mx.clear_cache` bounded pool) does not map: Radiance's Metal arena and BatchBuilder are
  allocated once (`core/runtime/arena.cpp`, `core/sched/batch.cpp`), no per-layer alloc/free.
- Stretch ≥1000 missed (best paired 943.58).

## Files

- `libr4d/r4d_ds41_ggml_i8.metal`, `libr4d/r4d_ds41_ggml_metal.mm` (comment)
- `docs/reports/106-prefill-next.md`, `tasks/106-prefill-next.md`
- `MEMORY.md` (one line)
