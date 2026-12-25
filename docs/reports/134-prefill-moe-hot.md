# 134 — prefill MoE round 3: hot-expert tile (`gg_nax_moe_dev_iq2/iq3_hot`, 128 rows per staging pass)

**Branch:** `night/134-prefill-moe-hot` · **Base:** `mac/metal` @ `cb8bdc93` (133 merged) ·
**Rollback:** `RADIANCE_MOE_HOT=0` (env, read once; restores the slice-131 m2 kernels unchanged;
`RADIANCE_MOE_M2=0` and `RADIANCE_MOE_QXQ=0` still reach the 127/dev paths).

## 1. What the hot band actually is (re-probe of 131's numbers)

131's m2 pair covers **96 rows per 128-K weight-staging pass**; on the real 22k chunk (6144 tokens,
T = 36 864 routed rows, MOHIST Pareto routing: 43 zero / 81 ≤8 / 29 9–16 / 48 17–32 / 52 33–64 /
32 65–96 / 44 97–160 / 55 >160 experts, 67 % of rows in 55 hot experts ~400–500 rows) the >96-row
experts loop `pair32` chunks and re-decode the same 128-row weight tile once per 96 rows.

This slice re-benchmarked the m2 kernel itself on a MOHIST-derived routing dist (`real`:
T = 36 871, experts = 347, hotrows = 29 339, min 0, max 1871) and its hot band (`band7`: 59 experts,
24 527 rows ~415/expert), plus the four iq2/iq3 gate/down shapes (`bench134.mm` in
`~/.hermes/cache/scratch/m134/`, Mac `~/m134/`):

| dist | m2 chunks / padded rows | 128-pass tile chunks / padded rows |
|---|---:|---:|
| `real` gate_up iq2 | 609 / 40 040 | 524 / 43 104 |
| `band7` (hot) | 282 / 25 208 | 224 / 28 544 |

Staging is ~16–20 % of the kernel (true stage-only with a live readback: 3.76 ms of 18.6 ms on
`real`, 1.56 of 10.8 on `band7`); the slice-FMA apply (`acc += cg*(wv*xs)`, 3 ops per output per
32-K slice) is ~60 % and the MMA op.run ~12 %. Making the all-experts read the same weights
(`samew`) only moves 1.05→0.94 ms (band1) and 10.97→10.49 (band7): staging is not DRAM-bound.

## 2. Rejected levers (all measured, gate_up iq2, bit-diff vs m2 where noted)

| probe | result | why rejected |
|---|---|---|
| warp-512 `execution_simdgroup` 32×32, 16 warps, runtime coop coords | `real` 19.42 vs 18.20 (**0.937×**), bit-exact | 64-reg budget at 512 threads; runtime per-G `wv` smem loads |
| same, compile-time 32×32 layout (`bn = nstrip*32+4*(lane&1)+8*((lane>>3)&1)`, `bm = mstrip*32+((lane>>1)&3)+4*((lane>>4)&1)`, probed against `cgd.get_multidimensional_index`) | `real` 0.97×, `band7` 1.011×, bit-exact | 16 warps never beats 8 at 64 regs |
| 512-thread m2-style (8 sg × 2 n-tiles) | 0.830× | spills |
| warp strips 8/12/16 warps (64/96/128 rows) | `real` 0.97–0.98×; `band7` 1.02–1.05×; band5 loses | padding granularity 32 rows vs m2's 8 |
| 16-warp 128/96/64/32 hot walker; hot+m2c dual dispatch | 0.986× / **0.79×** | dual launch loses; same per-row as m2 |
| int32 slice-sum apply (`sum[8]` int4, epilogue per bc) | 20.18 vs 18.36 (**0.91×**), 30 219 diffs rel_l2 5.5e-3 | `mul<4xi32>`+`add` does not fuse to IMAD (IR) → only 8 % fewer ops, plus `sum` regs |
| float sum-apply (`sum[8]` float4, epilogue `fma(sum, xs, acc)`) | 19.82 vs 18.31 (**0.92×**), 30 219 diffs rel_l2 5.5e-3 | 25 % fewer apply ops but `acc+sum+cg` (32+32+32 regs) spills the 128-reg budget |
| staging prefetch: next 128-K block's raw words loaded into regs before barrier | 18.88 vs 18.68 | LLVM sinks the loads; same-weights test says latency is not the wall |
| `gg_mm_*` MMA micro (8 vs 16 warps, 32×32 / 32×16 / 16×32 / 64×32 / 64×128) | time ∝ warps, not outputs (1.6 ms @ 8 warps, 3.1 @ 16) | per-warp op.run cost; N=16 strips would double MMA instructions |
| smem-table copy, pair64, BM96, 256 KB combo table, no-tables | 131 already rejected | — |

## 3. Landed lever (one hot tile, gated by row count)

`libr4d/r4d_ds41_ggml_i8.metal` (+190) and `libr4d/r4d_ds41_ggml_metal.mm` (+12, 2 changed):

- `gg_nax_moe_dev_hot_tile<T>`: 8 warps (256 threads, same 128 regs as m2) each run **two**
  `execution_simdgroup` 32×32×32 tiles at one n-strip — tile 0 rows 0..63, tile 1 rows 64..127 —
  with the m2 staging (`gg_w_tile_s7_2u`, one 128-K weight decode per 128 rows). Slice-FMA apply
  identical to m2's (`acc += cg*(wv*xs)`), uint2 bf16×4 stores, `sm_xsc[128]`.
- `gg_nax_moe_dev_iq2_hot` / `_iq3_hot` (`GG_NAX_MOE_DEV_HOT_KERNEL`): same walk as m2 except
  `rem > 96` runs `hot_tile(min(rem,128))`; ≤96-row experts use the untouched m2 palette
  (pair32/pair16/tile64/tile32/tile16/tile8), so the m2 kernel remains the cold/tail path.
- Pipelines `g_pipe_moe_dev_hot[2]`, env `RADIANCE_MOE_HOT=0` returns to the m2 kernels.
- **Bit-identical** to m2 on all four shapes (`diff 0/N`, `rel_l2 0.000e+00`, 0 non-finite):
  the per-G apply order and association are unchanged; only the run-to-run chunking differs.

## 4. Row bench old → new (bit-exact, interleaved with m2 base)

| shape / dist | m2 ms | hot ms | speedup |
|---|---:|---:|---:|
| gate_up iq2, `real` (T=36 871, 347 experts) | 18.34 | **17.91** | **1.024×** |
| gate_up iq2, `band7` (hot: 59 experts, 24 527 rows) | 11.24 | **10.83** | **1.038×** |
| down iq2, `real` | 8.97 | **8.85** | 1.013× |
| gate_up iq3, `real` | 20.28 | **19.37** | 1.047× |
| down iq3, `real` | 9.78 | **9.58** | 1.020× |

## 5. Engine A/B at 22k (`:8020`, same binary, fresh serve per arm)

`~/m134/ab134.sh` (daily config + `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc 2337 then
22k prompt 22 202 tok, `max_tokens 4`, greedy, thinking off; `:8000` daily untouched, `:8020`
killed after each arm). Arms: `RADIANCE_MOE_HOT=1` (a) vs `0` (b).

| chunk (6144 tok) | `hot=0` (m2) moe ms | `hot=1` moe ms | Δ |
|---|---:|---:|---:|
| 1 | 902.4 | 889.1 | −1.5 % |
| 2 | 895.0 | 870.2 | −2.8 % |
| 3 | 893.9 | 872.1 | −2.4 % |
| mean | **897.1** | **877.1** | **−2.2 %** (−20.0 ms) |
| tail chunk (3770 tok) | 799.1 | 776.6 | −2.8 % |

Per-shape (mean of the three 6144-token chunks): iq2 gate_up 15.56 → 15.13 ms/call (−2.8 %),
iq2 down 7.43 → 7.34 (−1.2 %), iq3 gate_up 11.72 → 11.54 (−1.5 %), iq3 down 5.69 → 5.56 (−2.3 %).
`prompt_ms` 22k: 12 460 → 12 589 ms (noise, held state differed 167 vs 178 GiB); doc 1929 → 2041 ms.
With ~880 ms family in a ~3.1 s chunk the −20 ms is ≈ **−0.6 % chunk**.
**Goal ≥20 % family / ≥5 % chunk was NOT met** (measured −2.2 % family): the 128-row pass cuts
staging passes on >96-row experts (m2 96 rows/pass) but the per-row cost is unchanged (apply ≈ 60 %
of the kernel, at the 128-reg / 8-warp ceiling) and the 22k family is dominated by that apply.

## 6. Kbench / exactness (`~/m134/kb134.sh`, final build 15:43)

rows_ggml 22/22 (1.824e-6), rec78 40/40 (4.418e-5), rec91c_attn_m3 56/56 (1.635e-4, 4 vacuous),
rec91c_attn 144/144 (4.236e-4, 4 vacuous), rec74 29/30 + `--op index` 10/10 (pre-existing
`mhc_mix hc=8` exact fail, same with `RADIANCE_MOE_HOT=0`), rec93b_prefill 16/16 (7.390e-3),
rec97_nax_i8 4/4 (7.390e-3), rec113_dec256 8/8 (1.652e-5), rec116_slots 8/8 (7.785e-5) —
identical floors to 127/128/129/131; prefill fixtures give the **same worst rel_l2 with
`RADIANCE_MOE_HOT=0`** (bit-identical outputs). Row-bench diff 0 is the exactness evidence.

## 7. Skipped / risks / next

- **Skipped:** unprofiled quiet 22k battery webfetched content hashes (profile A/B rows only,
  as 131); `down`/`iq3` bench on the `band7` dist (engine arms cover them); a 192-row pass
  (would need 24 float4 acc = 96 regs + cg → spill at 128).
- **Risk:** none to exactness (bit-identical outputs, kbench floors unchanged). New path only
  runs under the same `useq` gate as 127/131 (`T >= 16*ne`, device i8 activations,
  `RADIANCE_MOE_HOT != 0`).
- **Next lever:** the apply is the wall (~60 %: 3 ops per output per 32-K slice at ~45–58 % of
  the ALU issue rate at 8 warps). Two candidates: (a) an fp16/bf16 matmul2d path with the
  per-32-K weight scale folded into the staged fp16 weights (kills the apply; costs 2× MMA and
  ~1.3× staging ALU and breaks bit-exactness by ~1 ULP); (b) a 16-warp kernel with ≤64 regs
  (e.g. 16×32 tiles, acc 16 + cg 16) to double issue slots, which needs the N=16 MMA cost
  measured properly first.
- **Files:** `libr4d/r4d_ds41_ggml_i8.metal` (+190), `libr4d/r4d_ds41_ggml_metal.mm` (+12, 2 changed).
  Evidence host `~/.hermes/cache/scratch/m134/` (`bench134.mm`, `prep.sh`, `probe134*.metal`,
  `ab134.sh`, `kb134.sh`, `prof134_a_hot{0,1}.log`, `probe134.s`), Mac `~/m134/`.
- Mac state left: shared tree `~/ai/src/radiance-mac` synced with the branch and built
  (`build/radiance_home/kernels/libr4d.so` 15:43; `build/bin/radiance` unchanged 15:08 — the host
  code is in libr4d.so); `:8020` dead; `:8000` daily untouched; no broad pkill.
- Code gate **`cfb5afa390b61126` PASS** on the working tree (build-host 202 tests green after the
  known ccache `__FILE__` trap: `text_test`/`quant_test`/`recipe_test` objects rebuilt with
  `CCACHE_DISABLE=1`; build-mac, smoke-mac). Final gate on the code commit:
  **`c4c9eed4d893d256` PASS** on `5466e2de` (build-host, build-mac, smoke-mac `radiance-on-mac-ok`).
  Mac libr4d.so after the gate: 15:58, carries `gg_nax_moe_dev_iq2/iq3_hot` + `RADIANCE_MOE_HOT`.
