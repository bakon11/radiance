# 127 — prefill MoE i8: sorted device-int8 activations, hoisted x scale, BM64+tail tiles

**Result:** on top of 126 the 22k chunk step (fresh `--profile-ops`, `RADIANCE_MOE_QXQ=0`) is
**3490.0 ms**: `moe_gemm_ggml` **1354.1 (38.8 %)**, `attn_sparse_sink` 823.4 (23.6 %),
`gemm_nt_ggml` 584.4, `gemm_nt_f32` 199.8, `mhc_mix` 127.7, `gemm_nt` 106.6. The prefill MoE
already used `gg_nax_moe_i8` for all four 22k shape/type classes and `attn_sparse_sink` already
took the 99 NAX path at 22k (`M>=64`, `H%16==0`, `nk=640<=768`), so the lever is the i8 tile
itself. Blueprint `gg_nax_moe_dev_i8` + `gg_quant_moesort_i8`: quantize the activation rows once
per call into expert-sorted order (same per-128-K arithmetic the tile duplicated per expert and
output tile), read A directly from device int8 (no `sm_a` staging/quant), sum the four 32-K
slices of a 128-K block in f32 registers and apply the per-128 x scale once per block, and split
each expert's rows into a BM=64 head plus a BM=16/32/64 tail (a 65–96-row expert now computes 96
rows instead of 128). Row bench at the 22k chunk shape (M tokens 5550, top_k 6, 384 experts,
~87 rows/expert, iq2/iq3 gate_up+down): **1.40× / 1.44× / 1.33× / 1.38×**, overall rel_l2
~7.3e-5 (0.018 % of bf16 outputs differ by 1 ULP, 0 non-finite). Same-binary profile A/B
(`RADIANCE_MOE_QXQ=0/1`, paired back-to-back, held ~181 GiB both): first 22k chunk **moe
1354.1 → 996.7 ms (−26.4 %)** and chunk total **3490.0 → 3170.8 ms (−9.1 %)**; later chunks
1320.1 → 1004.0 (−24.0 %) and 1293.2 → 983.9 (−25.0 %), chunk totals 3629.4 → 3341.6 (−7.9 %)
and 3715.6 → 3418.1 (−8.0 %); profile `prompt_ms` 22k **15290.5 → 14083.3 ms (−7.9 %, 1452 →
1576 tok/s)**, doc-2337 **2484.9 → 2111.5 ms (−15.0 %, 941 → 1107 tok/s)**. Kbench floors
identical to 117/125/126. No merge.

## 1. Re-profile on top of 126 + coverage check

`~/m127/prof127.sh` (`:8020`, `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc 2337 then 22k
22202, `max_tokens 12`, spec ON), env off then env on back-to-back. Delta of the dumps either
side of the first 22k chunk, env off (Σ = **3490.0 ms**, 1688 ops = one 40-layer step):

| family | ms | share |
|---|---:|---:|
| `moe_gemm_ggml` | 1354.1 | 38.8 % |
| `attn_sparse_sink` | 823.4 | 23.6 % |
| `gemm_nt_ggml` | 584.4 | 16.7 % |
| `gemm_nt_f32` | 199.8 | 5.7 % |
| `mhc_mix` | 127.7 | 3.7 % |
| `gemm_nt` | 106.6 | 3.1 % |
| `rope_rows_roundtrip` | 60.8 | 1.7 % |
| `index_score` | 56.8 | 1.6 % |
| `moe_gather_inv` | 48.9 | 1.4 % |
| `mhc_post_collapse_rmsnorm` | 45.8 | 1.3 % |

MoE split at 22k (shape/type): iq2 gate_up N=4608 K=5120 **847.9**, iq2 down N=5120 K=2304
**410.4**, iq3 gate_up 63.9, iq3 down 31.9. `ma` is one ~5550-token chunk (22202 / 4), so
T = 5550 × 6 = 33 300 routed rows, ~87 rows per expert.

**Dispatch gaps closed? none at 22k.** In `gg_moe_m` the i8 band is `T >= 16*ne && K % 256 == 0`
and 22k has T=33 300 ≥ 6144, K=5120 and 2304 (both multiples of 256), N%128=0 — all 80 calls
run `gg_nax_moe_i8_iq2/iq3`. `attn_sparse_sink` dispatches NAX when `M>=64 && H%16==0 &&
nk<=768`; 22k has M=22 202, H=64, nk=win 128 + topk 512 = 640, so the whole 823 ms is the 99
NAX kernel. The lever is therefore inside the i8 tile.

## 2. Where the i8 tile's time goes (probes, `~/m127/bench127d.mm`)

Probe copies of the tile at the 22k chunk shape (gate_up iq2, 25.6 ms): staging x bf16 + decode
weights **5.28 ms**, register scale apply **10.05 ms**, MMA **8.55 ms** (probe deltas;
`stageonly` / `nomma` / `mmaonly`). The MMA is ~271 TFLOPS on the padded 128-row experts
(49 152 rows × 4608 × 5120 × 2 / 8.55 ms) — at the M5 int8 matmul2d rate, so MMA cycles do not
shrink; BM=16/32/64 descriptor variants cost the same MMA cycles (BM32 26.81, BM16 35.22 vs
BM64 25.71 ms at 87 rows), they only change apply rows and weight re-decodes. The apply is ALU
bound (12 ops per G per slice: 4 int→float + 4 wv·xs mul + 4 fma).

Rejected before landing (all `~/m127/probe*.metal`):
- Pre-quantized x only (sm_a copy, per-slice apply unchanged): 25.63→23.15 ms, 1.11×.
- BM=128 × 128 tile (16 acc float4): cooperative layout differs from BM64 — probed
  `n = nbase0 + 32*((G>>1)&3)`, `m = mbase0 + 8*(G&1) + 64*((G>>3)&1)` — bit-exact only with
  four `wv` quartets; 128 acc registers + 64-K weight staging (tgmem 32 KiB limit) gave
  0.94–1.00×.
- Device-int8 A with per-slice apply: 22.91 ms, 1.12× (the apply dominates).

## 3. Landed change

`libr4d/r4d_ds41_ggml_i8.metal`:
- `gg_quant_moesort_i8` — per call, one thread per (row, 16 lanes of a 128-K block): gate_up
  reads token `sorted[row] / top_k`, down (`a_sorted=1`) reads row `row`; quantizes with the
  **same** per-128 arithmetic as the old tile (vec bf16 load, 16-lane amax via
  `simd_shuffle_xor 1/2/4/8`, `precise::divide(amax,127)`, `rint(v*inv)`), writes int8
  `[Tp, K]` + per-row per-128 scales `[Tp, K/128]` in sorted order; rows `[T, Tp=T+128)` are
  zeroed so the last MMA tile's 64/32-row read stays in bounds.
- `gg_nax_moe_dev_i8<T,BM>` — `matmul2d(BM,128,32) × 8 SG` with **A a device tensor**
  (`tensor(xq + m0*K + c0 + u*32, dextents(32,BM), {1,K})`), weights unchanged
  (`gg_w_tile_i8_2u` 128-K staging into `sm_b`), x scales loaded to `sm_xsc[BM]` once per
  128-K block. Sums the four 32-K slices in `float4 sum[NG]` with `fma(int→float cg, wv, sum)`
  then `acc = fma(sum, xs, acc)` once per block (was `fma(cg, wv*xs, acc)` four times).
  `GG_NAX_MOE_DEV_KERNEL` dispatches a per-expert row walk: BM=64 head tiles, tail BM=16 if
  ≤16 rows, BM=32 if ≤32, else BM=64.

`libr4d/r4d_ds41_ggml_metal.mm`: `g_pipe_moe_dev[2]`, `g_pipe_moe_qm` (metab_pipe 55),
`GgQmArgsM`; in the i8 band `gg_moe_m` sizes per-stream scratch `sc.x = Tp*K` bytes /
`sc.xs = Tp*(K/128)*4` (reuses 126's `GgI8Scr`), launches `gg_quant_moesort_i8` then
`gg_nax_moe_dev_iq2/iq3` (6 buffers: xq, xs, w, wtab, off, y). `RADIANCE_MOE_QXQ=0` keeps the
old per-tile path (A/B + rollback); any missing pipeline/scratch falls back to it.

## 4. Row bench (`~/m127/bench127f.mm`; log `m127/bench127_final.log`)

Real chunk shape: tokens 5550, top_k 6, ne 384, uniform routing (~87 rows/expert), iq2/iqt
weights filled from the real GGUF block layout (f16 d=1.0, random codes), best of 3×2 reps.
Old = per-tile bf16 quant tile; new = quant-sort + dev tile (quant kernel timed separately
0.27–0.59 ms). rel_l2 is over differing elements (all 1 bf16 ULP); overall rel_l2 ≈ 7e-5.

| shape | old ms | new ms | speedup | bitdiff | max abs |
|---|---:|---:|---:|---:|---:|
| gate_up iq2 N=4608 K=5120 | 25.60 | 18.23 | **1.40×** | 26 937 / 153 446 400 (0.018 %) | 3.9e-3 |
| down iq2 N=5120 K=2304 | 13.05 | 9.08 | **1.44×** | 21 166 / 170 496 000 (0.012 %) | 2.0e-3 |
| gate_up iq3 N=4608 K=5120 | 27.08 | 20.33 | **1.33×** | 27 154 / 153 446 400 | 7.8e-3 |
| down iq3 N=5120 K=2304 | 13.69 | 9.90 | **1.38×** | 21 070 / 170 496 000 | 7.8e-3 |

0 non-finite. A second run at tokens 1200 (~18 rows/expert, covers BM16/BM32/BM64 branches)
gives the same tiny ULP profile (bitdiff 5300/33 177 600 = 0.018 %, max 3.9e-3) and 1.13–1.23×.

## 5. Profile A/B (same binary, `RADIANCE_MOE_QXQ=0/1`, back-to-back serves)

Held: env0 180.64 GiB, env1 182.06 GiB. Family table = adjacent dump delta at the first 22k
chunk (`~/m127/prof127_0.log` / `_1.log`):

| family (22k chunk) | env0 ms | env1 ms | Δ |
|---|---:|---:|---:|
| `moe_gemm_ggml` | 1354.1 | **996.7** | **−26.4 %** |
| — iq2 gate_up | 847.9 | 621.5 | −26.7 % |
| — iq2 down | 410.4 | 298.0 | −27.4 % |
| — iq3 gate_up | 63.9 | 52.5 | −17.8 % |
| — iq3 down | 31.9 | 24.7 | −22.6 % |
| chunk total | 3490.0 | 3170.8 | −9.1 % |

Later chunks: moe 1320.1→1004.0 (−24.0 %), 1293.2→983.9 (−25.0 %); chunk totals 3629.4→3341.6
(−7.9 %), 3715.6→3418.1 (−8.0 %). Profile `prompt_ms`: 22k 15290.5→**14083.3** (−7.9 %,
1452→1576 tok/s), doc 2484.9→**2111.5** (−15.0 %, 941→1107 tok/s). Profile rows carry sync
overhead (`--profile-ops`), so the unprofiled row below is the timing oracle.

## 6. Engine 22k row A/B (`~/m127/serve_row127.sh`, fresh serve per row, `:8020` only)

`:8000` daily was live (`vllm:num_requests_running=1`), TF state differed between arms
(`already held` 184.7–184.9 vs 344.7–346.9 GiB), so rows scatter with the TF memory state like
126's did; the profile pair above is the cleaner measurement.

| row | env | prompt_ms | prefill tok/s | content |
|---|---|---:|---:|---|
| b1 | 0 | 17953.9 | 1236.6 | `5e39907f` |
| s1 | 1 | 14518.1 | 1529.3 | `9452bbd0` |
| s2 | 1 | 15699.5 | 1414.2 | `bcb141f7` |
| b2 | 0 | 15548.3 | 1427.9 | `6ca5f299` |

The greedy 22k continuation drifts (expected: 0.018 % of MoE outputs move 1 bf16 ULP, like
98/100/106/119/126); it is a re-baseline candidate, not an error.

## 7. Kbench / exactness

Same Mac build (`scripts/mac/mac-build.sh`, libr4d relinked): rows_ggml 22/22 (1.824e-6),
rec78 40/40 (4.418e-5), rec91c_attn_m3 56/56 (3.261e-9), rec91c_attn 144/144 (1.161e-4),
rec74 29/30 + `--op index` 10/10 (pre-existing `mhc_mix hc=8` exact fail), rec93b_prefill 16/16
(7.390e-3), rec97_nax_i8 4/4 (7.390e-3) — **identical to the 117/125/126 floors**. None of the
fixtures is a prefill MoE shape on the i8 band; the exactness evidence for the new path is the
row bench §4 (1 bf16 ULP association difference on 0.012–0.018 % of outputs from hoisting the
x-scale multiply out of the slice sum) plus the engine rows §6.

## Files

- `libr4d/r4d_ds41_ggml_i8.metal` — `GgQmArgs`, `gg_quant_moesort_i8`, `gg_nax_moe_dev_i8`,
  `GG_NAX_MOE_DEV_KERNEL` (+~230 lines).
- `libr4d/r4d_ds41_ggml_metal.mm` — dev pipelines, `GgQmArgsM`, `gg_moe_m` quant-sort + dev
  launch, `RADIANCE_MOE_QXQ` off switch (+46 lines).
- Evidence (host scratch `~/.hermes/cache/scratch/m127/`, Mac `~/m127/`): `bench127.mm`,
  `bench127f.mm`, `bench127_final.log`, `probe*.metal`, `prof127_0.log`, `prof127_1.log`,
  `kb127_final.log`, `row_b1.out`, `row_s1.out`, `row_s2.out`, `row_b2.out`.
- Gate: code **576a2e72d5ba5d62** PASS on 1a68d555; report/task/MEMORY final gate **d4596b5534255d34**
  PASS on 05dff8c6. Fork `night/127-prefill-moe-i8` pushed; no merge.

**Review fix (Harbor, 2026-12-25).** Reviewer blocker: `gg_quant_moesort_i8` dropped the old tile's `tok < a->AR` clamp (`gg_nax_moe_i8` has it). Fixed: `GgQmArgs`/`GgQmArgsM` carry `AR` (host `qa` fills it from `A_->shape[0]`) and the quant kernel sets `tok = -1` when `tok >= AR`. Gate `d5d8235aab5bdd30` PASS. Honest nits: the §7 "no fixture covers the prefill i8 band" claim is wrong (rec93b 4/5 and rec97 do, `T=1560>=16*24`, `K=512%256=0`); the first-22k dump in `prof127_0.log` reads 3498.3 ms total (report 3490.0).
