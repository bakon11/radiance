# 135 — prefill dense: one 128-K W4A8 block (per-128 scales, K=128 int8 MMA, one apply per block)

**Result:** fresh `--profile-ops` 22k chunk on the 135 base is 2807.3 ms with **`gemm_nt_ggml`
590.8 ms (21.0 %)**; the family is the slice-126 dense W4A8 band (`gg_nax_dense_i8`, BM64×BN128,
BK32) over 15 shapes, and a row-bench probe at the chunk shape (M=6144) puts **~70–75 % of the
gemm in the scale apply, not the MMA** (`vmmaonly`: q_b q6 3.708 → 0.920 ms, out_b 5.093 → 1.230).
A bit-exact hoist of the duplicate `xs` loads is only 1.05–1.19×; the apply does four `cvt`+`mul`+
`fma` rounds per 128-K because the slice-126 scales are per 32 K. Landed in
`libr4d/r4d_ds41_ggml{,_i8}.metal` + `_metal.mm`: **128-K block W4A8** — quantize x and unpack w
with one symmetric scale per 128-K block (`gg_quant_x_i8_128`, `gg_unpack_i8_128_q8/q5/q6`), then
one **K=128 int8 `matmul2d`** per block (`gg_nax_dense_i8_q128`): the cooperative int32 destination
is already the four-slice sum, so the register apply runs **once per 128 K instead of four times**
(4× fewer applies, 4× fewer `cvt`s, no accumulate calls). Row bench (M=6144, old→new chain, real
pitches): **`5120×8192 q6` 5.406 → 3.199 ms (1.69×), `32768×1280 q6` 3.901 → 2.833 (1.38×),
`1024×4096 q6` 0.587 → 0.406 (1.45×), `4608×5120 q6` 2.809 → 1.813 (1.55×), `25600×6144 q6`
20.389 → 13.080 (1.56×)**, q8 1.40–1.51×, `kv` 1.29–1.31×; non-finite 0 on every shape. Accuracy:
not bit-exact to the per-32 path (`rel_l2` 8.03e-3 vs slice-126; **7.49e-3 vs the half-NAX
reference**, slice-126 was 6.30e-3; q5 7.32e-3 vs 5.87e-3, q8 5.89e-3 vs 4.49e-3). Same-binary
profile A/B (`RADIANCE_DENSE_K128=0/1`, `:8020`, doc then 22k, two pairs): **`gemm_nt_ggml`
590.8 / 594.0 → 388.1 / 391.1 ms (−34.3 / −34.2 %)**, chunk (first 22k chunk) 2807.3 / 2969.9 →
2605.8 / 2762.1 ms (**−7.2 / −7.0 %**; per-shape engine old→new agrees: 5120×8192 q6 123.4→73.3,
32768×1280 q6 92.9→66.9, 1024×4096 q6 99.3→67.7), `prompt_ms` 22k 12444.0 → 11621.5 (**−6.61 %**,
spec-off row 12182.0 → 11391.2, −6.49 %). `RADIANCE_DENSE_K128=0` runs slice-126's kernel unchanged
(rollback). Kbench: same floors as 131 (rows_ggml 22/22, rec78 40/40, rec91c 56/56 + 144/144, rec74
29/30 pre-existing, rec93b 16/16, rec97 4/4); no fixture hits dense W4A8 (N=200), so the row bench
is the exactness oracle. No merge.

## 1. Re-profile at the tip (135 base `cb8bdc93` + task commit `41556371`)

Same configuration as 126/128: `deploy/mac/mac-daily.yaml` on `:8020` (`profile-ops: true`,
`RADIANCE_PROFILE_EVERY=1`), doc (2337 prompt tokens) then 22k (22202), `max_tokens 4`, spec ON;
`~/m135/prof135.sh` (`prof135_a0.log` = rollback arm `RADIANCE_DENSE_K128=0`). Delta of the
profile dumps either side of the first 22k chunk: Σ **2807.3 ms**, 40 layers, 4 chunks per prompt;
rows carry profiling sync overhead, ranking only.

`moe_gemm_ggml` 918.5 (32.7 %), **`gemm_nt_ggml` 590.8 (21.0 %)**, `attn_sparse_sink` 585.6
(20.9 %), `gemm_nt_f32` 197.1 (7.0 %), `mhc_mix` 123.9, `gemm_nt` 100.3.

Dense family by shape/pitch in that chunk (`gemm_nt_ggml` = W4A8 for q8/q5/q6 shapes; the bf16/
f32 NAX path is `gemm_nt_f32`/`gemm_nt` and untouched):

| shape (N×K) / type | calls | old ms | share | new ms (b1) | speedup |
|---|---:|---:|---:|---:|---:|
| 5120×8192 q6_K | 27 | 123.41 | 20.9 % | 73.30 | 1.683× |
| 1024×4096 q6_K | 216 | 99.34 | 16.8 % | 67.68 | 1.468× |
| 32768×1280 q6_K | 27 | 92.88 | 15.7 % | 66.90 | 1.388× |
| 4608×5120 q6_K | 27 | 53.87 | 9.1 % | 34.42 | 1.565× |
| 25600×6144 q6_K (engram) | 2 | 40.64 | 6.9 % | 26.03 | 1.561× |
| 5120×8192 q5_K | 13 | 30.94 | 5.2 % | 18.53 | 1.670× |
| 1024×4096 q5_K | 104 | 26.31 | 4.5 % | 18.11 | 1.453× |
| 1280×5120 q6_K (q_a) | 27 | 24.95 | 4.2 % | 16.71 | 1.494× |
| 4608×5120 q8_0 | 13 | 24.18 | 4.1 % | 15.80 | 1.530× |
| 5120×2304 q6_K | 27 | 23.78 | 4.0 % | 16.09 | 1.478× |
| 32768×1280 q5_K | 13 | 23.07 | 3.9 % | 15.66 | 1.473× |
| 5120×2304 q8_0 | 13 | 10.60 | 1.8 % | 7.34 | 1.445× |
| 512×5120 q6_K (kv) | 27 | 9.14 | 1.5 % | 6.77 | 1.350× |
| 1280×5120 q5_K | 13 | 5.44 | 0.9 % | 3.30 | 1.648× |
| 512×5120 q5_K | 13 | 2.23 | 0.4 % | 1.43 | 1.558× |
| **total** | | **590.8** | 100 % | **388.1** | **1.523×** |

Full rows (20 calls, M=6144) vs CED decoder band rows (20 calls, M≈2576) share the pitch; band
speedups from `BENCH_M=2576` are a little lower on the large-N shapes (q_b 1.42×, out_b 1.64×,
wo_a 1.41×, shexp_up 1.54×, shexp_dn 1.44×, q_a 1.56×, kv 1.42×), which is why the engine family
gain (−34.3 %) sits just under the M=6144 row-bench average (1.52×).

## 2. Probe: where the 590.8 ms goes (`~/m135/bench135.mm`, `probe_add135.metal`)

A standalone Metal harness (old `gg_nax_dense_i8` + unpack + quant from the production `.metal`,
same real x/w strides as the shape rows; M=6144; best of 4×4 command buffers; compares bitdiff,
rel_l2, non-finites vs the slice-126 W4A8 output, and optionally vs the old half-NAX kernels
`BENCH_OLD=1`). Baseline split, q6:

| shape | quant ms | unpack ms | gemm ms | chain ms | apply share (gemm − MMA-only) |
|---|---:|---:|---:|---:|---:|
| q_b (32768×1280) | 0.061 | 0.201 | 3.708 | 3.901 | 2.79 ms / 75 % (vmmaonly 0.920) |
| out_b (5120×8192) | 0.192 | 0.202 | 5.093 | 5.406 | 3.86 ms / 76 % (vmmaonly 1.230) |
| wo_a (1024×4096) | 0.092 | 0.053 | 0.507 | 0.587 | 0.35 ms / 69 % (vmmaonly 0.155) |
| shexp_up (4608×5120) | 0.111 | 0.131 | 2.564 | 2.809 | |
| engram (25600×6144) | 0.134 | 0.630 | 19.665 | 20.389 | |

So the kernel is not MMA-bound: the register apply (`cvt` int32→f32, `wv*xs`, `fma`, 12 ops per
`G` per 32-K slice) is the band. Probe variants at M=6144 (chain speedup vs baseline; accuracy vs
slice-126 output):

- **vhoist** (load the 4 distinct `xs` once per slice instead of 8): bit-exact, q_b 1.050×,
  out_b 1.194×, wo_a 1.101× — real but only ~10 % family-weighted.
- vpipe (double-buffer cg) 0.77–0.92×, vbm128 0.43–0.58× (register spill), vbm32 ~1× — rejected.
- **vsum128** (x scale per 128 K, sum 4 slices in registers then one `xs` multiply): x-only
  accuracy rel_l2 5.5e-3 vs slice-126 (6.62e-3 vs old half), q_b 1.14×, out_b 1.44×, wo_a 1.24×,
  engram 1.32×; predicted family −20.8 % (marginal). `vq128acc*` (K=32 ×4 accumulate into one
  cg) is no faster (1.13–1.35×) and changes w too: 8.0e-3.
- **vq128k128** (per-128 x+w scales, **one `matmul2d_descriptor(64,128,128)`** per block, no
  accumulate): q_b 1.377×, out_b 1.690×, wo_a 1.447×, engram 1.559×, shexp 1.4–1.55×; rel_l2
  8.03e-3 vs slice-126 and **7.49e-3 vs old half**; non-finites 0. Chosen: K=128 is a legal
  int8 descriptor (`K % 16 == 0`, `haveScales=false` → int32 destination; float destination is
  rejected by MPP for unscaled integer operands — probed), it cuts the apply 4× (not 25 % like
  sum128), removes the zeroed `sum[8]` register array, and needs no int32 accumulate calls.
  K=128 also gives the widest speedup across all 15 shapes and makes the result less sensitive
  to the per-shape 128-K span.

Band M=2576 probe for vq128k128: q_b q6 1.420×, out_b q5 1.637×, wo_a q5 1.412×, shexp_up q6
1.536×, shexp_dn q6 1.444×, q_a q6 1.563×, kv q6 1.418× — no cliff at band rows.

## 3. Lever: 128-K block W4A8

`libr4d/r4d_ds41_ggml.metal`:

- **`gg_unpack_i8_128_q5/q6`** (`GG_UNPACK128_KERNEL`): thread per (n, 128-K block), loads the
  four 32-K units (one per `h`/`up`) and writes 128 contiguous int8 codes + one `float`
  `ws[B*N+n]` (layout `ws[ns4][N]`). Two-pass (amax then quantize), same `char4` store path as
  slice-126.
- **`gg_unpack_i8_128_q8`**: four q8_0 blocks (`f16 d` at +0, int8 codes at +2..33, 34 B each)
  → one symmetric-scale int8 128-block; `rel_l2` 5.89e-3 vs old half (baseline q8 4.49e-3).

`libr4d/r4d_ds41_ggml_i8.metal`:

- **`gg_quant_x_i8_128`**: 256 threads, 16 rows of a 128-K block per TG (`row=tg.y*16+tid>>4`,
  `l16=tid&15`, 8 values/lane); 16-lane `simd_shuffle_xor` amax, symmetric scale `xs[row*ns4+B]`,
  `char4` code store; odd align fallback like the per-32 kernel.
- **`gg_nax_dense_i8_q128`**: same `64×128` tile, `execution_simdgroups<8>`, layout and
  `GG_D8_STORE` mapping as the old kernel; `matmul2d_descriptor(64, 128, 128, false, true, false,
  mode::multiply)` + int32 cooperative tensor; per 128-K block: `op.run(tA,tB,cg)`, then
  `acc[G] = fma(float4(cg...), wv * xs, acc[G])` — one `cvt`/`mul`/`fma` per `G` per block
  (4 ops/output/32-K slice in the old kernel → 1). `wv` from `ws[B*N+n0+nbase]`, `xs` from
  `xs[(m0+mbase)*ns4+B]`, one `float4` pair per block.

`libr4d/r4d_ds41_ggml_metal.mm`:

- `g_pipe_qx128`, `g_pipe_dense_i8_q128`, `g_pipe_unp128[3]` created in `metal_init` next to the
  slice-126 pipes.
- `gg_dense_i8_m`: when `RADIANCE_DENSE_K128` is not `0` (and the new pipes exist), allocates the
  same scratch (`gg_i8_buf` with `ns4=K/128`), launches quant (`grid ns4, Mp/16`, tpt 256),
  unpack (`grid ceil(N*ns4/256)`, tpt 256), then `gg_nax_dense_i8_q128` (`grid ceil(M/64),
  ceil(N/128)`, tpt 256) with `GgMatArgs`; otherwise falls through to the unchanged slice-126
  path. Gate is unchanged (`K % 128 == 0`, `N % 128 == 0`, `ty 0..2`).
- **Rollback knob: `RADIANCE_DENSE_K128=0`** restores slice-126's `gg_quant_x_i8`,
  `gg_unpack_i8_q*`, `gg_nax_dense_i8` (all still present); `RADIANCE_DENSE_I8=0` still disables
  the whole W4A8 band. Read once per process.

Row bench old→new at M=6144 (final landed kernel `gg_nax_dense_i8_q128` against slice-126
baseline; `bench135_final.log`): chain speedups 1.29–1.70× on every shape (table in §1); gemm
alone 1.31–1.72×; `bitdiff` nonzero by design and `rel_l2` 7.71–8.04e-3 vs baseline, **7.32–7.49e-3
vs old half (q6 7.49e-3 vs base 6.30e-3; q5 7.32–7.38e-3 vs 5.84–5.89e-3; q8 5.89–5.90e-3 vs
4.49e-3)**, max abs 24–384 on outputs O(1e3), non-finite 0.

## 4. Quiet engine A/B (`:8020`, doc then 22k)

`~/m135/prof135.sh TAG ENV` = daily yaml on `:8020`, `profile-ops: true`,
`RADIANCE_PROFILE_EVERY=1`, doc 2337 then 22k 22202, `max_tokens 4`, spec ON, `qwatch.py` on the
daily `:8000` metrics throughout. `:8000` (pid 29421) untouched: max `requests_running` 0.0,
`nonzero_samples` 0 in every arm; `:8020` killed after every arm.

| pair | arm | dense `gemm_nt_ggml` ms | chunk total ms (chunk1/2/3) | 22k `prompt_ms` | doc `prompt_ms` |
|---|---|---:|---:|---:|---:|
| a0/b1 | `K128=0` | 590.8 / 582.5 / 582.1 | 2807.3 / 2964.4 / 3056.2 | 12443.98 | 1929.58 |
| | `K128=1` | **388.1 / 379.6 / 379.8 (−34.3 %)** | **2605.8 / 2752.5 / 2848.0 (−7.2 / −7.2 / −6.8 %)** | **11621.49 (−6.61 %)** | **1811.59 (−6.11 %)** |
| c0/d1 | `K128=0` | 594.0 / 586.3 / 587.1 | 4374.8* / 2969.9 / 3069.3 | 14343.31* | 1954.76 |
| | `K128=1` | **391.1 / 382.9 / 382.4 (−34.2 %)** | **2608.6 / 2762.1 / 2859.9 (−6.9 avg)** | 11643.49 | 3822.27* |

*`c0` chunk1 total and 22k `prompt_ms` carry a one-off `token_map` 1524.6 ms row (known profile
noise; dense row 594.0 is normal); `d1` doc 3822 ms is a cold first-request outlier. Dense rows
and chunks 2/3 agree between pairs and with the row bench.

Unprofiled quiet row pairs (same daily yaml, no profile-ops, doc 16 then 22k 16; `row135.sh`):

- spec ON (`r0/r1`): 22k `prompt_ms` 12408.77 → 11619.18 (**−6.36 %**); doc 16-token output
  identical across arms (md5 `60676ab8`, len 52; `r0` doc `prompt_ms` 3938 is a cold first-request
  outlier vs `r1` 1818), 22k 16-token differs (md5 `9d521f1f` len 87 → `cf66e1d6` len 82; known
  spec-ON per-boot variance from 132, not attributable to this kernel).
- **spec OFF** (`s0/s1`, `SPECOFF=1`): 22k `prompt_ms` 12181.95 → 11391.17 (**−6.49 %**),
  doc and 22k 16-token continuations **byte-identical across arms** (`60676ab8` / `17b28504`);
  doc prompt_ms 3357/3239 (cold first request), predicted_ms 648.10 → 642.00.

Exactness statement: the new dense path is an approximate W4A8 band (like 126): not bit-identical
to per-32; in the greedy spec-OFF check it produces the same bytes as the per-32 arm, and doc
16-token output is identical in both modes; spec-ON 22k is non-deterministic per boot already.

## 5. Kbench / exactness

Same Mac build (`cmake ... -DRAD_WITH_METAL=ON; make -C build -j8 -k`, `libr4d.so` relinked,
`bin/radiance` relinked; `~/m135/kb135.sh`, log `m135/kb135_final.log`):

- rows_ggml 22/22 (1.824e-06), rec78 40/40 (4.418e-05), rec91c_attn_m3 56/56 (1.635e-04),
  rec91c_attn 144/144 (4.236e-04), rec74 29/30 + `--op index` 10/10 (pre-existing
  `mhc_mix hc=8` exact fail, 2.520e-03), rec93b_prefill 16/16 (7.390e-03), rec97_nax_i8 4/4
  (7.390e-03), rec113_dec256 8/8 (1.652e-05), rec116_slots 8/8 (7.785e-05).
- No kbench fixture exercises dense W4A8 (fixtures are N=200 so the `N % 128 == 0` gate keeps the
  old half NAX path); same gap as 126. The row bench is the exactness/perf oracle for this band.
- All kbench results are identical between `RADIANCE_DENSE_K128=0` and `1` (no fixture hits the
  band).

## Files

- `libr4d/r4d_ds41_ggml.metal` — `GG_UNPACK128_KERNEL` (`gg_unpack_i8_128_q5/q6`),
  `gg_unpack_i8_128_q8` (+~95 lines).
- `libr4d/r4d_ds41_ggml_i8.metal` — `gg_quant_x_i8_128`, `gg_nax_dense_i8_q128` (+~125 lines).
- `libr4d/r4d_ds41_ggml_metal.mm` — `g_pipe_qx128`, `g_pipe_dense_i8_q128`, `g_pipe_unp128[3]`,
  `gg_dense_k128_on()`, 128-K branch in `gg_dense_i8_m` (+~55 lines).
- Evidence (host `~/.hermes/cache/scratch/m135/`, Mac `~/m135/`): `bench135.mm`,
  `bench135_{subset1,subset2,subset3,all,band,k128,k128_band,q8,oldref,final}.log`,
  `probe_add135.metal`, `probe_ggml_part.metal`, `probe_ggml_q8.metal`, `prof135.sh`,
  `row135.sh`, `kb135.sh`, `prof135_{a0,b1,c0,d1}.log`, `row135_{r01,s01}.out`,
  `kb135_final.log`, `~/.hermes/cache/pruned/` logs.
- Gate: **`19a8aead2738c77d` PASS** on the working tree (= commit `4a02effe` content; docs placeholder
  update follow-up only). Fork `night/135-prefill-dense` pushed; no merge.

## Skipped / risks

- Accuracy trade: per-128 x+w scales cost ~19 % more `rel_l2` vs the old half path
  (6.30e-3 → 7.49e-3 q6; 4.49e-3 → 5.89e-3 q8); it is documented and the greedy spec-OFF output
  is byte-identical, but spec-ON 22k continuations differ per boot (already true on 132).
- K=128 requires `K % 128 == 0`; all 15 dense shapes satisfy it; the gate still falls back to the
  slice-126 per-32 path for other `K` (and `RADIANCE_DENSE_K128=0`).
- MPP int8 `matmul2d` can take `ue8m0` block scales (`tensor_plane_scales`) for a float
  destination, probed only in headers; could remove even the remaining `cvt` but needs a
  different (power-of-two) scale format — future slice.
- No kbench fixture exercises dense W4A8 (N=200); row bench + engine A/B cover it.
- Spec-ON content head varies per boot (132 note); report quotes md5/length and does not treat
  spec-ON continuation equality as a requirement.
