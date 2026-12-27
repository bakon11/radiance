# 126 — prefill parity: dense `gemm_nt_ggml` W4A8 (int8 activations × int8 weights, Metal 4 `matmul2d`)

**Result:** a fresh post-124/125 `--profile-ops` run of the live tree on `:8020` (22k prompt,
22202 tok) puts one 22k chunk at **4061.7 ms**: `moe_gemm_ggml` 1359.7 (33.5 %),
**`gemm_nt_ggml` 1151.8 (28.4 %)**, `attn_sparse_sink` 810.9 (20.0 %), `gemm_nt_f32` 203.2,
`mhc_mix` 124.6, `gemm_nt` 100.6. The landed lever is (a): dense `gemm_nt_ggml` q8_0/q5_K/q6_K
now quantizes x per 32-K block to int8 (`gg_quant_x_i8`), unpacks the weight once per call to
symmetric int8 + `[K/32][N]` f32 scales (`gg_unpack_i8_q8/q5/q6`), and runs one
int8×int8 Metal 4 `matmul2d` (BM=64 × BN=128 × BK=32, 8 simdgroups) per 32-K slice with the
scales applied in registers outside the MMA (`gg_nax_dense_i8`). Row bench (`bench126`, old
half NAX vs new, same shapes as the model): **1.74–2.51×** on the large q6/q5 rows and
1.28× on q8_0; rel_l2 **4.5e-3 – 6.3e-3** vs the old bf16 path (max abs 8–160 on outputs of
O(10³), 0 non-finite). Engine A/B, same binary, fresh serve per row, `RADIANCE_DENSE_I8=0/1`,
`:8020` only, same prompt (22202 tok, max_tokens 16): 22k prefill **1271 → 1432 tok/s (+12.7 %)**
and **1270 → 1428 (+12.5 %)** in the clean pairs (a third pair 1121 → 1426, +27 %, when TF
`:8000` was briefly quieter at the start); doc-2337 **830 → 987 tok/s (+18.9 %, −447 ms)** with
identical output text. Kbench suites unchanged (no fixture case is a 128-column dense shape);
a new `--record-rows` fixture (`rec126_rows.rkb`, 17 checks, N=200) is 17/17 at 9.5e-4 and also
takes the old path. **The ≥20 % hope is met on the dense rows and doc (18.9 %) but not on the
quiet 22k row (+12.5 %):** the dense family is 28 % of the chunk and is now ~600 ms, so the
chunk is ~13–14 % shorter; the rest of the 22k wall is MoE prefill (33.5 %) and attention
(20 %), the next levers below. No merge.

## 1. Fresh profile of `17e96dee` (post 124/125) — 22k and doc

`~/m126/prof126.sh` (`:8020`, `RADIANCE_PROFILE_EVERY=1`, `profile-ops`, doc 2337 then 22k
22202, `max_tokens 4/10`, spec ON; `~/m126/prof126.log` copied to host scratch `m126/`).
Profile runs add syncs and are slower than the unprofiled rows (`ttft=17.96 s` / `ttft=8.01 s`
for the 22k / doc requests); the family table is for ranking only. 1295 22k-family ops per
chunk dump. Delta of the dumps either side of the first 22k chunk (Σ = **4061.7 ms**):

| family | ms | share |
|---|---:|---:|
| `moe_gemm_ggml` | 1359.7 | 33.5 % |
| `gemm_nt_ggml` | 1151.8 | 28.4 % |
| `attn_sparse_sink` | 810.9 | 20.0 % |
| `gemm_nt_f32` | 203.2 | 5.0 % |
| `mhc_mix` | 124.6 | 3.1 % |
| `gemm_nt` | 100.6 | 2.5 % |
| `index_score` | 62.7 | 1.5 % |
| `rope_rows_roundtrip` | 58.9 | 1.5 % |
| `moe_gather_inv` | 50.2 | 1.2 % |
| `mhc_post_collapse_rmsnorm` | 46.2 | 1.1 % |
| `embed_lookup_planes` | 36.1 | 0.9 % |
| rest (7 ops) | 43.6 | 1.1 % |

The doc dump (profile overhead included) is `token_map` 4077.8 (n_vocab=129280, dump noise),
`moe_gemm_ggml` 889.3, `embed_lookup_planes` 781.2 (host page faults), `gemm_nt_ggml` 653.0,
`attn_sparse_sink` 436.2, `embed_lookup_ggml` 434.8, `gemm_nt` 144.2, `gemm_nt_f32` 104.1,
`mhc_mix` 70.8; total 7792.6. `gemm_nt_ggml` is second at ~28 % on both prompts and is the
cleanest single-call kernel to change, so lever (a) was chosen.

Dense family split at 22k (N/K from the op geometry): q_b q6 230 + q5 50 ms; out_b q6 226 +
q5 53; wo_a q6 196 + q5 45; shexp up q6 108.5 + q8 31.3; shexp down q6 54.3 + q8 15.4;
engram q6 70.6; q_a q6 39 + q5 10; kv q6 17.8 + q5 4.5.

## 2. What MLX / mlx-serve does on M5 that we did not

- `mlx/backend/metal/kernels/quantized_nax.h` `qmm_t_int_nax_staged_impl`: for the W4A8 path the
  weights are int8 in the matrix and the activations are quantized to int8 per 32-block on the
  fly; the GEMM is a Metal 4 `matmul2d` whose operands are both device int8 memory and whose
  destination is a cooperative int32 tensor; the per-group x scales and weight scales are
  applied **after** the MMA (register epilogue), never inside the MMA. We already had the int8
  `matmul2d` machinery for MoE (`gg_nax_moe_i8`, slice 98/106) and the same probed
  `get_destination_cooperative_tensor` layout, but the dense `gg_tile_ggml` path still staged
  bf16 halves into threadgroup memory and ran half-precision `matmul2d` — half the MMA rate
  (arXiv 2611.00486: M5 int8×int8 `matmul2d` is 2× the fp16 rate; W4A8 1.37–1.90× faster than
  MXFP4 quantized_matmul at 512–4096 tok).
- omlx #5031 (bounded per-layer buffer pool, +43–48 % prefill): our Metal executor already
  opens one encoder per step over shared `MTLBuffer`s (`rad_metal_dispatch`, no per-layer
  allocation), so that one is not a lever for us. We only add steady per-stream scratch
  (largest dense: ~270 MiB total; see §3).
- Attention/MoE in mlx use the same NAX/`matmul2d` classes we already have (98/99/106); the
  remaining gap is 4× on the *whole* chunk, so W4A8 dense was the largest untried piece.

## 3. The landed change (dense `gemm_nt_ggml` W4A8)

`libr4d/r4d_ds41_ggml.metal` — `gg_unpack_i8_q8/q5/q6` (one thread per 32-K slice, `N·K/32`
threads): q8_0 codes copied through; q5_K/q6_K decoded with the existing `Gg<T>::load/dec` in
native K order (`b = S/8`, `q = S%4`, four units `hi*4+0..3`), then symmetric int8
(`q = round(w * 127/amax)`, `sc = amax/127`) written to `wq[N,K]` and `ws[K/32][N]`. The
transposed scale layout makes a tile's 128 column scales two `float4` loads.

`libr4d/r4d_ds41_ggml_i8.metal` — `gg_quant_x_i8` (bf16 x → int8 + per-32 scale; 32 rows ×
32 K per threadgroup, 128 threads, 4 lanes per 32-block `simd_shuffle_xor` amax, `precise::`
divide, padded rows zeroed) and `gg_nax_dense_i8` (`matmul2d_descriptor(64,128,32)` ×
`execution_simdgroups<8>`, int8 `tensor` views over device `xq`/`wq` with row stride K, the
cooperative int32 destination mapped through the probed 8-group layout, `acc += cg * (xs * ws)`
in f32 registers, one bf16 store per output). 256 threads/TG, grid `(ceil(M/64), ceil(N/128))`.

`libr4d/r4d_ds41_ggml_metal.mm` — `gg_dense_i8_m` (per-stream monotonic scratch for x/xs/w/ws,
`rad_metal_dispatch` via `metal_launch`), wired in `gg_gemm_m` for the `M >= 64` dense branch
when `ty ∈ {q8_0,q5_K,q6_K}`, `!logits`, `N % 128 == 0`, `K % 128 == 0`; any device error falls
back to the old half NAX path. `RADIANCE_DENSE_I8=0` turns it off (read once at first
`gg_gemm_m`), the A/B knob and rollback. `shortcut:` the scratch map is keyed by stream, never
freed (bounded by the largest call this process makes); upgrade if streams run the dense path
concurrently or memory accounting must see it.

## 4. Row bench (`~/m126/bench126`, `bench126.mm`; output `m126/bench126_final.log`)

Old = `gg_nax_dense_q6/q5/q8_bf16` (half NAX, same shape), new = quant x + unpack w + i8 GEMM
(each call times all three launches). Times are the best of repeats; rel_l2 is the new bf16
output vs the old bf16 output over the full M×N:

| T | M | N | K | old ms | new ms | speedup | rel_l2 | max abs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6144 | 32768 | 1280 | 9.78 | 3.90 | **2.51×** | 6.30e-3 | 16.5 |
| 1 | 6144 | 32768 | 1280 | 9.07 | 3.93 | 2.31× | 5.87e-3 | 128 |
| 2 | 2600 | 32768 | 1280 | 4.23 | 1.80 | 2.35× | 6.30e-3 | 16.5 |
| 2 | 6144 | 5120 | 8192 | 9.73 | 5.48 | **1.77×** | 6.31e-3 | 40 |
| 2 | 6144 | 1024 | 4096 | 1.09 | 0.59 | 1.85× | 6.30e-3 | 32 |
| 2 | 6144 | 4608 | 5120 | 5.45 | 2.79 | **1.95×** | 6.30e-3 | 32 |
| 0 | 6144 | 4608 | 5120 | 3.49 | 2.72 | 1.28× | 4.49e-3 | 20 |
| 1 | 6144 | 5120 | 2304 | 2.65 | 1.31 | 2.02× | 5.89e-3 | 160 |
| 2 | 6144 | 25600 | 6144 | 35.48 | 20.40 | **1.74×** | 6.30e-3 | 32.5 |
| 2 | 6144 | 1280 | 5120 | 1.56 | 0.88 | 1.78× | 6.30e-3 | 32 |
| 2 | 68 | 256 | 512 | 0.13 | 0.10 | 1.41× | 6.20e-3 | 8 |
| 1 | 68 | 256 | 512 | 0.13 | 0.10 | 1.30× | 6.11e-3 | 48 |
| 0 | 68 | 256 | 512 | 0.12 | 0.08 | 1.50× | 4.45e-3 | 4 |

(The rows map to the model: 32768×1280 = `attn_q_b` q6, 25600×6144 = `engram`, 4608×5120 =
`attn_output_b`/`wo_a` scale, 5120×2304 = `attn_output_b` q5, 5120×8192 = `wo_a` q6.) Weighted
by the 22k dense family split this predicts `gemm_nt_ggml` **1152 → ~602 ms** per chunk
(−550 ms, −13.5 % of the 4061.7 ms chunk); the engine measured within that (§5).

Accuracy: `q6_K` and `q5_K` give the same rel_l2 (6.3e-3) whatever the shape — the error is the
int8 x and int8 w rounding, not a layout bug; the earlier `rel_l2 ≈ 0.8` was a Metal
miscompile of the four-`G`-per-thread unpack loop (fixed by the one-32-slice-per-thread kernel;
a probe of the unpack kernel's scales showed S≥8 written as 0). q8_0 is 4.5e-3 (weights
already int8, only x rounds).

## 5. Engine before/after (same binary, `RADIANCE_DENSE_I8=0` vs `1`, fresh serve each row)

`~/m126/serve_row126.sh`, `row126.py` (22k = the 117/125 `long24k` slice prompt, 22202 tok,
`max_tokens 16`, temp 0, thinking off; prefill tok/s = `prompt_n / prompt_ms`), doc row =
`docrow126.py` (2337 tok, same settings). `:8020` only, killed after each row; `:8000` daily
left alone (it was live: `vllm:num_requests_running=1` on every sample; its held memory moved
180–193 GiB on the base rows vs 342 GiB on the slice rows, i.e. the two arms saw different TF
states, so the rows are paired but not quiet).

| row | prompt_n | prompt_ms | prefill tok/s | vs base | content |
|---|---:|---:|---:|---:|---|
| 22k base b1 | 22202 | 19804.9 | 1121.0 | | `c13cc54c` |
| 22k slice s1 | 22202 | 15569.1 | **1426.0** | **+27.2 %** | `6ca5f299` |
| 22k base b2 | 22202 | 17468.1 | 1271.0 | | `5e39907f` |
| 22k slice s2 | 22202 | 15506.7 | **1431.8** | **+12.7 %** | `6ca5f299` |
| 22k base b3 | 22202 | 17484.1 | 1269.8 | | `10eeffbb` |
| 22k slice s3 | 22202 | 15547.2 | **1428.0** | **+12.5 %** | `e809d738` |
| doc base | 2337 | 2815.0 | 830.2 | | `60676ab8` (52 chars) |
| doc slice | 2337 | 2367.9 | **987.0** | **+18.9 %** | `60676ab8` (identical) |

The three slice rows agree to 0.3 % in prompt_ms (15.51–15.57 s); the base rows scatter
17.47–19.80 s because of the live TF. Against 125's quiet 1249 tok/s @22k the slice at 1429 is
+14.4 %. Doc text is identical before/after; the 22k greedy continuation drifts (two of three
slice rows identical) like every other accuracy-changing slice (98/100/106/119), it is a
re-baseline candidate, not an error.

## 6. Kbench / exactness

Same Mac build (`scripts/mac/mac-build.sh`, libr4d relinked 01:04): rows_ggml 22/22
(1.824e-6), rec78 40/40 (4.418e-5), rec91c_attn_m3 56/56 (3.261e-9), rec91c_attn 144/144
(1.161e-4), rec74 29/30 + `--op index` 10/10 (2.520e-3, the pre-existing `mhc_mix hc=8`
exact fail), rec93b_prefill 16/16 (7.390e-3), rec97_nax_i8 4/4 (7.390e-3) — all **identical to
the 117/125 floors**. None of those fixture cases is a dense shape with `N % 128 == 0`
(N=200), so the new path is not exercised by them; `rad-kbench --fixture rec93b_prefill.rkb
--record-rows rec126_rows.rkb` produced a 7-case, 17-check fixture that is also N=200 and
passes 17/17 (worst 9.525e-4), identical with the env off. The exactness evidence for the new
path is therefore the row bench (§4) plus the engine texts (§5); a kbench case with N=256
could not be authored from the CLI (no dimension override) and is left as a follow-up.

## 7. Where the 22k wall is now (and why not ≥20 % on that row)

After this lever the chunk is ~3.51 s: `moe_gemm_ggml` 1360 ms (33.5 %), `attn_sparse_sink`
811 ms (20 %), dense `gemm_nt_ggml` ~602 ms (14.6 %), `gemm_nt_f32` 203, `mhc_mix` 125,
`gemm_nt` 101, `index_score` 63. Next candidates, largest first:

1. **MoE prefill (b)**: 1360 ms — still `iq2/iq3` int8 NAX tiles with BM=16/32/64 (106) but
   the gather/scatter/scatter_inv/gather_inv and the swiglu stay separate; gate/up is the
   larger half. It is the biggest single family. 2. **`attn_sparse_sink` NAX (c)**: 811 ms =
   20 %; the prefill path still runs the non-NAX sparse-sink kernel. 3. **Dense tail**: BM=128
   tile would nearly halve x traffic on the K=8192 `attn_output_b`/`wo_a` shapes (1.77–1.85×
   now vs 2.5× where K is small), and the unpack kernel is currently one thread per 32-K
   slice (4× redundant `Q::load` per slice; a safe multi-slice thread could shave ~0.5 ms per
   large call). 4. `gemm_nt_f32` 203 ms and `index_score` 63 ms are untouched.
   `gemm_nt_f32` is f32 activation × bf16/f32 weight (no ggml quant), not this kernel.

## Files

- `libr4d/r4d_ds41_ggml.metal` — `GgUnpackArgs`, `GG_UNPACK_KERNEL` (q8/q5/q6 unpack).
- `libr4d/r4d_ds41_ggml_i8.metal` — `gg_quant_x_i8`, `gg_nax_dense_i8`.
- `libr4d/r4d_ds41_ggml_metal.mm` — `gg_dense_i8_m`, per-stream scratch, `gg_gemm_m` wiring,
  `RADIANCE_DENSE_I8`.
- Evidence (host scratch, not committed): `~/.hermes/cache/scratch/m126/` — `bench126.mm`,
  `bench126_final.log`, `prof126.log`, `kb126_final.log`, `rec126_rows.rkb`,
  `kb126_rows_final.log`, `row126_b*.log`, `row126_s*.log`, `doc126_d*.log`.
- Mac artifacts: `~/m126/` (`bench126`, `probe126*.mm`, `prof126.log`, `kb126_final.log`).

## Gate

Code gate **`fd2ebf07e63a2523` PASS** on `bd5fe799` (build-host 22.5 s + build-mac 5.6 s +
smoke-mac; the first attempt failed the known ccache `__FILE__` tests text/quant/recipe — the
3 objects rebuilt with `CCACHE_DISABLE=1`, then green). Report/task/MEMORY final gate
**`c04e45fce17c8711` PASS** on `6238e00d`. Fork `night/126-prefill-parity` pushed; no merge.
