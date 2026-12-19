# 74 — Metal DS41 rows B: attention, sparse walk, MHC, RoPE, KV

**Status:** done (2026-12-19)
**Size:** L
**Base:** mac/metal

## Why

The DeepSeek-41 sparse attention pipeline is the second big row set: `attn_sparse_sink`,
`qsa_work`/`softmax_pool`, the indexer, `mhc_*`, `ds41_rope_rows`, `kv_store`. Examples in
TensorFold: `csa2_attn*.metal`, `dspark_attn.metal`, `index.metal`, `hc.metal`, `compress.metal`,
`fold.metal`, `markov*.metal`.

## What

1. Metal ports of the attention / sparse-walk rows behind `libr4d/r4d_ds41_sparse.h` and
   `r4d_ds41_walk.h`; `r4d_ds41_elem.h` rows (`ds41_rope_rows`, `softmax_pool`, `qsa_work`,
   `mhc_*`), `kv_store` as the ABI allows.
2. Reads TensorFold's kernels first for layout, masking, sink handling; math unchanged from the
   HIP rows (bf16 accumulate / fp32 where the HIP row does).
3. `rad-kbench` for these rows vs libref on the Mac.

## Acceptance

- Gate `radiance-mac` passes; per-row kbench verdicts quoted.
- HIP path unchanged.

## Result (2026-12-19)

Gate `radiance-mac` PASS, digest `d320caa8094ef58d` (Linux host build, Mac
`-DRAD_WITH_HIP=OFF -DRAD_WITH_METAL=ON` build, smoke `radiance-on-mac-ok`).

Implementation: `libr4d/r4d_ds41_attn.metal` (the MSL kernels: index score/candidates/topk,
attn_sparse_sink with bf16 or e4m3_e4m3_16 compressed cache, rope_rows, softmax_pool, mhc_mix,
mhc_collapse, mhc_post, rmsnorm_row, quant_roundtrip, dspark_walk_step) + the Objective-C++
row shim `libr4d/r4d_ds41_attn_metal.mm` (embeds the MSL at configure time; same row ABI
validation and launches as the HIP rows) + `libr4d/r4d_ds41_ggml_metal_rows.cpp` extended to the
full Metal table (29 rows, 17 schemas: 14 ggml + 4 sparse + 1 walk + 10 elem; elem is included
under `R4D_DS41_ELEM_SLICE74`). The six fused rows compose the constituent MSL rows on the same
bf16 intermediates (the HIP fused rows write the same rounded intermediate through their LDS row),
so no separate fused MSL was needed. `libr4d/CMakeLists.txt` embeds `r4d_ds41_attn.metal` and
compiles the new `.mm` in the existing Metal-only branch; HIP sources are untouched. The draft
`r4d_ds41_sparse.metal` was superseded by `r4d_ds41_attn.metal` and removed. Fixes made to the
draft during review: `ds_rmsnorm_row`'s `wsum` is `threadgroup`; `ds_index_score` uses the
`ue8m0` scale (`byte << 23`, not `ds_e8m0`'s subnormal for zero) and no longer double-applies
`row_part`; `ds_index_score`/`ds_walk_step` pointer address spaces are explicit.

Mac `rad-kbench` (synthetic fixture `rec74.rkb`, 15 libr4d rows all reached; `--all-rows`):

```
  attn_sparse_sink       M=4 heads=2 dim=512 window=4 ratio=2 topk=2 scale=0.125 dtype=bf16 device   ds41_attn_sparse_sink_d512_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  attn_sparse_sink       M=4 heads=1 dim=512 window=4 ratio=4 topk=2 scale=0.125 dtype=bf16 latent_format=e4m3_e4m3_16 device   ds41_attn_sparse_sink_d512_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  attn_sparse_sink       M=4 heads=1 dim=512 window=4 ratio=0 topk=0 scale=0.25 dtype=bf16 device   ds41_attn_sparse_sink_d512_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  index_score            M=4 heads=2 dim=128 ratio=2 width=8 wscale=0.5 dtype=bf16 device   ds41_index_score_d128_bf16   rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  index_score            M=4 heads=1 dim=128 ratio=4 width=8 wscale=1 dtype=bf16 key_format=e4m3_ue8m0_32 device   ds41_index_score_d128_bf16   rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  index_candidates       M=16 width=16 block=2 topk_blocks=3 ratio=1  device   ds41_index_candidates        rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  index_topk             M=16 width=64 topk=4 ratio=1 block=4         device   ds41_index_topk              rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  index_topk             M=4 width=64 topk=4 ratio=2                  device   ds41_index_topk              rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  ds41_rope_rows         M=4 n_head=2 head_dim=8 rot=4 off=1 inverse=0 mode=gptj dtype=bf16 device   ds41_rope_rows_bf16          rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  ds41_rope_rows         M=4 n_head=2 head_dim=8 rot=4 off=0 inverse=1 mode=neox dtype=bf16 device   ds41_rope_rows_bf16          rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  softmax_pool           M=4 n=8 ratio=3 dtype=bf16                   device   softmax_pool_bf16            rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  softmax_pool           M=4 n=8 ratio=2 dtype=bf16                   device   softmax_pool_bf16            rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  mhc_mix                M=4 n=8 hc=4 iterations=2 dtype=bf16 eps=1e-05 hc_eps=0.001 device   mhc_mix_bf16                 rel=9.262e-08 max_abs=7.451e-08 max_rel=2.991e-07 tol=6.0e-03 ok
  mhc_mix                M=2 n=4 hc=8 iterations=1 dtype=bf16 eps=1e-05 hc_eps=0.001 device   mhc_mix_bf16                 rel=9.284e-08 max_abs=2.980e-08 max_rel=2.437e-07 tol=6.0e-03 ok
  mhc_collapse           M=4 n=16 hc=4 dtype=bf16                     device   mhc_collapse_bf16            rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
30 checked, 29 passed, 1 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 9.284e-08
```

The one failure is the libref host row replaying its own glibc-recorded answer for `mhc_mix`
hc=8 (comb rel 1.055e-08, tol 0) — the same pre-existing macOS libm-vs-glibc difference noted
for `sample_penalties` in slice 72; every libr4d device row passed (worst 9.284e-08).

The 7 rows with no libref host row (rmsnorm_rope_roundtrip_fp8/fp4, rope_rows_roundtrip_fp8/fp4,
mhc_collapse_rmsnorm, mhc_post_collapse_rmsnorm, dspark_walk_step_f32) were verified with a
synthetic fixture `fused74.rkb` whose references are the staged libref rows for the six fused ops
and a host reference walk matching the HIP `walk_key`/fma chain; `--all-rows` on the Mac:

```
  rmsnorm_rope_roundtrip M=4 n=16 eps=1e-06 n_head=2 head_dim=8 rot=4 off=0 mode=gptj inverse=0 block=8 format=fp8_e4m3 scale=ue8m0 dtype=bf16 device   rmsnorm_rope_roundtrip_fp8_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=4.0e-03 ok
  rmsnorm_rope_roundtrip M=4 n=16 eps=1e-06 n_head=2 head_dim=8 rot=4 off=0 mode=neox inverse=0 block=8 format=fp4_e2m1 scale=e4m3 dtype=bf16 device   rmsnorm_rope_roundtrip_fp4_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=4.0e-03 ok
  rope_rows_roundtrip    M=4 n_head=2 head_dim=8 rot=4 off=0 mode=gptj inverse=0 block=8 format=fp8_e4m3 scale=f32 dtype=bf16 device   rope_rows_roundtrip_fp8_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-03 ok
  rope_rows_roundtrip    M=4 n_head=2 head_dim=8 rot=4 off=0 mode=neox inverse=1 block=8 format=fp4_e2m1 scale=ue8m0 dtype=bf16 device   rope_rows_roundtrip_fp4_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-03 ok
  mhc_collapse_rmsnorm   M=4 n=16 hc=4 eps=1e-06 dtype=bf16           device   mhc_collapse_rmsnorm_bf16    rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  mhc_post_collapse_rmsnorm M=4 n=16 hc=4 eps=1e-06 dtype=bf16           device   mhc_post_collapse_rmsnorm_bf16 rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  dspark_walk_step       M=2 step=0 steps=3 rank=32 n_vocab=16 N=8 vocab_off=0 world=2 anchor_stride=1 dtype=f32 form=0 succ_sharded=0 device   dspark_walk_step_f32         rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-05 ok
  dspark_walk_step       M=2 step=1 steps=3 rank=32 n_vocab=16 N=8 vocab_off=0 world=2 anchor_stride=1 dtype=f32 form=0 succ_sharded=0 device   dspark_walk_step_f32         rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-05 ok
  dspark_walk_step       M=2 step=2 steps=3 rank=32 n_vocab=16 N=8 vocab_off=0 world=2 anchor_stride=1 dtype=f32 form=0 succ_sharded=1 device   dspark_walk_step_f32         rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-05 ok
  dspark_walk_step       M=2 step=3 steps=3 rank=32 n_vocab=16 N=8 vocab_off=0 world=2 anchor_stride=1 dtype=f32 form=1 succ_sharded=0 device   dspark_walk_step_f32         rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-05 ok
10 checked, 10 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 0.000e+00
```

No row deferred: all 15 rows ran and matched. Device launches are scalar-reference quality
(the 512-thread attn group and per-row mhc_mix group do the full HIP arithmetic order; no
performance tuning yet).

## Files

- `libr4d/r4d_ds41_sparse.hip` / `r4d_ds41_sparse.h`
- `libr4d/r4d_ds41_walk.hip` / `r4d_ds41_walk.h`
- `libr4d/r4d_ds41_elem.hip` / `r4d_ds41_elem.h`
- `MEMORY.md`
