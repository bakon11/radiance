# 72 — rad-kbench on the Mac on the libref path

**Status:** done
**Size:** M
**Base:** mac/metal

## Why

`rad-kbench` (tools/rad_kbench.cpp) with `--all-rows` / `--coverage` against `libref` is the
existing oracle for a ported kernel row. It has to configure, build and run on the Mac before any
Metal DS41 row lands.

## What

1. Build `rad-kbench` with `RAD_WITH_METAL`; make its row table pick the libref/host driver on a
   non-HIP, non-avx host (today libavx is x86_64 only — CMake adds it on x86_64 only).
2. Run `rad-kbench --all-rows` (and `--coverage`) on the Mac; record which rows run on libref and
   which are device-only (skipped).
3. List the device-only DS41 rows in the report: that list is the order of slices 73–75.

## Acceptance

- Gate `radiance-mac` passes.
- Mac output of `rad-kbench --all-rows --coverage` quoted in the report; the device-only row list
  is explicit.
- No change to the AMD/HIP build path.

## Files

- `tools/rad_kbench.cpp`
- `CMakeLists.txt`
- `MEMORY.md`

## Done (2026-12-18)

- Gate `radiance-mac` PASS, digest `ac6381f7f34066ba` (build-host `./build.sh --no-hip -b
  build-host` 177/177 tests, build-mac `make -j8` with `-DRAD_WITH_METAL=ON`, smoke-mac
  `radiance-on-mac-ok`).
- `tools/rad_kbench.cpp`: `Replay::load` leaves the reference library out of the under-test row
  table on `--no-ref` only when a non-reference host-domain row is loaded. `libavx` is x86-64
  only, so on the Mac (no libavx) libref stays under test as the host driver and its coverage
  ratchet (`data/kbench_rows/kbench_rows_kernels_libref.txt`) is the row table; the x86-64/HIP
  path is unchanged (self-check: `--kernels libref --no-ref` runs libref rows; default `--no-ref`
  on Linux still excludes it). `CMakeLists.txt` comment records the fallback.
- Mac run (built from this worktree via `scripts/mac/mac-build.sh`):
  `./build/bin/rad-kbench --home build/radiance_home --no-ref --max-cases 1 --all-rows --coverage data/kbench_rows`:

```
  fixture      build/radiance_home/kernels.rkb: 724 case(s), version 6, recorded 2026-11-14 from qwen3.8-27b-iq8r-dflash.rad
  reference    libref, 1024 sampled position(s) an operand plus the full norm
  libraries    glm@0.1.0 spechub@0.1.0 libref@0.1.0 (under test: glm spechub libref)
  sample_penalties  n_vocab=248320 M=32  host  ref_sample_penalties  rel=2.974e-10 max_abs=0.000e+00 max_rel=0.000e+00 tol=0.0e+00 FAIL (exact)
  sample_penalties  n_vocab=248320 M=64  host  ref_sample_penalties  rel=9.254e-11 max_abs=0.000e+00 max_rel=0.000e+00 tol=0.0e+00 FAIL (exact)
724 checked, 722 passed, 2 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 3.442e-03
40 of 361 declared kernel row(s) ran; not reached: glm 1, spechub 4, libref 316 (--report names them)
coverage: no ratchet for glm on build/radiance_home/kernels.rkb (data/kbench_rows/kbench_rows_kernels_glm.txt; --coverage-write creates it)
coverage: no ratchet for spechub on build/radiance_home/kernels.rkb (data/kbench_rows/kbench_rows_kernels_spechub.txt; --coverage-write creates it)
time: load 4.66 s, draw 21.46 s, hash 0.34 s, layout 0.26 s, launch 115.51 s (libref 115.51 s), compare 0.65 s; 142.96 s wall
```

- Rows that ran on libref: the 40 host rows of `kbench_rows_kernels_libref.txt` (`ref_add`,
  `ref_attn_dense`, `ref_attn_paged`, `ref_cast`, `ref_dflash_select`, `ref_embed_lookup`,
  `ref_gather_rows`, `ref_gdn_chunk_scan`, `ref_gdn_conv_update`, `ref_gdn_gated_rmsnorm`,
  `ref_gdn_kkt_solve`, `ref_gdn_recurrent_update`, `ref_gemm_nt`, `ref_gemm_nt_bias`,
  `ref_gemm_nt_q`, `ref_grid_embed`, `ref_had_quant_act_i8g`, `ref_kv_store`, `ref_layernorm`,
  `ref_logits_gemm`, `ref_quant_act_i8`, `ref_rmsnorm`, `ref_rope`, `ref_rope_table`,
  `ref_row_topk`, `ref_sample_argmax`, `ref_sample_dry`, `ref_sample_logprobs`, `ref_sample_mask`,
  `ref_sample_minp`, `ref_sample_ngram_ban`, `ref_sample_penalties`, `ref_sample_pick`,
  `ref_sample_temp`, `ref_sample_topk`, `ref_sample_topp`, `ref_sample_typical`, `ref_sample_xtc`,
  `ref_scatter_rows`, `ref_silu_mul`); the libref coverage ratchet passed (no loss line for
  libref). The other 316 libref rows are for ops absent from this fixture. `libr4d` is not built
  on a non-HIP host, so no DS41 row is in the declared census on the Mac.
- Device-only DS41 rows (all `RAD_DOMAIN_DEVICE` in `libr4d/r4d_ds41_{ggml,elem,sparse,walk}.inc`,
  not run on the Mac; ordered for slices 73–75):
  - **Slice 73 — ggml GEMM/logits/embed (14):** `gemm_nt_ggml_qk256_gemv`,
    `gemm_nt_ggml_qk32_gemv`, `gemm_nt_ggml_qk256_tiled`, `gemm_nt_ggml_qk32_tiled`,
    `moe_gemm_ggml_qk256_gemv`, `moe_gemm_ggml_qk32_gemv`, `moe_gemm_ggml_qk256_tiled`,
    `moe_gemm_ggml_qk32_tiled`, `logits_gemm_ggml_qk256_gemv`, `logits_gemm_ggml_qk32_gemv`,
    `logits_gemm_ggml_qk256_tiled`, `logits_gemm_ggml_qk32_tiled`, `embed_lookup_ggml_qk256`,
    `embed_lookup_ggml_qk32`.
  - **Slice 74 — sparse / walk / attention / MHC / RoPE (15):** `ds41_attn_sparse_sink_d512_bf16`,
    `ds41_index_score_d128_bf16`, `ds41_index_candidates`, `ds41_index_topk`,
    `dspark_walk_step_f32`, `ds41_rope_rows_bf16`, `softmax_pool_bf16`, `mhc_mix_bf16`,
    `mhc_collapse_bf16`, `mhc_collapse_rmsnorm_bf16`, `mhc_post_collapse_rmsnorm_bf16`,
    `rmsnorm_rope_roundtrip_fp8_bf16`, `rmsnorm_rope_roundtrip_fp4_bf16`,
    `rope_rows_roundtrip_fp8_bf16`, `rope_rows_roundtrip_fp4_bf16`.
  - **Slice 75 — MoE / Engram / vision / quant (11):** `token_map_i32`, `stream_gate_add_bf16`,
    `quant_roundtrip_fp8_bf16`, `quant_roundtrip_fp4_bf16`, `entry_store_bf16`,
    `router_scored_topk_f32`, `router_scored_topk_vl_f32`, `ds41_vit_rope2d_bf16`,
    `ds41_pack3x3_bf16`, `ds41_span_rows_bf16`, `embed_lookup_planes_bf16`.
  - Of these 40, the 7 with **no libref host row** are `rmsnorm_rope_roundtrip_{fp8,fp4}_bf16`,
    `rope_rows_roundtrip_{fp8,fp4}_bf16`, `mhc_collapse_rmsnorm_bf16`,
    `mhc_post_collapse_rmsnorm_bf16`, `dspark_walk_step_f32`.
- Open questions (pre-existing, not fixed here): 2 `sample_penalties` exact FAILs at M=32/64
  (rel 2.974e-10 / 9.254e-11) on the Mac vs the Linux-recorded fixture — input draw uses
  `sqrt/log/cos/sin` in double, so macOS libm vs glibc can differ by 1 ulp; the Mac `glm` plugin
  also warns "built for gfx1201 ... reports metal" even when built host-only (no device rows).
