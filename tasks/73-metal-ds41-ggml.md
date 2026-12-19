# 73 — Metal DS41 rows A: GEMM / logits / embed

**Status:** done (2026-12-19)
**Size:** L
**Base:** mac/metal

## Why

First real DS41 compute on Metal. TensorFold's `zig/kernels/metal/deepseek_v41/` is the example
set (same Flash family): `mv.metal`, `mv_mma.metal`, `fp8_rows.metal`, `fp8_tile.metal`,
`fp8_mma.metal`, `glue.metal`.

## What

1. Metal implementations behind the existing row ABI (`RadArgs*`, `RadStream`) for
   `r4d_rad_gemm_nt*` (gemv + tiled forms), `r4d_rad_logits_gemm_*` and
   `r4d_rad_embed_lookup_*` (fixed and `_ggml` quantised variants), reading TensorFold's kernel
   shapes and layouts first.
2. Select Metal rows when the backend is metal; HIP code stays behind `RAD_HAVE_HIP`.
3. `rad-kbench --all-rows` for these rows on the Mac vs libref: matching within tolerance.

## Acceptance

- Gate `radiance-mac` passes; Mac `rad-kbench` output for these rows quoted (match/mismatch).
- No HIP-path change.

## Result (2026-12-19)

Gate `radiance-mac` PASS, digest `b037a5f961558733` (Linux host build 177/177 tests, Mac
`-DRAD_WITH_HIP=OFF -DRAD_WITH_METAL=ON` build, smoke `radiance-on-mac-ok`).

Implementation: `libr4d/r4d_ds41_ggml.metal` (MSL) + `libr4d/r4d_ds41_ggml_metal.mm`
(Objective-C++ row shim, embeds the MSL at configure time) + `libr4d/r4d_ds41_ggml_metal_rows.cpp`
(the 14-row table); `core/device/metal.cpp` exports `rad_metal_device/queue/span` (`abi/rad_metal.h`)
so the Mac-only plugin can obtain MTLCommandQueue and MTLBuffer spans; `libr4d/CMakeLists.txt`
builds this Metal-only `libr4d.so` on APPLE/RAD_WITH_METAL without touching the HIP branch.
All 14 rows launch one thread per output element through MSL `gg_dense_{bf16,f32}`,
`gg_moe_bf16`, `gg_embed_bf16`; quant decode mirrors the HIP `Gg<T>` formulas
(q8_0/q5_K/q6_K/iq4_nl/iq2_xxs/iq1_s/iq3_xxs and the float logical form).

Mac `rad-kbench` (synthetic row fixture `rows_ggml.rkb`, 14 libr4d rows all reached):

```
  gemm_nt_ggml           N=256 K=256 type=q5_K dtype=bf16 M=1         device   gemm_nt_ggml_qk256_gemv      rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=8.0e-03 ok
  gemm_nt_ggml           N=256 K=256 type=q5_K dtype=bf16 M=1         device   gemm_nt_ggml_qk256_tiled     rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=8.0e-03 ok
  gemm_nt_ggml           N=256 K=256 type=q8_0 dtype=bf16 M=1         device   gemm_nt_ggml_qk32_gemv       rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=8.0e-03 ok
  gemm_nt_ggml           N=256 K=256 type=q8_0 dtype=bf16 M=1         device   gemm_nt_ggml_qk32_tiled      rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=8.0e-03 ok
  moe_gemm_ggml          N=1536 K=256 n_expert=24 top_k=24 a_order=token type=iq1_s dtype=bf16 M=1 device   moe_gemm_ggml_qk256_gemv     rel=1.824e-06 max_abs=0.000e+00 max_rel=0.000e+00 tol=3.0e-02 ok
  moe_gemm_ggml          N=1536 K=256 n_expert=24 top_k=24 a_order=token type=iq1_s dtype=bf16 M=1 device   moe_gemm_ggml_qk256_tiled    rel=1.824e-06 max_abs=0.000e+00 max_rel=0.000e+00 tol=3.0e-02 ok
  moe_gemm_ggml          N=1536 K=256 n_expert=24 top_k=24 a_order=token type=q8_0 dtype=bf16 M=1 device   moe_gemm_ggml_qk32_gemv      rel=6.955e-07 max_abs=0.000e+00 max_rel=0.000e+00 tol=3.0e-02 ok
  moe_gemm_ggml          N=1536 K=256 n_expert=24 top_k=24 a_order=token type=q8_0 dtype=bf16 M=1 device   moe_gemm_ggml_qk32_tiled     rel=6.955e-07 max_abs=0.000e+00 max_rel=0.000e+00 tol=3.0e-02 ok
  logits_gemm_ggml       n_vocab=129280 n_embd=256 type=q6_K dtype=bf16 M=1 device   logits_gemm_ggml_qk256_gemv  rel=1.603e-07 max_abs=2.384e-07 max_rel=1.163e-04 tol=8.0e-03 ok
  logits_gemm_ggml       n_vocab=129280 n_embd=256 type=q6_K dtype=bf16 M=1 device   logits_gemm_ggml_qk256_tiled rel=1.603e-07 max_abs=2.384e-07 max_rel=1.163e-04 tol=8.0e-03 ok
  logits_gemm_ggml       n_vocab=129280 n_embd=256 type=q8_0 dtype=bf16 M=1 device   logits_gemm_ggml_qk32_gemv   rel=1.466e-07 max_abs=1.788e-07 max_rel=6.320e-05 tol=8.0e-03 ok
  logits_gemm_ggml       n_vocab=129280 n_embd=256 type=q8_0 dtype=bf16 M=1 device   logits_gemm_ggml_qk32_tiled  rel=1.466e-07 max_abs=1.788e-07 max_rel=6.320e-05 tol=8.0e-03 ok
  embed_lookup_ggml      n_embd=256 n_vocab=129280 type=q5_K dtype=bf16 vocab_offset=0 M=1 device   embed_lookup_ggml_qk256      rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=0.0e+00 ok
  embed_lookup_ggml      n_embd=256 n_vocab=129280 type=q8_0 dtype=bf16 vocab_offset=0 M=1 device   embed_lookup_ggml_qk32       rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=0.0e+00 ok
22 checked, 22 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 1.824e-06
```

Native-block spot checks on the same Mac build:

```
--fixture kernels_orca.rkb --op gemm_nt_ggml --all-rows:
150 checked, 150 passed, 0 failed, 0 skipped, 0 diverged, 400 capped, 130 stale, 130 unserved. worst rel_l2 = 1.149e-04
--fixture kernels_orca.rkb --op logits_gemm_ggml --all-rows:
12 checked, 12 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 3.814e-07
```

Per-type raw U8 native-block fixtures (q8_0/q5_K/q6_K/iq4_nl/iq2_xxs/iq3_xxs/iq1_s), rerecorded
against libref and replayed with `--all-rows`: all 11/11 (or 9/9 with 2 vacuous embed outputs whose
tiny drawn bytes decode to zero) passed, 0 failed for each type. The original `kernels_orca.rkb`
moe/embed cases are stale (q4_K / affine model encodings unsupported) and native weight tables do
not pass `kf_lay_table`'s declared-entry-size check; the raw-U8 fixtures therefore provided the
native table coverage. No row deferred; all 14 rows matched.

## Files

- `libr4d/r4d_ds41_ggml.hip` (Metal siblings `*.metal` + host dispatch)
- `libr4d/r4d_ds41_ggml.inc`
- `libr4d/r4d_ds41_ggml_mr.hip` / `r4d_ds41_ggml_mr.h`
- `core/device/metal.cpp`
- `MEMORY.md`
