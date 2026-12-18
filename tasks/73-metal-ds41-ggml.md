# 73 — Metal DS41 rows A: GEMM / logits / embed

**Status:** ready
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

## Files

- `libr4d/r4d_ds41_ggml.hip` (Metal siblings `*.metal` + host dispatch)
- `libr4d/r4d_ds41_ggml.inc`
- `libr4d/r4d_ds41_ggml_mr.hip` / `r4d_ds41_ggml_mr.h`
- `core/device/metal.cpp`
- `MEMORY.md`
