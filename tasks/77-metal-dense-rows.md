# 77 — Metal host-only rows A: gemm_nt bf16, gemm_nt_f32, rmsnorm

**Status:** in progress (2026-12-19)
**Size:** M
**Base:** mac/metal

## Why

Slice 76 served the daily `.rad` on the Mac but benched ~17× slower prefill and 0.89 tok/s decode
vs TensorFold (50–58 tok/s), because 26 host-only op types (387 declared ops) still run libref
under `--debug-accept-reference-kernels: true`. Serve-path accounting named the hot ones: decode
is dominated by host `gemm_nt` (bf16 dense attention projections q_b/wo_b), prefill also includes
host `gemm_nt_f32` (compressor), and `rmsnorm` runs per token across the layer stack. This slice
ports the first three to Metal and re-benches.

## What

1. Metal implementations behind the existing row ABI (`RadArgs*`, `RadStream`) for the plain
   (non-GGUF) `gemm_nt` bf16, `gemm_nt_f32` and `rmsnorm_bf16` ops as the DS41 graph issues them
   — read the arch call sites (shapes, transpose/layout, bias if any) and TensorFold's
   `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/` example kernels (`mv*.metal`,
   `glue*.metal`) first. Do NOT confuse with the already-ported `gemm_nt_ggml_*` quantised rows.
2. Extend the Metal row table (`libr4d/r4d_ds41_*_metal_rows.cpp`, same MSL + ObjC++ shim
   pattern; no HIP-path change) so `rad-graph` selects the Metal row for those ops instead of
   the libref fallback.
3. `rad-kbench` on the Mac for the new rows vs libref; quote the rows and rel error.
4. Re-run the slice-76 smoke + bench on the Mac (spare port :8020, same `mac76-fp8.yaml` config
   on `~/ai/models/radiance-ds41/`, same two fresh prompts) and quote before/after numbers.
   TensorFold :8000 and the AMD daily :8010 stay untouched; no :8000 cutover in this slice.

## Acceptance

- Gate `radiance-mac` PASS; Mac `rad-kbench` output for the new rows quoted (match/mismatch).
- Fresh-prompt bench numbers quoted (prefill s, decode tok/s) for both prompts.
- No HIP-path change; Linux host gate stays 177/177.

## Result

(filled by the slice)
