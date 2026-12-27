# 77 — Metal host-only rows A: gemm_nt bf16, gemm_nt_f32, rmsnorm

**Status:** done (2026-12-19)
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

## Result (2026-12-19)

Gate `radiance-mac` PASS, digest `123c4cb5cb322b26` (build-host 177/177 fast tests, build-mac,
smoke-mac `radiance-on-mac-ok`); baseline gate before the edit `f31d4367755b895e`.

Implementation: `libr4d/r4d_ds41_dense.metal` + `libr4d/r4d_ds41_dense_metal.mm` (MSL embedded at
configure time, ObjC++ row shims, no HIP-path change) add the three plain dense rows to the Metal
row table (`libr4d/r4d_ds41_ggml_metal_rows.cpp`, now 50 rows; launches declared in
`libr4d/r4d_plugin.h`):
- `gemm_bf16_nt` (op `gemm_nt`, bf16 A / W / C, one simdgroup per output column: 32 lanes over K,
  f32 accumulate + butterfly);
- `gemm_nt_f32_bf16` (op `gemm_nt_f32`, bf16 A, f32 or bf16 W, f32 Y);
- `rmsnorm_bf16` (op `rmsnorm`, bf16 x / y, f32 / bf16 / absent gain, `wadd` + `mult`, one
  256-thread threadgroup per row, two passes).
`r4d_shape_gemm_nt`, `r4d_shape_gemm_nt_f32` and `r4d_shape_rmsnorm` reuse libr4d's existing shape
hooks. Files: `libr4d/r4d_ds41_dense.metal`, `libr4d/r4d_ds41_dense_metal.mm`,
`libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/CMakeLists.txt`.

**rad-kbench (Mac, libref oracle, `--all-rows`).** Row-driven fixture `rec77.rkb` (base cases from
`data/kernels.rkb` + a DS41 skeleton `gemm_nt_f32` recording; not committed) reaches all three new
rows; `--fixture ~/rec77.rkb --all-rows --max-cases 0 -v`:

```
  gemm_nt      N=96 K=5120 dtype=bf16 M=1  device  gemm_bf16_nt      rel=0.000e+00 tol=8.0e-03 ok
  gemm_nt_f32  N=384 K=5120 dtype=bf16 M=1 device  gemm_nt_f32_bf16  rel=1.248e-06 tol=8.0e-03 ok
  rmsnorm      n=256 eps=1e-06 wadd=1 dtype=bf16 M=1 device rmsnorm_bf16 rel=0.000e+00 tol=4.0e-03 ok
6 checked, 6 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 1.248e-06
```

Broader replays (`--all-rows --max-cases 0`):
- DS41 skeleton `--op gemm_nt --max-tok 16 --record` fixture (`gemmntbase16.rkb`): `785 checked,
  785 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 4.415e-04`. Case counts
  are device-row + host-row per fixture case: `gemm_bf16_nt` 125 cases up to `N=32768 K=1280 M=16`
  (worst `rel=2.199e-04`, max_rel 7.042e-03, tol 8.0e-03), `gemm_nt_f32_bf16` 30 cases up to
  `N=1024 K=5120 M=16` (worst `rel=1.721e-06`).
- `data/kernels.rkb` `--op rmsnorm`: `80 checked, 80 passed, 0 failed, 0 skipped, 0 diverged, 0
  capped. worst rel_l2 = 2.395e-04`; `rmsnorm_bf16` 40 cases `n=128..5120`, `M=1..512`, wadd 0/1
  (worst `rel=2.395e-04`, tol 4.0e-03).
No row deferred.

**Serve smoke + bench (spare port :8020, `mac76-fp8.yaml` copied to `mac77.yaml`; no :8000
cutover, TensorFold :8000 and AMD :8010 untouched).** Host-only op types dropped 26 -> 23 and
declared ops resolving to libref 387 -> 279: `gemm_nt`, `gemm_nt_f32` and `rmsnorm` now resolve
device; remaining host-only are `cast, fill, rope_table, kv_store, mhc_post, swiglu_clamped,
ngram_ids, qsa_work, qsa_tail_store, gather_rows` and the sampler ops. Smoke: `29*37` -> `1073`
(19 prompt / 3 completion, stop); winter haiku -> same 3-line haiku (12 / 23, stop); `17*23` ->
`391`; `Hello` -> `Hello! How can` (length at 8 max tokens). Fresh-prompt bench (temperature 0,
`cache_n=0`):

| prompt | slice 76 (before) | slice 77 (after) |
|---|---|---|
| 29×37 | prefill 8.300 s (2.29 tok/s), decode 2.238 s/3 tok (0.894 tok/s), total 10.54 s | prefill 4.874 s (3.90 tok/s), decode 1.926 s/3 tok (1.038 tok/s), TTFT 4.876 s, total 6.80 s |
| winter haiku | prefill 3.779 s (3.18 tok/s), decode 24.677 s/23 tok (0.892 tok/s), total 28.46 s | prefill 2.104 s (5.70 tok/s), decode 21.077 s/23 tok (1.044 tok/s), TTFT 2.106 s, total 23.18 s |

Prefill is 1.70× (29×37) / 1.80× (haiku) faster and decode ~16–17% faster; answers unchanged. The
remaining decode time is the 23 host-only op types (notably `qsa_work` / `qsa_tail_store` /
`kv_store` / `mhc_post` / `swiglu_clamped` / `gather_rows` / samplers) plus the per-row synchronous
Metal command-buffer wait shared by every Metal row; no deeper profiling done in this slice.
Unverified variants: `gemm_nt_f32` with bf16 weights (shim path exists, only f32 weights exercised),
rmsnorm absent / bf16 gain and `mult != 1`. Open questions: none new.
