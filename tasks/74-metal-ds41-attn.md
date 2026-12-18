# 74 — Metal DS41 rows B: attention, sparse walk, MHC, RoPE, KV

**Status:** ready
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

## Files

- `libr4d/r4d_ds41_sparse.hip` / `r4d_ds41_sparse.h`
- `libr4d/r4d_ds41_walk.hip` / `r4d_ds41_walk.h`
- `libr4d/r4d_ds41_elem.hip` / `r4d_ds41_elem.h`
- `MEMORY.md`
