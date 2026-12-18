# 75 — Metal DS41 rows C: MoE, quant decode, drafter, Engram

**Status:** ready
**Size:** L
**Base:** mac/metal

## Why

MoE rows are most of the model's bytes: expert GEMM (`moe_gemm*`), quantised weights
(mxfp4/fp8/tfq6 shapes), the DSpark drafter rows and Engram tables. TensorFold examples:
`experts*.metal`, `experts_mma.metal`, `tfq6_dec_*.metal`, `engram.metal`, `route.metal`,
`topk512.metal`, `gate_fast.metal`.

## What

1. Metal ports of the MoE row family and its quant decoders as used by the abliterated 1214
   Flash tree (check its `quant.json`/template for which formats are actually hit).
2. Drafter (DSpark) rows and Engram lookup — only the ones the daily config uses.
3. `rad-kbench` for these rows vs libref on the Mac; list any format still missing.

## Acceptance

- Gate `radiance-mac` passes; kbench verdicts quoted; missing formats named explicitly.

## Files

- `libr4d/r4d_ds41_*.hip` / `.inc` for MoE + quant rows (Metal siblings)
- `arch/deepseek41/deepseek41.cpp` only if a probe changes
- `MEMORY.md`
