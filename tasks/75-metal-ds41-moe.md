# 75 — Metal DS41 rows C: MoE, quant decode, drafter, Engram

**Status:** done (2026-12-19)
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

## Result (2026-12-19)

Gate `radiance-mac` PASS, digest `8e8339fd9fc3db47` (build-host passed, build-mac passed,
smoke `radiance-on-mac-ok`).

Implementation: `libr4d/r4d_ds41_moe.metal` (MSL `ds_moe_scatter`, `ds_gather_inv_clear/scatter`,
`ds_moe_gather`, `ds_moe_gemm_mxfp4`, `ds_quant_act_fp8`) + `libr4d/r4d_ds41_moe_metal.mm`
(ObjC++ row validation/launch shims, scratch hook, `r4d_rad_layout_moe_mxfp4` restatement);
slice-75 element MSL appended to `libr4d/r4d_ds41_attn.metal` + host shims in
`libr4d/r4d_ds41_attn_metal.mm`; `libr4d/r4d_ds41_ggml_metal_rows.cpp` drops the
`R4D_DS41_ELEM_SLICE74` gate so the full `r4d_ds41_elem.inc` is in the table and adds the 7
Metal MoE/quant rows (47 rows total, up from 29); `libr4d/CMakeLists.txt` embeds
`r4d_ds41_moe.metal` and compiles the new `.mm` in the existing Metal-only branch; HIP sources
are untouched. Fixes made after the draft: `moe_gather` clear/scatter prepass grid is T threads
(not one), `DsMxMoeA.arows` bounds activation rows separately from the token-order `T`, and the
roundtrip call drops its erroneous 4th argument.

Daily abliterated 1214 Flash tree quant metadata (`config.json`): `quantization_config =
{quant_method: fp8, weight_block_size: [32,32], scale_fmt: ue8m0, expert_dtype: fp4}`;
`inference/config.json`: `dim 5120, moe_inter_dim 2304, n_layers 40, n_routed_experts 384,
n_activated_experts 6, n_shared_experts 1, head_dim 512, engram_layer_ids [1,14]`, DSpark fields
present. The tree's expert format is thus MXFP4 (E2M1 codes + E8M0 block-32 scales, a_group 128)
over fp8 activations; tfq6 is a TensorFold codec, not this tree's format.

Mac `rad-kbench` on two synthetic fixtures, `--all-rows --max-cases 0` (rec75 14 cases with
`libref` oracle; staged75 5 cases with `libref-staged` oracle):

```
  token_map              M=6 n_vocab=16                               device   token_map_i32                rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  stream_gate_add        M=4 n=8 hc=2 eps=1e-05 gate_eps=0.01 dtype=bf16 device   stream_gate_add_bf16         rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  quant_roundtrip        M=4 n=16 block=8 format=fp8_e4m3 scale=ue8m0 dtype=bf16 device   quant_roundtrip_fp8_bf16     rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  quant_roundtrip        M=4 n=16 block=8 format=fp4_e2m1 scale=ue8m0 dtype=bf16 device   quant_roundtrip_fp4_bf16     rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  entry_store            M=2 n=16 block_size=4 dtype=bf16             device   entry_store_bf16             rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  router_scored_topk     M=4 n_expert=8 top_k=2 norm=0 route_scale=1 score=sigmoid dtype=f32 device   router_scored_topk_f32       rel=6.026e-08 max_abs=5.960e-08 max_rel=1.001e-07 tol=1.0e-05 ok
  router_scored_topk_vl  M=2 n_expert=8 top_k=2 norm=1 route_scale=1 score=sqrtsoftplus dtype=f32 device   router_scored_topk_vl_f32    rel=6.647e-08 max_abs=5.960e-08 max_rel=1.272e-07 tol=1.0e-05 ok
  ds41_vit_rope2d        M=3 head_dim=8 n_head=1 theta=10000 dtype=bf16 device   ds41_vit_rope2d_bf16         rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  ds41_span_rows         n=8 dtype=bf16                               device   ds41_span_rows_bf16          rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  embed_lookup_planes    M=3 n_embd=16 n_vocab=8 group=4 dtype=bf16   device   embed_lookup_planes_bf16     rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=0.0e+00 ok
  moe_scatter            M=4 n_expert=4 top_k=2                       device   moe_scatter_i32              rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  moe_gather             M=2 n=16 top_k=2 dtype=bf16                  device   moe_gather_bf16              rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  quant_act_fp8          M=2 n=128 group=128 dtype=bf16 ue8m0=0       device   quant_act_fp8                rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-06 ok
  quant_act_fp8          M=2 n=128 group=32 dtype=bf16 ue8m0=0        device   quant_act_fp8_g32            rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-06 ok
  moe_gemm_q             M=2 N=64 K=128 n_expert=4 top_k=2 group=128 a_order=token dtype=mxfp4a8 N_odd=32 K_odd=128 parts=1 a_group=128 device   moe_gemm_mxfp4a8             rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=3.0e-02 ok
  ds41_pack3x3           M=1 n=4 merge=2 dtype=bf16                   device   ds41_pack3x3_bf16            rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  moe_scatter_inv        M=4 n_expert=4 top_k=2                       device   moe_scatter_inv_i32          rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=2.0e-02 ok
  moe_gather_inv         M=2 n=16 top_k=2 dtype=bf16                  device   moe_gather_inv_bf16          rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=6.0e-03 ok
  quant_act_fp8          M=2 n=64 group=32 dtype=bf16 ue8m0=1         device   quant_act_fp8_g32            rel=0.000e+00 max_abs=0.000e+00 max_rel=0.000e+00 tol=1.0e-06 ok
```

`36 checked, 36 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 6.647e-08`

The staged fixture supplies references for the 3 rows with no libref host row
(`ds41_pack3x3_bf16` from libref on constant M=1 coords; `moe_scatter_inv_i32` from libref
`moe_scatter` plus the inverse table; `moe_gather_inv_bf16` from libref `moe_gather` over the
inverse table's sorted equivalent); `moe_gemm_mxfp4a8` is exercised with canonical affine
encoding planes (FP4 codes selected, E8M0 block 32) so the bytes are nonzero, not the vacuous
all-zero draw. Coverage files list all 18 libr4d rows reached (14 in rec75, 4 in staged75),
0 rows deferred.

Explicit gaps — formats/rows/variants left unverified or not ported:

- Not ported rows (not hit by this tree's expert format): `moe_gemm_bf16`, `moe_gemm_w4a8` /
  `_mod4`, `moe_gemm_i8a8` / `_mod4`, `moe_gemm_iqr` / `_mod4`, `moe_gemm_w4a8i8` / `_mod4`,
  `quant_act_i8g`, `had_quant_act_i8g` / `_iq8r`, `rmsnorm_quant_fp8`, `gated_quant_fp8`,
  `gated_had_quant_fp8`, `gated_had_quant_i8g` / `_iq8r`, `gate_quant_fp8`,
  `gate_had_quant_i8g` / `_iq8r`. FP8 MoE GEMM row (`moe_gemm_fp8*`) is not in this libr4d
  table (dense fp8 lives outside the DS41 MoE rows).
- `tfq6` TensorFold decoders (`tfq6_dec_*`, tfq6 format) not ported: not a format this HF tree
  uses; still missing for TensorFold compatibility.
- DSpark drafter rows beyond `dspark_walk_step_f32` (slice 74; daily config uses spec-ngram-12,
  DSpark off): spechub propose/verify rows not ported.
- `moe_gemm_mxfp4a8` verified only token order, a_group 128, parts 1, single parity (N=64,
  K=128, n_expert 4, top_k 2); sorted order, a_group 32, parts > 1, `N_odd`/`K_odd` odd-expert
  paths, and larger shapes are unverified.
- `moe_scatter_i32` / `moe_scatter_inv_i32` Metal path is the single-threadgroup serial stable
  pass (correctness, not tuned for large T); `moe_gather` prepass tested only small T.
- `quant_roundtrip_fp8_bf16` tested `scale=ue8m0` (f32 scale untested); `quant_roundtrip_fp4_bf16`
  tested `scale=ue8m0` (`scale=e4m3` untested); `entry_store_bf16` tested bf16 cache only
  (e4m3 cache formats untested); `embed_lookup_planes_bf16` tested i8 codes + bf16 scale, table
  absent (u8/u4/i4 codes, f32/f16/fp8/e8m0 scales and table-present untested).
- `ds41_pack3x3_bf16` tested M=1, merge=2, bf16, constant coords h=w=1 (merge=3, f32, larger
  grids untested); `ds41_vit_rope2d_bf16` tested bf16 head_dim 8 (f32/other dims untested);
  `router_scored_topk` tested sigmoid (softmax/sqrtsoftplus untested; vl tested sqrtsoftplus);
  `stream_gate_add_bf16` tested with mask all zero; libref host row ignores the mask operand so
  nonzero-mask copy-h path is checked against the HIP row body only.

## Files

- `libr4d/r4d_ds41_*.hip` / `.inc` for MoE + quant rows (Metal siblings)
- `libr4d/r4d_ds41_moe.metal`, `libr4d/r4d_ds41_moe_metal.mm` (new Metal MoE/quant package)
- `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm` (slice-75 elem MSL + shims)
- `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/CMakeLists.txt`
- `arch/deepseek41/deepseek41.cpp` only if a probe changes
- `MEMORY.md`
