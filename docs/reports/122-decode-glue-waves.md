# 122 — decode glue folds + projection waves

**Result:** folded the window key's `rmsnorm_rope_roundtrip` and its `kv_store` into one Metal
launch (`ds_norm_rope_store`, op `rmsnorm_rope_roundtrip_store`) and added two GGUF projection
waves on the existing `gg_g8_m*` kernel: `gemm_nt_ggml2` (q_a + wkv, one M/K/type, two N) and
`gemm_nt_ggml8` (wo_a's eight output groups, per-slot a/w/y). **Bit-exact**: every battery
prompt's content is byte-identical to the base build on all 6 prompts, before and after the
8-way wave. Row bench (M=6): kv fold **1.36×** (0.0097→0.0071 ms, 43 calls = −0.11 ms/step,
bitdiff y 0/3072 cache 0/65536); 2-way wave **1.56×** (0.0399→0.0256 ms, 40 layers = −0.57
ms/step, bitdiff 0); 8-way wave 0.1341→0.0667 ms (2.01×, 40 layers = −2.69 ms/step, bench
readback unresolved — see below). Paired quiet battery (pairs 5–7 at the final tip): per-token
decode **−0.17 to −0.47 ms/token (−1.0 to −1.2 %)** on all six prompts (`code` 2302.2→2275.8,
`doc` 2857.9→2826.0, `haiku` 953.1→942.4); prefill `prompt_ms` flat (150.1→150.0 code,
2484.8→2479.5 doc). Graph 1842→1962 declared ops (+40 each of the three new ops), **0** device
bands unresolved. kbench unchanged from base (824 checked, 821 passed, the same 3 pre-existing
failures). Gate PASS
(`20873e0297eafd33`, rebased tip). Far short of the plan's −6..−8 ms/step estimate: measured −1.1 %.

## What changed

- **`libr4d/r4d_ds41_attn.metal`** — `ds_norm_rope_store`: `ds_norm_rope_rows_roundtrip`'s body
  plus `ds_kv_store_bf16`'s scatter of the finished row (its first n/2 words k, second n/2 v) into
  the paged cache at `slot_mapping`, in the same launch: the same row sum, rope pair and quant
  block, so the row and every stored word are the two kernels' bytes.
- **`libr4d/r4d_ds41_attn_metal.mm`** — `P_NRS` pipe + name, `NormRopeStoreA`, `norm_rope_store_m`
  (band: one head, gptj, even head_dim and off, block 32, cache head_dim n/2, block its shape[2]),
  export `r4d_rad_rmsnorm_rope_roundtrip_store`.
- **`libr4d/r4d_ds41_ggml.metal`** — `GgG8Args` gains `nn[8]` (per-slot rows) and `yl[8]` (per-slot
  output pitch); `GG_G8_KERNEL` walks the prefix sums and passes `yl[g]`. The 8-slot callers set
  `nn[i]=N`, `yl[i]=y_ld` (behaviour unchanged).
- **`libr4d/r4d_ds41_ggml_metal.mm`** — `GgG8ArgsM` mirrored; `gg_multi2_m` (operands a, b0, b1, y0,
  y1; params M/K/N0/N1) and `gg_multi8_m` (a0..a7, b0..b7, y0..y7; params M/K/N) on
  `g_pipe_g8[M-2]`, same `metal_launch` as `gg_warr_m6`; exports `r4d_rad_gemm_nt_ggml2` /
  `r4d_rad_gemm_nt_ggml8`. Both stay in the M 2..6 decode band; outside it the arch keeps the
  single `gemm_nt_ggml` launches.
- **`libr4d/r4d_ds41_ggml_layout.cpp`** — `gg_check` accepts any weight operand (`operand >= 1`):
  `gemm_nt_ggml2` / `gemm_nt_ggml8` hold 2 / 8 weight operands of one `type` and `K`, so the same
  plane check and relayout serve each of them.
- **`libr4d/r4d_ds41_ggml_shapes.inc` + `ggml.h`** — `r4d_shape_gemm_nt_ggml2` /
  `r4d_shape_gemm_nt_ggml8` operand descriptions (a_i, b_i in the float logical form, y_i).
- **`libr4d/r4d_ds41_ggml_metal_rows.cpp`** — rows `gemm_nt_ggml2_bf16`, `gemm_nt_ggml8_bf16`
  (layout/relayout/shape/unrelayout hooks) and `rmsnorm_rope_roundtrip_store_bf16` with their
  constraints.
- **`abi/rad_op_schemas.h`** — the three schemas (`gemm_nt_ggml2`, `gemm_nt_ggml8`,
  `rmsnorm_rope_roundtrip_store`), inserted in table order.
- **`arch/deepseek41/deepseek41.cpp`** — `ggml_wave2` (q_a + kv_g: one K, one GGUF type, both from
  xn — the pair replaces the two `q_a()`/`kv_g()` issues at T 2..6), `ggml_wave8` (the eight wo_a
  groups at T 2..6, issued in `issue_output_groups`), `kv_store_rt` (`kv_f` + `kv_st` in one op,
  issued where `kv_f` was, all rows); `Layer::kv_fs/qkv_wave/oa_wave`.
- **`tests/deepseek41_test.cpp`** — the fused-window-key issue test follows the fused store op
  (`L.kv_fs`) when it is declared.

## Row bench (`~/.hermes/cache/scratch/m122/bench122.mm`, M=6 real shapes, GPU-only, median of 5 × 50)

| op | shapes | ms/call | per step |
|---|---|---|---|
| `ds_mhc_post_collapse_norm` | 6 × 5120, hc 4 | 0.0380 | ×81 = 3.07 |
| `ds_mhc_mix_part_q` + `_fin` | 6 × 5120, hc 4, 20 iters | 0.0470 | ×86 = 4.05 |
| `ds_rope_rows` | 64 heads × 512 | 0.0133 | ×43 = 0.57 |
| `ds_rope_rows_roundtrip` | n=32768 | 0.0072 | ×43 = 0.31 |
| `ds_rmsnorm_row` | n=1280 | 0.0072 | ×43 = 0.31 |
| `kv` chain → `ds_norm_rope_store` | hd=512, block 32→16 | 0.0097 → 0.0071 | **1.36×**, 43 calls −0.11 |
| `gg_warr_m6` ×2 → `gg_g8_m6` (nn 1280+512) | 5120 K, q6_K | 0.0399 → 0.0256 | **1.56×**, 40 layers −0.57 |
| `gg_warr_m6` ×8 → `gg_g8_m6` (nn 1024×8) | 4096 K, q6_K | 0.1341 → 0.0667 | 2.01×, 40 layers −2.69 |

Bit-exact in the harness: `kv` y 0/3072 and cache 0/65536 differ; `wave` y0 0/7680, y1 0/3072.
The `wave8` readback printed 49152/49152: in that harness mode `[buffer gpuAddress]` and
`[buffer contents]` are different VAs (the engine's own buffers are fine — the battery content is
identical, which is the bit-exact evidence for that row), and the timing differs with the pointer
kind (2.01× with gpuAddress, 1.0× with contents) — unresolved harness quirk, not chased.

## Paired battery (`:8020`, quiet gated on tensorfold, base = `snap_base` at `cafdb79e`)

| prompt | n | base ms | slice ms | Δ ms/token | Δ % | prompt_ms |
|---|---|---|---|---|---|---|
| 29x37 | 3 | 59.7 | 59.0 | −0.21 | −1.1 | 1894 → 1947 |
| haiku | 23 | 953.1 | 942.4 | −0.47 | −1.1 | 205.5 → 204.3 |
| 17x23 | 8 | 123.9 | 122.5 | −0.17 | −1.1 | 150.0 → 149.9 |
| hello | 8 | 186.8 | 184.7 | −0.27 | −1.1 | 60.0 → 59.3 |
| code | 128 | 2302.2 | 2275.8 | −0.21 | −1.1 | 150.1 → 150.0 |
| doc | 128 | 2857.9 | 2826.0 | −0.25 | −1.1 | 2484.8 → 2479.5 |

Content identical on all six prompts (base = slice = earlier 2-wave-only build). Pairs 2–4 (2-way
wave only) measured the same −0.19..−0.45 ms/token; the 8-way wave added ~0.02. The daily's
`vllm:num_requests_running` gauge is stuck at 1 (flat `prompt_tokens`; noted in 117), so the gate
is tensorfold==0 only and maxv is recorded (1).

## Notes

- Estimate missed: the plan's −6..−8 ms/step assumed the removed launches cost like the 112
  profile's glue; in a saturated step consecutive dispatches overlap and merging them only recovers
  the queue gaps. 120 found the same for `down_reduce_combpost` (dropped there, 0.66×).
- `mhc_post_collapse_rmsnorm` (81/step), `rmsnorm_rope_roundtrip` (q) and `swiglu_clamped` (86/step)
  are already fused ops (112/114); what remains large in the profile is the `mhc_mix` pair
  (86 calls, 172 launches, 2 launches per layer because of its two-stage reduction) — not a glue
  fold, a redesign.
- Host: 200/202 fast tests pass (2 skipped as on base). One gate run failed on
  `tokenizer_perf_test` under parallel ctest load; it passes alone and on the re-run.
- kbench: 824 checked, 821 passed, 3 failed (`rope_table_f32` rel 3.25e-1, `sample_penalties` ×2
  exact) — the same three on base; libr4d 456→459 declared rows.
- Gate: PASS `20873e0297eafd33` on `1bdd9bdc`, the rebased tip (base `mac/metal` @ `9a034c2f`, 120
  merged); the same tree before the rebase was `2488b015c1b3bf13` on `51743799`. `build-host`,
  `build-mac`, `smoke-mac`.
