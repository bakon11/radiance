# rec93b_prefill.rkb — case manifest

Synthetic 8-case fixture added in slice 93b to exercise the M≥64 dense/MoE `matmul2d` paths,
`logits_gemm_ggml`, and `attn_sparse_sink` `mh8` (window + compressed). Format `RKB1` version 6,
1024 samples; source `93b synthetic prefill paths`, oracle `libref`, recorded `2026-12-22`;
44,056 bytes; sha256 `17b3a95649c638161ddde1cc4ad12a71d385cf1c9afe5a0a8b2030c2c0a929b1`.

Inputs and weights are drawn from each case's seed by `kf_draw` (no container is needed); the
reference answers are libref's. Replay (8 cases × libr4d + libref = 16 checked):

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec93b_prefill.rkb --all-rows

## The 8 cases

| # | case (band) | op | M | N / K (or vocab/embd) | type | dtype | T / n_expert / top_k | window / ratio / topk | latent_format |
|---|---|---|---|---:|---|---|---:|---|---|---|
| 0 | `93b synthetic gemm_nt_ggml q5_K M=68 N=200 K=512` | `gemm_nt_ggml` | 68 | N=200 K=512 | q5_K | bf16 | — | — | — |
| 1 | `93b synthetic gemm_nt_ggml q6_K M=68 N=200 K=512` | `gemm_nt_ggml` | 68 | N=200 K=512 | q6_K | bf16 | — | — | — |
| 2 | `93b synthetic gemm_nt_ggml q8_0 M=68 N=200 K=288` | `gemm_nt_ggml` | 68 | N=200 K=288 | q8_0 | bf16 | — | — | — |
| 3 | `93b synthetic logits_gemm_ggml q6_K M=68 n_vocab=200 n_embd=512` | `logits_gemm_ggml` | 68 | n_vocab=200 n_embd=512 | q6_K | bf16 | — | — | — |
| 4 | `93b synthetic moe_gemm_ggml iq2_xxs token M=65 N=200 K=512 ne=24 k=24` | `moe_gemm_ggml` | 65 | N=200 K=512 | iq2_xxs | bf16 | T=1560 n_expert=24 top_k=24 (`a_order=token`) | — | — |
| 5 | `93b synthetic moe_gemm_ggml iq3_xxs sorted M=65 N=200 K=512 ne=24 k=24` | `moe_gemm_ggml` | 65 | N=200 K=512 | iq3_xxs | bf16 | T=1560 n_expert=24 top_k=24 (`a_order=sorted`) | — | — |
| 6 | `93b synthetic attn_sparse_sink mh8 ratio0 window16 M=65 H=64` | `attn_sparse_sink` | 65 | heads=64 dim=512 | — | bf16 | — | window=16 ratio=0 topk=0 | unset |
| 7 | `93b synthetic attn_sparse_sink mh8 lf8 e4m3 ratio2 window16 topk16 M=65 H=64` | `attn_sparse_sink` | 65 | heads=64 dim=512 | — | bf16 | — | window=16 ratio=2 topk=16 | `e4m3_e4m3_16` |

Both attention cases carry `scale=0.044194173824159216` (`dim=512`).

## Operands and weight encodings (exact, from the file)

Dense weights are `WEIGHT f32 [N,K]` with an `affine` encoding (planes listed in file order;
`dtype:block rows×cols`):

- Cases 0/1/2 (q5_K/q6_K/q8_0, all selected planes):
  - q5_K: `codes:u5 1×1`, `scale:u6 1×32`, `scale.1:f16 1×256`, `min:u6 1×32`, `min.1:f16 1×256`.
  - q6_K: `codes:i6 1×1`, `scale:i8 1×16`, `scale.1:f16 1×256`.
  - q8_0: `codes:i8 1×1`, `scale:f16 1×32`.
- Case 3 uses the same q6_K encoding; its `x` is `bf16 [68,512]`, weight `f32 [200,512]`, and the
  output is `f32 [68,200]` (the three dense GEMMs output `bf16 [68,200]`).

MoE cases (`WTAB u8` is the native U8 block table, drawn as index values 0..63 because its
`idx_max=64`, so the f16 scales stay finite):

| # | x (IN) | WTAB (u8) | token ids (i32, unique) | expert offsets (i32 prefix) | OUT |
|---|---|---|---|---|---|
| 4 | `bf16 [65,512]` | `[24, 200, 132]` (iq2_xxs blocks) | `[1560]` idx_max 1560 | `[25]` idx_max 1561 | `bf16 [1560,200]` |
| 5 | `bf16 [1560,512]` | `[24, 200, 196]` (iq3_xxs blocks) | `[1560]` idx_max 1560 | `[25]` idx_max 1561 | `bf16 [1560,200]` |

Attention cases (operands 0..10; absent slots are marked —):

| slot (role) | case 6 (ratio 0) | case 7 (ratio 2, latent) |
|---|---|---|
| 0 IN q | `bf16 [65,32768]` | `bf16 [65,32768]` |
| 1 IN kv | `bf16 [18,1,4,512]` | `bf16 [18,1,4,512]` |
| 2 IN k_idx | `i32 [1,18]` idx_max 18 | `i32 [1,18]` idx_max 18 |
| 3 IN positions | `i32 [1]` idx_max 66 | `i32 [1]` idx_max 66 |
| 4 IN latent | absent | `fp8_e4m3 [66,1,2,272]` |
| 5 IN latent_idx | absent | `i32 [1,66]` idx_max 66 |
| 6 IN topk_idx | absent | `i32 [65,16]` idx_max 66 |
| 7 IN sink/topk pos | `i32 [65]` idx_max 65 | `i32 [65]` idx_max 65 |
| 8 IN cu_seqlens | `i32 [2]` (cu) idx_max 65 | `i32 [2]` (cu) idx_max 65 |
| 9 WEIGHT `plain` | `f32 [64]`, planes `codes:f32 1×1` | `f32 [64]`, planes `codes:f32 1×1` |
| 10 OUT | `bf16 [65,32768]` | `bf16 [65,32768]` |

Seeds (`KfCase::seed`): case 0 `0x4b76a75c94e57be2`, 1 `0x4b76a75c94e57be1`, 2
`0xb30c8ae44d51402c`, 3 `0x444e19c728aac37`, 4 `0x34408a509cbb88bc`, 5 `0x34408a509cbb88bf`, 6
`0x64faf57c86397b0e`, 7 `0x64faf57c86397b01`. `m` equals M above; outputs store the libref
reference (`ref_n` = 13600 for dense, 312000 for MoE, 2129920 for attention, `ref_nonfinite=0`).

## Byte-identity re-record check (run on the Mac build, 2026-12-22)

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec93b_prefill.rkb --ref libref \
        --rerecord ~/m93b/rec93c_rerec.rkb

Prints `recorded 8 case(s) to .../rec93c_rerec.rkb with libref's answers (0 dropped)`; `cmp -s`
against the fixture is exit 0 and both files hash to the sha256 above (same `recorded` date,
2026-12-22).
