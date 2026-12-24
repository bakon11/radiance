# rec116_slots.rkb — case manifest

Synthetic 2-case fixture added in slice 116 for the sparse decode band of
`moe_gemm_ggml_dec256` (`gg_dec_moe_slots_iq2` / `gg_dec_moe_slots_iq3`: TF-style slot GEMV),
including a dropped-slot routing case. Format `RKB1` version 7, 1024 samples; source `116 crafted
from rec97 native-block MoE (sparse band)`; oracle `libref`; recorded `2026-12-24`; 10,217 bytes;
sha256 `627f31451e61bc538f871c969734c4f99ed786f8f50e64472d4b586ff45574f9`.

## Why crafted

`--record-rows` refuses native-block MoE cases (`its geometry changes a weight's shape`): the
fixture stores the weight as a native `WTAB u8 [n_expert, N, rb]` while the ref shape hook
describes the logical f32 `[n_expert, N, K]`. These two cases are the two native-block MoE cases
of `rec97_nax_i8.rkb` with `M=2`, `T=48`, `N=3072`: DS41 sparse routing (`T < 4*n_expert` with
`n_expert=24`, `top_k=24`) so the runtime gate takes the slice-116 slot kernel; case 1 is
`sorted` with 4 dropped slots (`sorted_tok` `idx_max=44`, `expert_offset` `idx_max=45` so
`off[24] = 44 < T = 48`, `sorted_tok[44..48) = -1`); their libref answers were filled with
`rad-kbench --ref libref --rerecord` on the Mac.

## The 2 cases

| # | case (band) | op | M | N / K | type | dtype | T / n_expert / top_k | drops |
|---|---|---|---|---|---:|---|---:|---:|
| 0 | `116 sparse-band slots iq2_xxs token M=2 N=3072 K=512 ne=24 k=24` | `moe_gemm_ggml` | 2 | N=3072 K=512 | iq2_xxs | bf16 | T=48 n_expert=24 top_k=24 (`a_order=token`) | 0 |
| 1 | `116 sparse-band slots iq3_xxs sorted drop4 M=2 N=3072 K=512 ne=24 k=24` | `moe_gemm_ggml` | 2 | N=3072 K=512 | iq3_xxs | bf16 | T=48 n_expert=24 top_k=24 (`a_order=sorted`) | 4 |

## Operands (from the file)

| # | x (IN) | WTAB (u8, idx_max 64) | sorted_tok (i32) | expert_offset (i32, prefix) | OUT |
|---|---|---|---|---|---|
| 0 | `bf16 [2,512]` | `[24, 3072, 132]` (iq2_xxs blocks) | `[48]` idx_max 48 | `[25]` idx_max 49 | `bf16 [48,3072]` |
| 1 | `bf16 [48,512]` | `[24, 3072, 196]` (iq3_xxs blocks) | `[48]` idx_max 44 | `[25]` idx_max 45 | `bf16 [48,3072]` |

Seeds (`KfCase::seed`): case 0 `0x34408a509cbb88bc`, case 1 `0x34408a509cbb88bf`; `m` = 2.

## Replay (Mac, slice-116 snapshot)

    rad-kbench --home ./radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec116_slots.rkb --all-rows \
        --coverage data/kbench_rows

`8 checked, 8 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 7.785e-05`
(libr4d slot kernel vs libref gg_dot; `moe_gemm_ggml` tolerance 3e-2; the deterministic f32
per-unit re-baseline is ~1e-6 per output, bf16 1-2 ulp on 0.05 % of random weights). Coverage
ratchets `kbench_rows_rec116_slots_{libr4d,libref}.txt` written; rows reached
`moe_gemm_ggml_dec256` (+ the qk256 rows), `ref_moe_gemm_ggml`.
