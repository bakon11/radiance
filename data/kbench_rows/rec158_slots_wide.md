# rec158_slots_wide.rkb — case manifest

4-case fixture added in slice 158 for the widened sparse slot band of `moe_gemm_ggml`
(`moe_gemm_ggml_dec256`, slot GEMV `gg_dec_moe_slg_iq2/iq3` at T=48/96/192 > 6*top_k = 36 and
T < 4*n_expert = 256). Format `RKB1` version 7, 1024 samples; source `158 crafted from rec97
native-block MoE (wide sparse band T=48/96/192)`; oracle `libref`; recorded `2026-12-27`; 20,367
bytes; sha256 `ef4d806c5542ec519f2c8eacad529b4acd0e0ccccb58b4156c191ecb5ca4d967`.

## Why crafted

`--record-rows` refuses native-block MoE cases (`its geometry changes a weight's shape`): the
fixture stores the weight as a native `WTAB u8 [n_expert, N, rb]` while the ref shape hook
describes the logical f32 `[n_expert, N, K]`. These four cases were crafted from the two
native-block MoE cases of `rec97_nax_i8.rkb` (token iq2 and sorted iq3), with `N=3072` (the
`moe_gemm_ggml_dec256` row's `N >= 3072` floor), `K=512` (multiple of 256), `n_expert=64`,
`top_k=6`, and M=8/16/32 so T = M*top_k = 48/96/192: all now satisfy the widened gate
`T < 4*n_expert` and `T > 6*top_k`, which the pre-change gate (`T <= 6*top_k`) rejected.
The libref answers were filled with `rad-kbench --ref libref --rerecord` on the Mac.

## The 4 cases

| # | case (band) | op | M | N / K | type | dtype | T / n_expert / top_k | drops |
|---|---|---|---|---|---:|---|---:|---:|
| 0 | `158 wide sparse slots iq2_xxs token M=8 N=3072 K=512 ne=64 k=6 T=48` | `moe_gemm_ggml` | 8 | N=3072 K=512 | iq2_xxs | bf16 | T=48 ne=64 top_k=6 (`a_order=token`) | 0 |
| 1 | `158 wide sparse slots iq3_xxs token M=16 N=3072 K=512 ne=64 k=6 T=96` | `moe_gemm_ggml` | 16 | N=3072 K=512 | iq3_xxs | bf16 | T=96 ne=64 top_k=6 (`a_order=token`) | 0 |
| 2 | `158 wide sparse slots iq2_xxs token M=32 N=3072 K=512 ne=64 k=6 T=192` | `moe_gemm_ggml` | 32 | N=3072 K=512 | iq2_xxs | bf16 | T=192 ne=64 top_k=6 (`a_order=token`) | 0 |
| 3 | `158 wide sparse slots iq3_xxs sorted drop4 M=32 N=3072 K=512 ne=64 k=6 T=192` | `moe_gemm_ggml` | 32 | N=3072 K=512 | iq3_xxs | bf16 | T=192 ne=64 top_k=6 (`a_order=sorted`) | 4 |

## Operands (from the file)

| # | x (IN) | WTAB (u8, idx_max 64) | sorted_tok (i32, unique) | expert_offset (i32, prefix) | OUT |
|---|---|---|---|---|---|
| 0 | `bf16 [8,512]` | `[64, 3072, 132]` (iq2_xxs blocks) | `[48]` idx_max 48 | `[65]` idx_max 49 | `bf16 [48,3072]` |
| 1 | `bf16 [16,512]` | `[64, 3072, 196]` (iq3_xxs blocks) | `[96]` idx_max 96 | `[65]` idx_max 97 | `bf16 [96,3072]` |
| 2 | `bf16 [32,512]` | `[64, 3072, 132]` (iq2_xxs blocks) | `[192]` idx_max 192 | `[65]` idx_max 193 | `bf16 [192,3072]` |
| 3 | `bf16 [192,512]` | `[64, 3072, 196]` (iq3_xxs blocks) | `[192]` idx_max 188 (`[188..192) = -1`) | `[65]` idx_max 189 | `bf16 [192,3072]` |

Seeds (`KfCase::seed`): `0x1580000000000001` … `0x1580000000000004`; `m` = M; `ref_n` =
147456 / 294912 / 589824 / 589824; `ref_nonfinite = 0` on all four. Case 3's `off[64]=188` leaves
`sorted_tok[188..192) = -1`, so the dropped rows check the slot kernel's zero-row write.

## Replay (Mac build, slice 158)

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec158_slots_wide.rkb --all-rows \
        --coverage data/kbench_rows --coverage-write

**14 checked, 14 passed, 0 failed, 0 skipped, 0 diverged, 0 capped; worst rel_l2 = 3.491e-05**
(`moe_gemm_ggml` tolerance is 3e-2; the slot kernel's f32 re-baseline vs libref's `gg_dot` order
is ~1e-4 on bf16 outputs). Rows reached: `moe_gemm_ggml_dec256` (the widened slot row),
`moe_gemm_ggml_qk256_gemv`, `moe_gemm_ggml_qk256_tiled`; libref `ref_moe_gemm_ggml`. Coverage
ratchets: `kbench_rows_rec158_slots_wide_libr4d.txt` (3 rows) and
`kbench_rows_rec158_slots_wide_libref.txt` (1 row).

The `moe_gemm_ggml_dec256` row constraint was widened from `M 1..6` to `M 1..64` so kbench selects
it for these multi-stream shapes (T = M*top_k; pre-change M<=6 implied T<=6*top_k).
