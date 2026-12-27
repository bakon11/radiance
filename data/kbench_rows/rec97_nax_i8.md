# rec97_nax_i8.rkb — case manifest

2-case fixture added in slice 97 for the int8 NAX MoE prefill kernel (`gg_nax_moe_i8_iq2` /
`gg_nax_moe_i8_iq3`). It is the `moe_gemm_ggml` subset of `rec93b_prefill.rkb` (its cases 4 and 5),
re-recorded with `--op moe_gemm_ggml --rerecord`; same cases, seeds and libref answers. Format
`RKB1` version 6, 1024 samples; source `93b synthetic prefill paths`, oracle `libref`, recorded
`2026-12-22`; 10,197 bytes; sha256
`b26aa63a1b47fc4ab102a4eff9de890629d6c10bee888e7b4f09801c20558400`.

Both cases satisfy the i8 dispatch gate (`T = 1560 >= 24 * 24 = 576`, `K = 512 % 256 == 0`), so a
replay exercises the new kernel on the Mac build. Replay (2 cases × libr4d + libref = 4 checked):

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec97_nax_i8.rkb --all-rows

## The 2 cases

| # | case (band) | op | M | N / K | type | dtype | T / n_expert / top_k |
|---|---|---|---|---|---:|---|---:|
| 0 | `93b synthetic moe_gemm_ggml iq2_xxs token M=65 N=200 K=512 ne=24 k=24` | `moe_gemm_ggml` | 65 | N=200 K=512 | iq2_xxs | bf16 | T=1560 n_expert=24 top_k=24 (`a_order=token`) |
| 1 | `93b synthetic moe_gemm_ggml iq3_xxs sorted M=65 N=200 K=512 ne=24 k=24` | `moe_gemm_ggml` | 65 | N=200 K=512 | iq3_xxs | bf16 | T=1560 n_expert=24 top_k=24 (`a_order=sorted`) |

Operands (from the file):

| # | x (IN) | WTAB (u8) | token ids (i32) | expert offsets (i32 prefix) | OUT |
|---|---|---|---|---|---|
| 0 | `bf16 [65,512]` | `[24, 200, 132]` (iq2_xxs blocks) | `[1560]` idx_max 1560 | `[25]` idx_max 1561 | `bf16 [1560,200]` |
| 1 | `bf16 [1560,512]` | `[24, 200, 196]` (iq3_xxs blocks) | `[1560]` idx_max 1560 | `[25]` idx_max 1561 | `bf16 [1560,200]` |

Seeds (`KfCase::seed`): case 0 `0x34408a509cbb88bc`, case 1 `0x34408a509cbb88bf`; `m` equals M;
`ref_n` = 312000 for both, `ref_nonfinite=0`.

Measured on the Mac build (2026-12-22): `4 checked, 4 passed, 0 failed, 0 skipped, 0 diverged, 0
capped. worst rel_l2 = 7.390e-03` (int8 per-128 activation quant against libref's bf16/half path;
the `moe_gemm_ggml` tolerance is 3e-2). The same two cases inside `rec93b_prefill.rkb` move from
`1.008e-03` (half kernel) to `7.390e-03` now that they take the i8 path; the other six cases stay
≤`1.008e-03`.

## Byte-identity re-record check (run on the Mac build, 2026-12-22)

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture ~/m97/rec97_nax_i8.rkb --ref libref --rerecord ~/m97/rec97_rr.rkb

`cmp -s` against the fixture is exit 0 and both files hash to the sha256 above (same recorded
date, 2026-12-22).
