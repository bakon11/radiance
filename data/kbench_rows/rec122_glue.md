# rec122_glue.rkb — case manifest

Row fixture added in slice 122 for the Metal decode glue rows: `gemm_nt_ggml2_qk256_bf16`,
`gemm_nt_ggml8_qk256_bf16` and `rmsnorm_rope_roundtrip_store_bf16`. Format `RKB1` version 7, 1024
samples; source `ds41.skel.rad` (a metadata-only skeleton of
`radiance-ds41/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`); oracle `libref`;
recorded 2026-12-24; 517,679 bytes; sha256
`4408b9a1617f8cb2674b5034f1580adc430bc3d3aa968baac6e9fbd62c2258d4`.

## How it was recorded

The ops are declared by `arch/deepseek41` with 2-weight and 24-operand schemas and a banded `M`;
`--record-rows` only moves an existing case of the same op, so the fixture is a `--record` run
over the DS41 skeleton (weights are drawn from seeds — the shape hooks describe the wave weights
in the float logical form, so no container bytes are needed):

    rad-kbench -m ~/ai/models/radiance-ds41/ds41-1214-...rad --skeleton /tmp/ds41.skel.rad
    rad-kbench -m /tmp/ds41.skel.rad --home <home> --ref libref --max-cases 1 \
        --op gemm_nt_ggml2 --op gemm_nt_ggml8 --op rmsnorm_rope_roundtrip_store \
        --record data/kbench_rows/rec122_glue.rkb

`libref` serves the three ops through `ref_gemm_nt_ggml2`, `ref_gemm_nt_ggml8`
(`libref/ref_ggml.cpp`, `gemm_ggml_one` — the same dot `gemm_nt_ggml` uses) and
`ref_rmsnorm_rope_roundtrip_store` (`libref/ref_attn.cpp`: `ref_rmsnorm` into y, `ref_rope_rows`
over y, `ref_quant_roundtrip` of y, then `ref_kv_store` of its two halves — the four unfused
calls, in order).

## The 32 cases

| # | op | geometry | cases |
|---|---|---|---:|
| 0–9 | `rmsnorm_rope_roundtrip_store` | n=512 n_head=1 head_dim=512 rot=64 off=448 gptj inverse=0 block=32 block_size=16 fp8_e4m3/ue8m0 bf16 | M = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 |
| 10–12 | `gemm_nt_ggml2` | K=5120 N0=1280 N1=512 type=q6_K bf16 | M = 2, 4, 6 |
| 13–15 | `gemm_nt_ggml8` | K=4096 N=1024 type=q6_K bf16 | M = 2, 4, 6 |
| 16–25 | `rmsnorm_rope_roundtrip_store` | as 0–9 (the second declared instance) | M = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 |
| 26–28 | `gemm_nt_ggml2` | K=5120 N0=1280 N1=512 type=q5_K bf16 | M = 2, 4, 6 |
| 29–31 | `gemm_nt_ggml8` | K=4096 N=1024 type=q5_K bf16 | M = 2, 4, 6 |

## Replay (Mac, slice-122 snapshot)

    rad-kbench --home <home> --kernels libr4d,libref \
        --fixture data/kbench_rows/rec122_glue.rkb --all-rows \
        --coverage data/kbench_rows

`64 checked, 64 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 6.821e-04`
(32 cases × 2 libraries; tolerances: gemm 8e-3, norm 4e-3; the `rmsnorm_rope_roundtrip_store`
row is bit-exact on 18 of 20 cases, 6.821e-04 / 1.504e-05 on M=256 / M=512 — the device row's
bf16 sums vs libref's f32 ones). Coverage ratchets `kbench_rows_rec122_glue_{libr4d,libref}.txt`
written; rows reached: `gemm_nt_ggml2_qk256_bf16`, `gemm_nt_ggml8_qk256_bf16`,
`rmsnorm_rope_roundtrip_store_bf16` and `ref_gemm_nt_ggml2`, `ref_gemm_nt_ggml8`,
`ref_rmsnorm_rope_roundtrip_store`. The `*_qk32_bf16` rows (q8_0 / iq4_nl) are declared and not
reached by this fixture: the model's weights are q5_K / q6_K.

Note: the wave cases are the float-logical-weight form (the shape hooks describe `[N, K]` f32);
the q6_K/q5_K `type` still carries the block size, and the launchers take that path (ty 7) for
those cases. The native-block path is the battery's (bit-exact content) and the
`gemm_nt_ggml`-family rows' own fixtures.
