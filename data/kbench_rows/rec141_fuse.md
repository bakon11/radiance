# rec141_fuse.rkb — case manifest

7-case fixture added in slice 141 for the decode glue folds: the `o_rope` epilogue folded into
`ds_attn_dec_sgmm` (three `rec140` attention cases re-issued with `o_rope_rot=64`,
`o_rope_off=448`, `o_rope_block=32` and a `cos_sin` operand), plus four new GGUF rows:
`gemm_nt_ggml_rope` and `gemm_nt_ggml_gated` on both the q6_K (qk256) and q8_0 (qk32) paths.
Format `RKB1` version 7, 1024 samples; source `141 crafted: rec140 attn cases with o_f fold +
GGUF linear rope/gated cases (rec122 q6_K / rec93b q8_0 weights)`; oracle `libref`; recorded
`2026-12-26` on the Mac build; 37,404 bytes; sha256
`ce628e9f5fdfcad969712ac35d89807130935f89d4282e702448df3432237946`.

## Why crafted

The prior fixtures cover the separate `attn_sparse_sink` merge and the standalone
`gemm_nt_ggml`/`rope`/`swiglu_clamped` rows, but not the fused epilogues. This fixture drives
the `o_rope`/`cos_sin` extension of `attn_sparse_sink` at M=4 (ratio-2 lf8, ratio-0 window-only
and ratio-2 bf16 cases) and the new `gemm_nt_ggml_rope` / `gemm_nt_ggml_gated` col/warr rows
with copied real q6_K (`rec122_glue` weight `[512,5120]`) and q8_0 (`rec93b_prefill` weight
`[200,288]`) encodings. Answers were filled with
`rad-kbench --kernels libr4d,libref --ref libref --rerecord` on the Mac build (0 dropped).

Replay on the Mac build: **14 checked, 14 passed, 0 failed, 0 skipped, 0 diverged, 0 capped;
worst rel_l2 = 1.952e-04** (7 cases x libr4d + libref; 7 cases in guarded allocations, 0
overruns). Coverage ratchets: 5 libr4d rows reached (`ds41_attn_sparse_sink_d512_bf16`,
`gemm_nt_ggml_gated_qk256_bf16`, `gemm_nt_ggml_gated_qk32_bf16`,
`gemm_nt_ggml_rope_qk256_bf16`, `gemm_nt_ggml_rope_qk32_bf16`) and 3 libref rows
(`ref_attn_sparse_sink`, `ref_gemm_nt_ggml_gated`, `ref_gemm_nt_ggml_rope`).

## The 7 cases

| # | band | M | shape / path |
|---|---|---:|---|
| 0 | `141 attn decode sgmm lf8 e4m3 ratio2 window16 topk16 M=4 H=64 + o_rope` | 4 | attn qk256, hd 512, rot 64, off 448 |
| 1 | `141 attn decode sgmm bf16 ratio0 window16 M=4 H=64 + o_rope` | 4 | attention window-only case |
| 2 | `141 attn decode sgmm bf16 ratio2 window16 topk16 M=4 H=64 + o_rope` | 4 | attention bf16 ratio-2 case |
| 3 | `141 q6_K rope M=4` | 4 | `gemm_nt_ggml_rope` qk256, K 5120, N 512 |
| 4 | `141 q6_K gated M=4` | 4 | `gemm_nt_ggml_gated` qk256, K 5120, N 512, limit 10 |
| 5 | `141 q8_0 rope M=4` | 4 | `gemm_nt_ggml_rope` qk32, K 288, N 200 |
| 6 | `141 q8_0 gated M=4` | 4 | `gemm_nt_ggml_gated` qk32, K 288, N 200, limit 10 |

## Replay

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec141_fuse.rkb --all-rows \
        --coverage data/kbench_rows

Measured on the Mac build (2026-12-26): 14 checked, 14 passed, 0 failed, 0 skipped, 0
diverged, 0 capped; worst rel_l2 = 1.952e-04.
