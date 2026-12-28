# rec160_gemm_nt_bf16.rkb — case manifest

574-case fixture recorded by slice 160 for the `gemm_nt` family's bf16-weight prefill path the
Metal 4 tensor kernel now serves (`ds_nax_gemm_nt_f32`: bf16 activations × bf16 weights → f32
scratch, cast to bf16; M ≥ 64). Format `RKB1` version 7, 1024 samples; source
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`; recorded `2026-12-27` on
the Mac build with

    rad-kbench -m <model.rad> --op gemm_nt --max-tok 65 --max-cases 1 --record rec160_gemm_nt_bf16.rkb

3,542,400 bytes; sha256 `4c9e562f373e06cbb5c550c676938d1036accd02a240e9a06d7259ecee151760`.
`--op gemm_nt` is a prefix match, so the fixture also carries the other `gemm_nt*` ops
(`gemm_nt_bias`, `gemm_nt_ggml*`, `gemm_nt_f32`) beside `gemm_nt`: that is why it is 574 cases
and why `--coverage` lists 11 libr4d rows. `--max-tok 65` sweeps M through 64/65, so the new
M ≥ 64 path runs beside the old M < 64 bucket path (26 cases at M=64/65).

## Replay

    rad-kbench --home build/radiance_home \
        --fixture data/kbench_rows/rec160_gemm_nt_bf16.rkb --no-ref -v

`gemm_bf16_nt` (the `gemm_nt` row this slice changed): **190 cases, 0 failed, worst rel_l2 =
3.607e-05, worst max_rel = 5.806e-02** (max_rel is on near-zero elements). The whole 574-case
replay is `535 passed, 39 failed`; the 39 are the other `gemm_nt_ggml*` rows at synthetic-weight
cases (`gemm_nt_ggml_qk256_tiled` 26, `_qk32_tiled` 4, `gemm_nt_ggml2` 6, `gemm_nt_ggml8` 3) and
are **identical on the rollback arm `RADIANCE_DENSE_BF16_NAX=0`** (same 535/39, same worst
rel_l2 = 1.168e+00), i.e. pre-existing and untouched by this slice. Full replay with the libref
oracle (`--all-rows`) reads `1298 checked, 1256 passed, 42 failed` (the extra 3 are the same
pre-existing rows on the reference side).

## Why

`gemm_nt` at M ≥ 64 (attention `q_b`/`wo_b`, indexer `q_b`, `N=4096 K=1280`) was still on the
scalar one-warp-four-column body (`ds_gn_c4_body`), 101.8 ms of a 6144-token prefill chunk
(91.1 ms on `N=4096 K=1280` alone). With `RADIANCE_DENSE_BF16_NAX` default on (rollback `=0`) it
runs the slice-148 tensor-op kernel and casts the f32 accumulator to bf16: family 101.8 → 7.4
ms/chunk (−92.8 %).

Coverage rows: `kbench_rows_rec160_gemm_nt_bf16_libr4d.txt` (11), `..._libref.txt` (8).
