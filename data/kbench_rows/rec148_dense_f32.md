# rec148_dense_f32.rkb — case manifest

46-case fixture recorded by slice 148 for the `gemm_nt_f32` family the new Metal 4 tensor kernel
serves (`ds_nax_gemm_nt_f32`: bf16 activations × bf16 or f32 weights → f32, M ≥ 64). Format `RKB1`
version 7, 1024 samples; source `ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`;
recorded `2026-12-27` on the Mac build with
`rad-kbench -m <model.rad> --op gemm_nt_f32 --max-tok 65 --max-cases 1 --record rec148_dense_f32.rkb`;
221,322 bytes; sha256 `9848272ed3bcd1bbc6176097b5b7f6176af277c8b7bf54f23843e8f8102a30bd`.

## Why

Nothing in the existing fixtures records `gemm_nt_f32`: the router (`N=384 K=5120`, f32 weights) and
the compressor `attn_compressor_kvg` (`N=1024 K=5120`, bf16 weights) had no kbench oracle row, so the
new default-on kernel path (M ≥ 64) ran nowhere in the replay suite. `--max-tok 65` sweeps M up to 65
and hits M=64/65 on the new path beside the narrow old-path tails; `--max-cases 1` collapses the
62-per-layer duplicates to one per distinct geometry.

## Replay

    rad-kbench --home build/radiance_home \
        --fixture data/kbench_rows/rec148_dense_f32.rkb --all-rows \
        --coverage data/kbench_rows

Default (new kernel on): **92 checked, 92 passed, worst rel_l2 = 2.640e-04** (46 cases, 2 guarded
outputs each; f32 weights round to half once per tile, bf16-weight cases exact in half inside half's
normal range). Rollback `RADIANCE_DENSE_F32_NAX=0`: 92/92, worst rel_l2 = 1.857e-06 — the fixture
distinguishes the two paths, and `--record`'s own model run against libref agreed on the container's
bytes (23 checked, 23 passed, worst rel_l2 = 2.071e-04). Coverage rows: `gemm_nt_f32_bf16`
(libr4d), `ref_gemm_nt_f32` (libref).
