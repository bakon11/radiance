# rec138_fuse.rkb — case manifest

6-case fixture added in 138-fix for slice 138's decode glue folds: `ds_mhc_mix_qf`
(`mhc_mix`), `ds_mhc_collapse_norm` (`mhc_collapse_rmsnorm`) and `ds_pcn_mix_qf` (the 15-operand
`mhc_post_collapse_rmsnorm`), plus the 9-operand `mhc_post_collapse_rmsnorm` path (trailing mix
operands absent). Format `RKB1` version 7, 1024 samples; source `138 crafted: mhc_mix qf,
mhc_collapse_rmsnorm, 15-op mhc_post_collapse_rmsnorm hc=4 qf and 9-op (odd-width hc=3 case in
rec138_pcn_hc3), no encodings`; oracle `libref`; recorded `2026-12-26` on the Mac build; 54,087
bytes; sha256 `7467737b70039e358c15ce9c92e8f2cb2dce6def06f84439fc2ae731839d12e8`.

The odd-width `mhc_post_collapse_rmsnorm` case (hc=3, n=513) and the hc=3 15-op case live in
`rec138_pcn_hc3.rkb`.

## Why crafted

The new kernels are internal to existing op rows, so the rec78 `mhc_mix_bf16` cases (model-width
n, rows=1) never dispatch the qf path. This fixture drives the decode band directly: `mhc_mix`
and `mhc_collapse_rmsnorm` at hc=4 and hc=3, and the 15-op `mhc_post_collapse_rmsnorm` at hc=4
(rows=4, even width) plus the 9-operand form with the trailing mix operands absent. `libref`
gained host rows for `mhc_collapse_rmsnorm` and `mhc_post_collapse_rmsnorm` (chained from the
same per-step stored-rounding primitives), so answers are libref's; `libavx` and `ref_test` /
`avx_cases` cover the same rows. Answers were filled with
`rad-kbench --kernels libr4d,libref --ref libref --rerecord` on the Mac build (0 dropped).

Replay on the Mac build: **12 checked, 12 passed, 0 failed, 0 skipped, 0 diverged, 0 capped;
worst rel_l2 = 6.758e-05** (6 cases x libr4d + libref; 6 cases in guarded allocations, 0 wrote
outside one). `RAD_R4D_TRACE=1` shows the dispatched kernels: `ds_mhc_mix_qf` x2,
`ds_mhc_collapse_norm` x2, `ds_pcn_mix_qf` x1, `ds_mhc_post_collapse_norm` x1. Coverage
ratchets: 3 libr4d rows reached (`mhc_mix_bf16`, `mhc_collapse_rmsnorm_bf16`,
`mhc_post_collapse_rmsnorm_bf16`) and 3 libref rows (`ref_mhc_mix`, `ref_mhc_collapse_rmsnorm`,
`ref_mhc_post_collapse_rmsnorm`).

## The 6 cases

| # | band | M | shape / path |
|---|---|---:|---|
| 0 | `138 mhc_mix qf hc=4 n=512 M=4` | 4 | `mhc_mix` qf, hc=4, width 2048 |
| 1 | `138 mhc_mix qf hc=3 n=512 M=1` | 1 | `mhc_mix` qf, hc=3, width 1536 |
| 2 | `138 collapse_norm hc=4 n=512 M=4` | 4 | `mhc_collapse_rmsnorm`, hc=4 |
| 3 | `138 collapse_norm hc=3 n=512 M=2` | 2 | `mhc_collapse_rmsnorm`, hc=3 |
| 4 | `138 pcn_mix_qf hc=4 n=512 M=4` | 4 | 15-op `mhc_post_collapse_rmsnorm`, `ds_pcn_mix_qf` |
| 5 | `138 pcn 9-op hc=4 n=512 M=4` | 4 | 9-op `mhc_post_collapse_rmsnorm`, trailing 6 absent |

## Replay

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec138_fuse.rkb --all-rows \
        --coverage data/kbench_rows

Measured on the Mac build (2026-12-26): 12 checked, 12 passed, 0 failed, 0 skipped, 0 diverged,
0 capped; worst rel_l2 = 6.758e-05.
