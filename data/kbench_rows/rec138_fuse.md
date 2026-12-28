# rec138_fuse.rkb — case manifest

7-case fixture added in 138-fix for slice 138's decode glue folds: `ds_mhc_mix_qf`
(`mhc_mix`), `ds_mhc_collapse_norm` (`mhc_collapse_rmsnorm`) and `ds_pcn_mix_qf` (the 15-operand
`mhc_post_collapse_rmsnorm`), plus the 9-operand `mhc_post_collapse_rmsnorm` path (trailing mix
operands absent) and, added in 138-fix2, the `rows > 8` wide-row fallback (`rows=96`). Format
`RKB1` version 7, 1024 samples; source `138 crafted: mhc_mix qf, mhc_collapse_rmsnorm, 15-op
mhc_post_collapse_rmsnorm hc=4 qf, 9-op and wide-row (M=96 rows>8 fallback), no encodings`;
oracle `libref`; recorded `2026-12-26` on the Mac build; 74,666 bytes; sha256
`7c7e1e7afe7f4bebe08fbe13e51572291e31a9e5dd271149289fbaa26d14bbf9`.

The odd-width `mhc_post_collapse_rmsnorm` case (hc=3, n=513) and the hc=3 15-op case live in
`rec138_pcn_hc3.rkb`.

## Why crafted

The new kernels are internal to existing op rows, so the rec78 `mhc_mix_bf16` cases (model-width
n, rows=1) never dispatch the qf path. This fixture drives the decode band directly: `mhc_mix`
and `mhc_collapse_rmsnorm` at hc=4 and hc=3, and the 15-op `mhc_post_collapse_rmsnorm` at hc=4
(rows=4, even width) plus the 9-operand form with the trailing mix operands absent. `libref`
gained host rows for `mhc_collapse_rmsnorm` and `mhc_post_collapse_rmsnorm` (chained from the
same per-step stored-rounding primitives), so answers are libref's; `libavx` and `ref_test` /
`avx_cases` cover the same rows.

The 15-op form's trailing operands are `pre_mix` (9), `post_mix` (10) and `comb_mix` (11)
outputs with `fn` (12), `scale` (13), `base` (14) weights; `post` (2) and `comb` (3) are inputs
(the engine passes `post`/`comb` again as `post_mix`/`comb_mix`, so the mix overwrites them in
place, but the fixture binds distinct buffers and kbench compares all three outputs against
libref's non-zero references). The wide-row case (`M=96`, hc=4, n=512, width 2048) is past the
`rows > 8` guard and over the old 64 KiB scratch floor: the fallback needs `rows * 8 * (mix+1) * 4`
= 76,800 bytes (the pre-138-fix2 `rows * chunks * (mix+1) * 4` was 19,200 bytes and the old
`row * chunks * Q` stride overran the 64 KiB buffer). `mhc_post_collapse_rmsnorm_bf16` now
declares `r4d_rad_mhc_mix_scratch`, so kbench allocates that scratch with red zones and the
wide-row replay checks it.

Answers were filled with `rad-kbench --kernels libr4d,libref --ref libref --rerecord` on the Mac
build (0 dropped).

Replay on the Mac build: **14 checked, 14 passed, 0 failed, 0 skipped, 0 diverged, 0 capped;
worst rel_l2 = 6.758e-05** (7 cases x libr4d + libref; 7 cases in guarded allocations, 0 wrote
outside one). When recorded (138-fix2), `RAD_R4D_TRACE=1` showed the dispatched kernels:
`ds_mhc_mix_qf` x2, `ds_mhc_collapse_norm` x2, `ds_pcn_mix_qf` x1 (grid 104 = 4 rows * 26 TGs),
`ds_mhc_post_collapse_norm` x1 (9-op, grid 4) and the wide-row chain `ds_mhc_post_collapse_norm`
grid=96, `ds_mhc_mix_part` grid=768 (96 rows * 8), `ds_mhc_mix_fin` grid=96. Since slice 160
(`RADIANCE_MHC_WIDE_R2` default on) that wide-row chain is `ds_mhc_post_collapse_norm` grid=96
then `ds_mhc_mix_r2` grid=48 (96 rows, 2 rows per TG); the replay below still passes 14/14
against libref (tolerance check, not bit-identity). Coverage ratchets:
3 libr4d rows reached (`mhc_mix_bf16`, `mhc_collapse_rmsnorm_bf16`,
`mhc_post_collapse_rmsnorm_bf16`) and 3 libref rows (`ref_mhc_mix`, `ref_mhc_collapse_rmsnorm`,
`ref_mhc_post_collapse_rmsnorm`).

## The 7 cases

| # | band | M | shape / path |
|---|---|---:|---|
| 0 | `138 mhc_mix qf hc=4 n=512 M=4` | 4 | `mhc_mix` qf, hc=4, width 2048 |
| 1 | `138 mhc_mix qf hc=3 n=512 M=1` | 1 | `mhc_mix` qf, hc=3, width 1536 |
| 2 | `138 collapse_norm hc=4 n=512 M=4` | 4 | `mhc_collapse_rmsnorm`, hc=4 |
| 3 | `138 collapse_norm hc=3 n=512 M=2` | 2 | `mhc_collapse_rmsnorm`, hc=3 |
| 4 | `138 pcn_mix_qf hc=4 n=512 M=4` | 4 | 15-op `mhc_post_collapse_rmsnorm`, `ds_pcn_mix_qf` |
| 5 | `138 pcn 9-op hc=4 n=512 M=4` | 4 | 9-op `mhc_post_collapse_rmsnorm`, trailing 6 absent |
| 6 | `138 pcn wide rows hc=4 n=512 M=96` | 96 | 15-op rows>8 fallback, P_POSTN + P_MIX_PART + P_MIX_FIN |

## Replay

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec138_fuse.rkb --all-rows \
        --coverage data/kbench_rows

Measured on the Mac build (2026-12-26): 14 checked, 14 passed, 0 failed, 0 skipped, 0 diverged,
0 capped; worst rel_l2 = 6.758e-05.
