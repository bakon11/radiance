# rec161_mhc_fold.rkb — case manifest

3-case fixture recorded by slice 161 for the 15-operand `mhc_post_collapse_rmsnorm_fold`
(`ds_pcn_mix_qfw`, the 512-thread two-q-per-TG decode-band fold added by this slice; the same
op row `mhc_post_collapse_rmsnorm_bf16` also carries the 256-thread `ds_pcn_mix_qf` arm that
`RADIANCE_MHC_FOLD_WIDE=0` selects). Recorded from the 138 crafted `rec138_fuse.rkb` cases with
`--record-rows`, so it reaches the `M=4`, `hc=4` decode path on libr4d's row constraints as well
as the `mhc_collapse_rmsnorm` and `mhc_mix` rows those constraints select. Format `RKB1` version
7, 1024 samples; oracle `libref`; recorded `2026-12-28` on the Mac build; 27,023 bytes; sha256
`9b061a62bf2540a09c2cdff1e05ceb3b10d3ee9453c62972d862a39631933d04`.

    rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec138_fuse.rkb \
        --record-rows data/kbench_rows/rec161_mhc_fold.rkb

## Why

`ds_pcn_mix_qfw` is new in slice 161 and serves the existing `mhc_post_collapse_rmsnorm_bf16`
row when `n_t >= 15` and rows <= 8. `rec138_fuse.rkb`/`rec138_pcn_hc3.rkb` already exercise it
(they pass unchanged), this fixture records its decode-band case explicitly so the new kernel's
tolerance is pinned by a case the launcher's default arm resolves to it. `RAD_R4D_TRACE=1` shows
`mhc_post_collapse_rmsnorm: ds_pcn_mix_qfw grid=56 x 1 tg=512` on replay.

## Replay

    rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec161_mhc_fold.rkb \
        --all-rows --coverage data/kbench_rows

Replay on the Mac build: **6 checked, 6 passed, 0 failed, 0 skipped, 0 diverged, 0 capped;
worst rel_l2 = 1.051e-07** (3 cases x libr4d + libref; all inside guarded allocations).
Row coverage ratchets: `kbench_rows_rec161_mhc_fold_libr4d.txt` (3 rows: `mhc_collapse_rmsnorm_bf16`,
`mhc_mix_bf16`, `mhc_post_collapse_rmsnorm_bf16`) and `..._libref.txt` (3 `ref_mhc_*` rows).
