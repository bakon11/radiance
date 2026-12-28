# rec175_mhc_fold_split.rkb — case manifest

3-case fixture recorded by slice 175 for the split-pcn `mhc_post_collapse_rmsnorm_fold` kernel
(`ds_pcn_mix_qfs4`, the 4-slices-a-row fold of `libr4d/r4d_ds41_attn.metal`; `RADIANCE_FOLD_SPLITPCN=0`
selects the base `ds_pcn_mix_qfw`). Recorded with `--record-rows` from `rec161_mhc_fold.rkb` so
the 15-operand M=4 hc=4 decode case reaches the new row (grid `rows*4 + rows*NQ` = 68 at rows=4)
as well as `mhc_collapse_rmsnorm` and `mhc_mix`. Format `RKB1` version 7, 1024 samples; oracle
`libref`; recorded `2026-12-28` on the Mac build; 27,033 bytes; sha256
`5dd1793cb63ffe808c5cf17e483d5ec1146c2953395139a7bbbeaafba5ae830e`.

    rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec161_mhc_fold.rkb \
        --record-rows data/kbench_rows/rec175_mhc_fold_split.rkb

## Why

The split-pcn kernel changes the f32 ss / rstd association (`out`/`x` bit-identical, `y` a few
ulp): the fixture pins the new kernel against libref under the row constraints. `RAD_R4D_TRACE=1`
shows `ds_pcn_mix_qfs4 grid=68 x 1 tg=512` on replay.

## Replay

    rad-kbench --home build/radiance_home --fixture data/kbench_rows/rec175_mhc_fold_split.rkb \
        --all-rows --coverage data/kbench_rows

Replay on the Mac build: **6 checked, 6 passed, 0 failed, 0 skipped, 0 diverged, 0 capped;
worst rel_l2 = 2.470e-03** (3 cases x libr4d + libref; the bf16 1-ulp y flips from the rstd
association; base arm `RADIANCE_FOLD_SPLITPCN=0` replays at 1.337e-07). With the 175b fix
(`tg[16*2]` + the slice completion counter; same math) the same replay is 6/6 at **1.337e-07**,
identical to base — the 2.470e-03 reading was taken on the buggy 175 build.
`kbench_rows_rec175_mhc_fold_split_libr4d.txt` (3 rows: `mhc_collapse_rmsnorm_bf16`,
`mhc_mix_bf16`, `mhc_post_collapse_rmsnorm_bf16`) and `..._libref.txt` (3 `ref_mhc_*` rows).
