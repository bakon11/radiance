# rec156_attn_dec_h16.rkb — case manifest

74-case decode-band fixture recorded in slice 156 for the 16-head decode SGMM tile
(`ds_attn_dec_sgmm_h16`, selected inside `attn_sparse_sink` for `S == 1`, M 2..6, H % 16 == 0,
split count ≥ 8). Format `RKB1` version 7, 1024 samples; source
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`; recorded `2026-12-27` on
the Mac build with

    rad-kbench --home build/radiance_home -m <model.rad> --op attn_sparse_sink \
        --max-tok 512 --mm-max-patches 0 --max-cases 1 --record rec156_attn_dec_h16.rkb

445 012 bytes; sha256 `35a0d569f3bcd2c494bd38746974778039586ea6d516f8d89db7da2c5a19ee36`.

## What it covers

The `attn_sparse_sink` op as the DeepSeek-V4.1 graph declares it with `--max-tok 512`: 74
cases (37 per library — device/host duplicate pair) across the decode row sweep, including the
M=2..6 verify band where the launcher now dispatches `ds_attn_dec_sgmm_h16` (M=4 at H=64
reaches the 16-head tile with 16 splits; M=5/6 with `min(16, 2 * slice-121 splits)` = 16).
Cases with M=1, M ≥ 7 and the ratio-0 window-only rows stay on `ds_attn_dec_sgmm`.

## Replay

    rad-kbench --home build/radiance_home --kernels libr4d,libref --ref libref \
        --fixture data/kbench_rows/rec156_attn_dec_h16.rkb --all-rows \
        --coverage data/kbench_rows

**144 checked, 144 passed, 0 failed, 0 skipped, 0 diverged, 0 capped, 4 vacuous; worst rel_l2 =
4.236e-04** (74 cases × libr4d + libref). Coverage rows written:
`kbench_rows_rec156_attn_dec_h16_{libr4d,libref}.txt`; the kernel ratchet
(`kbench_rows_kernels_libr4d.txt`) already lists `ds41_attn_sparse_sink_d512_bf16`
(unchanged; `rec140_attn_dec.rkb` still replays 12/12 at 5.307e-05).
