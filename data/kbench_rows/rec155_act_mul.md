# rec155_act_mul.rkb — case manifest

24-case fixture recorded by slice 155 for `act_mul` (Metal `act_mul_bf16`): 12 M points x the
recorder's device/host duplicate pair. Format `RKB1` version 7, 1024 samples; source
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`; recorded `2026-12-27` on
the Mac build with

    rad-kbench --home build/radiance_home -m <model.rad> --op act_mul \
        --max-tok 1521 --mm-max-patches 1521 --max-cases 1 --record rec155_act_mul.rkb

113 902 bytes; sha256 `090c3843a4a26d20b68abc6c98264c64f101d85a76855fb771c5cd83cc49472c`.

## What it covers

The tower's SwiGLU `act_mul`: `n=2816`, `act=silu`, `dtype=bf16`, a/b/y `[M, 2816]` with the
gate/up column pitches of the fused `gate_up`, M swept 1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
1024, 1521.

## Replay

    rad-kbench --home build/radiance_home \
        --fixture data/kbench_rows/rec155_act_mul.rkb --all-rows \
        --coverage data/kbench_rows

**48 checked, 48 passed, 0 failed, worst rel_l2 = 0.000e+00** (exact; 24 cases, libr4d +
libref). Coverage rows: `act_mul_bf16` (libr4d), `ref_act_mul` (libref).
