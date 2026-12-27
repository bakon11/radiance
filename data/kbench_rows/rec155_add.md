# rec155_add.rkb — case manifest

31-case fixture recorded by slice 155 for `add` (Metal `add_bf16`): 24 bf16 cases (12 M points x
the recorder's device/host duplicate pair) plus the 7 text-path i32 cases. Format `RKB1` version
7, 1024 samples; source `ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`;
recorded `2026-12-27` on the Mac build with

    rad-kbench --home build/radiance_home -m <model.rad> --op add \
        --max-tok 1521 --mm-max-patches 1521 --max-cases 1 --record rec155_add.rkb

117 606 bytes; sha256 `0d6a96abde6bd9ed7c7ba84670610b394d8459a0d4d475da99986079bb237033`.

## What it covers

- The tower's residual add: bf16, `n=1024`, `[M, 1024]`, M swept 1, 2, 4, 8, 16, 32, 64, 128,
  256, 512, 1024, 1521 (`add_bf16` row).
- The DeepSeek-V4.1 text path's `add`: `n=1 dtype=i32` at M 1, 2, 4, 8, 16, 32, 40 — libref only;
  the bf16 row declines it by dtype (non-device cases pass against the oracle).

## Replay

    rad-kbench --home build/radiance_home \
        --fixture data/kbench_rows/rec155_add.rkb --all-rows \
        --coverage data/kbench_rows

**55 checked, 55 passed, 0 failed, worst rel_l2 = 0.000e+00** (exact; 31 cases, libr4d +
libref). Coverage rows: `add_bf16` (libr4d), `ref_add` (libref).
