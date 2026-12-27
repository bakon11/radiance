# rec155_gemm_nt_bias.rkb — case manifest

78-case fixture recorded by slice 155 for `gemm_nt_bias` (Metal `gemm_bf16_nt_bias`): 54 device
cases plus 24 host-domain duplicates left by the recorder's per-(kernel, geometry) cap across
the tower's 32 repeated blocks. Format `RKB1` version 7, 1024 samples; source
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`; recorded `2026-12-27` on
the Mac build with

    rad-kbench --home build/radiance_home -m <model.rad> --op gemm_nt_bias \
        --max-tok 1521 --mm-max-patches 1521 --max-cases 1 --record rec155_gemm_nt_bias.rkb

473 692 bytes; sha256 `f9069c6ec0d4b5ded90f39ed45c3a5a26c21aa1b82494d85aebdb318148f5c89`.

## What it covers

The five `gemm_nt_bias` geometries the DeepSeek-V4.1 vision tower declares, M swept
1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1521 (mergers 1..169, R = P/9):

- stem `N=1024 K=592 act=none`
- qkv `N=3072 K=1024 act=none`
- out `N=1024 K=1024 act=none`, `res` present (the in-place residual into `x`)
- merger1 `N=5120 K=9216 act=gelu`, `res` present
- merger2 `N=5120 K=5120 act=none`, `res` present

all bf16 A / W / bias / res / y.

## Replay

    rad-kbench --home build/radiance_home \
        --fixture data/kbench_rows/rec155_gemm_nt_bias.rkb --all-rows \
        --coverage data/kbench_rows

**156 checked, 156 passed, 0 failed, worst rel_l2 = 2.440e-04** (78 cases, libr4d + libref).
Coverage rows: `gemm_bf16_nt_bias` (libr4d), `ref_gemm_nt_bias` (libref).
`data/kernels.rkb --op gemm_nt_bias` is the wider op check: **140/140 passed, worst
1.724e-04** (covers `act=gelu_tanh` at N=4304 K=1152, which exposed MSL's `tanh` NaN past ~44).
