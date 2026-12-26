# rec138_pcn_hc3.rkb — case manifest

2-case fixture added in 138-fix for the 15-operand `mhc_post_collapse_rmsnorm` hc=3 path:
`ds_pcn_mix_qf` at hc=3, n=512 (even width) and the odd-width guard fallback to `ds_pcn_mix`
at hc=3, n=513. Format `RKB1` version 7, 1024 samples; source `138 crafted: 15-op
mhc_post_collapse_rmsnorm hc=3 qf (split from rec138_fuse: kbench sampled-weight key for
[15]@k14 equals [3]@k2)`; oracle `libref`; recorded `2026-12-26` on the Mac build; 32,610 bytes;
sha256 `2866de822d4e65271b61e70891886b32d74a63ac79db66ae24c989098d172eef`.

## Why split from rec138_fuse

`kf_weight_seed` / `host_weight_key` hashes `(k + 1) ^ dim` for a 1-D sampled weight without an
encoding, so the hc=3 case's base weight `[15]` at operand 14 has the same key as `mhc_mix`'s
scale weight `[3]` at operand 2 (`15 ^ 15 == 3 ^ 3`); kbench's sampled-weight cache would reuse
the 12-byte scale buffer for the 60-byte base. Keeping the hc=3 pcn cases in this fixture avoids
a colliding `[3]` weight in the same run.

## Why crafted

The main fixtures cover hc=4 `ds_pcn_mix_qf`; this one covers the hc=3 template and the launcher's
even-width guard (`(width & 1) == 0 && (o->stride[0] & 1) == 0 && (qo[4] & 3) == 0`) with an odd
n=513 that falls back to the old single-TG `ds_pcn_mix` arm. Answers were filled with
`rad-kbench --kernels libr4d,libref --ref libref --rerecord` on the Mac build (0 dropped).

Replay on the Mac build: **4 checked, 4 passed, 0 failed, 0 skipped, 0 diverged, 0 capped;
worst rel_l2 = 8.093e-08** (2 cases x libr4d + libref; 2 cases in guarded allocations, 0 wrote
outside one). `RAD_R4D_TRACE=1`: `ds_pcn_mix_qf` x1 (n=512), `ds_pcn_mix` x1 (odd n=513).
Coverage ratchets: 1 libr4d row (`mhc_post_collapse_rmsnorm_bf16`) and 1 libref row
(`ref_mhc_post_collapse_rmsnorm`).

## The 2 cases

| # | band | M | shape / path |
|---|---|---:|---|
| 0 | `138 pcn_mix_qf hc=3 n=512 M=4` | 4 | 15-op `mhc_post_collapse_rmsnorm`, `ds_pcn_mix_qf` |
| 1 | `138 pcn_mix odd width hc=3 n=513 M=4` | 4 | width 1539 odd, guard falls back to `ds_pcn_mix` |

## Replay

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec138_pcn_hc3.rkb --all-rows \
        --coverage data/kbench_rows

Measured on the Mac build (2026-12-26): 4 checked, 4 passed, 0 failed, 0 skipped, 0 diverged,
0 capped; worst rel_l2 = 8.093e-08.
