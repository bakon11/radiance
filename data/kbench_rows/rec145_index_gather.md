# rec145_index_gather.rkb — case manifest

40-case fixture added in slice 145 for the `index_score` candidate-block gather path inside
`ds_index_score_q4` (`block=8`, `key_format=e4m3_ue8m0_32`, H=32, D=128, ratio=1, width=32769,
keep bit-mask words). Format `RKB1` version 7, 1024 samples; source
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`; oracle `libref`; recorded `2026-12-27` on the
Mac build with `--kv-cache-dtype fp8` (new tool option in this slice); 209,478 bytes; sha256
`504b3a7eda4ee42be356d2eaf6206d858b41c36114a1e1fb5723d626fb7bd40b`.

## Why

The gather path only fires when `block=8` and the index key format is the E4M3 `ue8m0` entry
(`kf8`); nothing in the existing fixtures records a `key_format` index score row, and kbench had no
`fp8` cache-dtype option. The fixture also needs a mask with both kept and unkept blocks: the keep
operand is drawn as constant `0x00555555` (even blocks kept, odd skipped; low bits survive the
float draw path). Recording is `rad-kbench -m <model.rad> --kv-cache-dtype fp8 --max-tok 65
--max-ctx 32768 --op index_score --max-cases 1 --record rec145_index_gather.rkb`; the reference
(libref) and libr4d agree at all 24 checked record points (`rel_l2=0`, 64 capped).

## Cases

M swept 1, 2, 4, 8, 16, 32, 64, 65 (the narrowest M through the q4 tile bands).

| geometry | cases |
|---|---:|
| ratio=2 width=16385, no block / no keep (plain score; frame-fill duplicate layers) | 16 |
| ratio=1 width=32769, no block / no keep | 8 |
| ratio=1 width=32769, `block=8`, keep `[M,129]` i32 (gather path, two duplicated layer instances) | 16 |

Keep shape `[M, ((32769+7)/8 + 31)/32] = [M,129]`, `idx_const=0x00555555`, positions drawn
`idx_max=M` (reach 1..M); M=65 gives reach up to 65, so blocks 0..8 are exercised (even kept,
odd skipped, `-inf` in skipped columns) and the libref reference has both finite and
`-inf` columns. `ref_nonfinite` is about one half of `M*32769` on the gather cases.

## Replay

    rad-kbench --home build/radiance_home \
        --fixture data/kbench_rows/rec145_index_gather.rkb --all-rows \
        --coverage data/kbench_rows

Measured on the Mac build (2026-12-27): **80 checked, 80 passed, 0 failed, 0 skipped, 0 diverged,
0 capped; worst rel_l2 = 0.000e+00** (40 cases x libr4d + libref). `RAD_R4D_TRACE=1` shows
`ds_index_score_q4` grid M x 128 for the block-8 cases. Rollback arm `RADIANCE_INDEX_KEEP=0`
(same binary, block-0 full scan) fails the 8 block-8 device cases (`72 passed, 8 failed`), so the
fixture discriminates the gather branch and compares its arithmetic to libref. Coverage ratchets:
`kbench_rows_rec145_index_gather_{libr4d,libref}.txt` (`ds41_index_score_d128_bf16`,
`ref_index_score`).
