# rec140_attn_dec.rkb — case manifest

7-case decode-band (`M <= 8`) fixture added in slice 140 for the split-policy change on
the small-M `attn_sparse_sink` tensor path (`ds_attn_dec_sgmm` + `ds_attn_dec_sgmm_merge`;
M=1/2/4/16 splits, 2/12..8 at M=5..8, gated only `rows <= 8`). Format `RKB1` version 7,
1024 samples; source `140 crafted from rec121 attention cases (decode band M<=8)`; oracle
`libref`; recorded `2026-12-26` on the Mac build; 42,164 bytes; sha256
`9594454d00db4812aa5035b569d738fe33c64d2f27525b00d94e53e8982d4814`.

## Why crafted

`rec121_attn_dec.rkb` covers M=6/M=1 only (4 splits). This fixture replays the same two
compressed cases at M=1/2/4/6 (ratio 2 lf8; splits 16 at M<=4, 10 at M=6), the ratio-0
window-only case at M=1/4, and the bf16 ratio-2 case at M=4, so the `rows <= 8` split
policy and the merge path are exercised across the band. Answers were filled with
`rad-kbench --kernels libr4d,libref --ref libref --rerecord` on the Mac build (0 dropped).

Replay on the Mac build: **12 checked, 12 passed, 0 failed, 0 skipped, 0 diverged, 0
capped, 2 vacuous; worst rel_l2 = 5.307e-05** (7 cases x libr4d + libref;
`ds41_attn_sparse_sink_d512_bf16` and `ref_attn_sparse_sink` both reached, 7 cases in
guarded allocations, 0 overruns).

## The 7 cases

| # | band | ratio | M | window / topk | cache |
|---|---|---:|---:|---|---|
| 0 | `140 decode sgmm lf8 e4m3 ratio2 window16 topk16 M=1 H=64` | 2 | 1 | 16 / 16 | lf8 e4m3 |
| 1 | `140 decode sgmm lf8 e4m3 ratio2 window16 topk16 M=2 H=64` | 2 | 2 | 16 / 16 | lf8 e4m3 |
| 2 | `140 decode sgmm lf8 e4m3 ratio2 window16 topk16 M=4 H=64` | 2 | 4 | 16 / 16 | lf8 e4m3 |
| 3 | `140 decode sgmm lf8 e4m3 ratio2 window16 topk16 M=6 H=64` | 2 | 6 | 16 / 16 | lf8 e4m3 |
| 4 | `140 decode sgmm ratio0 window16 M=1 H=64` | 0 | 1 | 16 / 0 | bf16 wc |
| 5 | `140 decode sgmm ratio0 window16 M=4 H=64` | 0 | 4 | 16 / 0 | bf16 wc |
| 6 | `140 decode sgmm bf16 ratio2 window16 topk16 M=4 H=64` | 2 | 4 | 16 / 16 | bf16 |

## Replay

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec140_attn_dec.rkb --all-rows \
        --coverage data/kbench_rows

Measured on the Mac build (2026-12-26): 12 checked, 12 passed, 0 failed, 0 skipped, 0
diverged, 0 capped, 2 vacuous; worst rel_l2 = 5.307e-05.
