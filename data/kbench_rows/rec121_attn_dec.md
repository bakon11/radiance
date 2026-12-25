# rec121_attn_dec.rkb — case manifest

Synthetic 4-case decode-band fixture added in slice 121 for the new simdgroup-matrix
`attn_sparse_sink` path (`ds_attn_dec_sgmm` + `ds_attn_dec_sgmm_merge`, M < 64). Format
`RKB1` version 7, 1024 samples; source `121 crafted from rec93b attention cases (decode
band)`; oracle `libref`; recorded `2026-12-24`; 24,126 bytes; sha256
`bd6d6746d28e1966b1195ce94104e5d306e6fc3f0dd01560040d48f069f5db4c`.

## Why crafted

The existing `rec91c_attn*` fixtures only replay M >= 64 (the prefill band), so nothing in
`data/kbench_rows/` reached the decode band. The four cases are the two attention cases of
`rec93b_prefill.rkb` (ratio 0 window 16; lf8 `e4m3_e4m3_16` ratio 2 window 16 topk 16) with
`M` set to 6 / 1 and, in case 3, the lf8 cache replaced by the bf16 cache (no
`latent_format`). Their libref answers were filled with `rad-kbench --kernels libr4d,libref --ref libref --rerecord` on
the Mac build (a host-recorded rerecord failed the libref own-answer exact check at rel
2.062e-06 on case 1 — the fixture is replayed on the Mac, so it is recorded there).

Replay on the Mac build: **8 checked, 8 passed, 0 failed, 0 skipped, worst rel_l2 = 5.311e-05**
(4 cases x libr4d + libref; `ds41_attn_sparse_sink_d512_bf16` and `ref_attn_sparse_sink` both
reached, 4 cases in guarded allocations, 0 overruns).

## The 4 cases

| # | band | ratio | M | window / topk | cache | host path |
|---|---|---:|---:|---|---|---|
| 0 | `121 decode swa ratio0 window16 M=6 H=64` | 0 | 6 | 16 / 0 | bf16 wc | sgmm, 4 splits + merge |
| 1 | `121 decode sgmm lf8 e4m3 ratio2 window16 topk16 M=6 H=64` | 2 | 6 | 16 / 16 | lf8 e4m3 | sgmm, 4 splits + merge |
| 2 | `121 decode sgmm lf8 e4m3 ratio2 window16 topk16 M=1 H=64` | 2 | 1 | 16 / 16 | lf8 e4m3 | sgmm, 4 splits + merge |
| 3 | `121 decode sgmm bf16 ratio2 window16 topk16 M=6 H=64` | 2 | 6 | 16 / 16 | bf16 | sgmm, 4 splits + merge |

Every case runs `ds_attn_dec_sgmm` with 4 splits (M=6/1, H=64 -> 48/8 groups, under the 192-group
cut) followed by `ds_attn_dec_sgmm_merge`, case 0 (ratio 0) included.

All `heads=64`, `dim=512`, `scale=1/sqrt(512)`, `dtype=bf16`; operands q/out `bf16 [M,32768]`,
wc `bf16 [18,1,4,512]`, cc `lf8 [66,1,2,272]` (case 3 `bf16 [66,1,2,256]`), cbt
`i32 [1,66]`, sel `i32 [M,16]` (absent in case 0), pos `i32 [M]`, cu `i32 [2]`, sink
`f32 [64]`. Seeds: case 0 `64faf57c86397b0e`, cases 1-3 `64faf57c86397b01`.

## Replay

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
        --fixture data/kbench_rows/rec121_attn_dec.rkb --all-rows \
        --coverage data/kbench_rows

Measured on the Mac build (2026-12-24): 8 checked, 8 passed, 0 failed, 0 skipped, 0 diverged, 0
capped; worst rel_l2 = 5.311e-05.
