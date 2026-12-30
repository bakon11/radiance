# 134 — Mac Metal `index_score` run keep shape and binding

**Status:** done
**Branch:** night/134-mac-index-score-runs
**Base:** main (b1969b34)
**Size:** S

## Why

The Mac daily `:8000` crashed on a 2576-token prefill with:

```
E kernel ds41_index_score_d128_bf16 (libr4d, no tunables, device domain) refused op 'index_score' at M=235 [band M<=256] geometry {heads=32 dim=128 ratio=1 width=409601 wscale=0.015625 dtype=bf16 row_part=0 key_format=e4m3_ue8m0_32 block=8 M=256} operands {bf16[2576,4096] bf16[2576,32] fp8_e4m3[3277126,1,1,144] i32[1,13312] i32[2576] i32[2] f32[235,12289] i32[235,49]}: shape this kernel does not serve
```

`index_runs()` splits the 2576-row step into 11 runs of 235 rows. `q`, `w` and `positions` span the whole step (2576 rows), while `keep` holds the run's own 235 rows. The Metal host compared `keep->shape[0]` against `q->shape[0]` (2576), so every multi-run prefill failed the block-8 validation; the engine aborted with a bus error.

The same host also bound `keep` with `mslice_adj(keep, r0 * keep->stride[0], ...)`. The caller already slices `keep` to the run's own rows (`bcol_at(m.keep, Rb + r0, ...)`); for `row_part > 0` the extra `r0` skipped past the 235-row view, which would raise `RAD_E_STRIDE` once the shape check was fixed. HIP and the reference use `keep->shape[0] < Mv` and do not add `row0` to the keep pointer.

## What changed

`libr4d/r4d_ds41_attn_metal.mm` (`index_score_m`):

- moved the `block > 0` validation after `row0`/`Mv` are computed and require `keep->shape[0] >= Mv` (matching HIP/ref);
- reject `keep` when `block` is not set (matching HIP/ref);
- bind `keep` with `mslice_t()` instead of `mslice_adj(r0 * stride)`, so the caller's run-local slice is read correctly for `row_part > 0`.

## Verification

- Harbor gate before edit: `4ab987d26c71c02f` PASS (`radiance-1214-hip`).
- Mac build: `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh` rc 0; `build/radiance_home/kernels/libr4d.so` rebuilt (17:03).
- Mac daily restarted on the rebuilt plugin; `:8000` health 200, process alive.
- Real requests on the fixed Mac daily: 2410 prompt tokens → `ANSWER=OK`; 33210 prompt tokens → `ANSWER=OK` (ttft 11.0 s). No new `refused op` or bus error.
- The 33k-token request reaches the long-reach gather band (`width >= 32768`) and exercises the block-8 keep pointer; the 2.4k request exercises the short-reach multi-run path.

## Files

- `libr4d/r4d_ds41_attn_metal.mm`
- `docs/reports/134-mac-index-score-runs.md`
- `tasks/134-mac-index-score-runs.md`
