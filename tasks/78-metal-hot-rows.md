# 78 — Metal host-only rows B: profile-driven port of the remaining hot rows

**Status:** in progress (2026-12-19)
**Size:** L
**Base:** mac/metal

## Why

Slice 77 (gemm_nt bf16, gemm_nt_f32, rmsnorm) made prefill ~1.7–1.8× faster (8.300 → 4.874 s on
29×37; 3.779 → 2.104 s on the haiku) but decode only moved 0.894 → 1.038 tok/s — still ~50× off
TensorFold (50–58 tok/s). 23 host-only op types still resolve to libref (cast, fill, rope_table,
kv_store, mhc_post, swiglu_clamped, ngram_ids, qsa_work, qsa_tail_store, gather_rows, sampler ops)
and every Metal row is a synchronous command-buffer wait. Port the next rows **by measured time**,
not by guess.

## What

1. Profile a short serve request on the Mac with `--profile-ops` (per-op timing; quote the caveat
   it prints) and capture the per-op totals for decode and prefill: which op types spend the
   per-token second, host (libref) vs device. Quote the top rows in the Result.
2. Port to Metal the hot host-only rows the profile names (expected set: `kv_store`, `qsa_work`,
   `qsa_tail_store`, `gather_rows`, `mhc_post`, `swiglu_clamped`, `rope_table`, `cast`, `fill`,
   `ngram_ids` — take what the numbers justify), TensorFold `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/`
   (`csa2_attn*.metal`, `index.metal`, `hc.metal`, `glue*.metal`) as the example. Same MSL +
   ObjC++ shim + row-table pattern as slices 73–77 (new `libr4d/r4d_ds41_*.metal` or extend
   `r4d_ds41_dense.metal` if smaller); HIP untouched.
3. `rad-kbench` on the Mac for the new rows vs libref; quote rows + rel errors.
4. Re-run the slice-76/77 smoke + bench on :8020 (same `mac77.yaml` → `mac78.yaml`, same two
   fresh prompts) and quote before/after numbers. If the profile shows per-row command-buffer
   waits dominate rather than host ops, say so in the Result — batching is the next slice.
   TensorFold :8000 and AMD :8010 stay untouched; no cutover.

## Acceptance

- Gate `radiance-mac` PASS; Mac `rad-kbench` output for the new rows quoted (match/mismatch).
- Per-op profile quoted; fresh-prompt bench numbers quoted (prefill s, decode tok/s).
- No HIP-path change; Linux host gate stays 177/177.

## Result

(filled by the slice)
