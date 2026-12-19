# 78 — Decode-profile hot rows: mhc_mix first (601 ms of a 952 ms step)

**Status:** in progress (2026-12-19)
**Size:** L
**Base:** mac/metal

## Why

Slice 77 (gemm_nt bf16, gemm_nt_f32, rmsnorm) made prefill ~1.7–1.8× faster but decode only
0.894 → 1.038 tok/s, still ~50× off TensorFold (50–58 tok/s). A `--profile-ops` run on the
slice-77 build (creds: `RADIANCE_PROFILE_EVERY=1 radiance --config mac78.yaml`, log
`~/ai/models/radiance-ds41/mac78-profile.log`; profiling adds synchronisations — not comparable
with an unprofiled run; rows marked `host` include page faults / link reads) shows the
per-token second goes mostly to **slow device rows, not the 23 host-only op types**:

- 1 decode step = **952 ms**, of which `mhc_mix` **600.9 ms / 80 calls** (~7.5 ms for a 5120×4
  tensor × 20 iterations — pathologically slow), `gemm_nt_ggml` 139.5 ms / 562 calls,
  `mhc_post_collapse_rmsnorm`(?) 35.2 ms / 78 calls, rest small.
- Prefill 4.76 s TTFT: `token_map` 1.780 s / 4 calls, `embed_lookup_ggml` 0.565 s,
  `embed_lookup_planes` 0.101 s ×2 (host).

So the next wins are rewriting the slow existing device rows, starting with `ds_mhc_mix`.

## What

1. Quote the per-op profile (decode step and prefill top rows, with its caveat) in the Result.
2. Rewrite `ds_mhc_mix` in `libr4d/r4d_ds41_attn.metal` for decode speed — TensorFold
   `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/hc.metal` is the example; find
   why 5120×4×20 iters costs 7.5 ms (likely one threadgroup per row / serial chunks; the
   comment says "one wave a row, chunks in order"). Same row ABI, numerics unchanged.
3. `rad-kbench` on the Mac vs libref for `mhc_mix` (and any other row you touch) — quote rows
   + rel error.
4. If time remains in the slice, take the next profile items: `attn_sparse_sink` (~7.5 ms/call
   in the same table), `gemm_nt_ggml` 139.5 ms/step, `token_map` 445 ms/call in prefill,
   `embed_lookup_ggml`/`embed_lookup_planes`; port the hot host-only rows only if the numbers
   justify (cast, fill, rope_table, kv_store, mhc_post, swiglu_clamped, ngram_ids, qsa_work,
   qsa_tail_store, gather_rows, samplers).
5. Re-run the slice-76/77 smoke + bench on :8020 (copy `mac77.yaml` → `mac78.yaml`; same two
   fresh prompts) and quote before/after. TensorFold :8000 and AMD :8010 untouched; no cutover.

## Acceptance

- Gate `radiance-mac` PASS; Mac `rad-kbench` output quoted.
- Per-op profile quoted; fresh-prompt bench numbers quoted (prefill s, decode tok/s).
- No HIP-path change; Linux host gate stays 177/177.

## Notes from the first attempt (`deleg_2d9209e4`, stopped mid-way, no commit)

- Worktree was left clean; findings above are from its `mac78-profile.log` run.
- It had also probed a `token_map` / large-buffer offset effect: first touch of a
  multi-GB device buffer at some offsets took ~195–370 ms vs ~0.2 ms warm (`offsetprobe*.mm`
  in hermes scratch) — worth a look if `token_map` is still slow after warm-up.
- `setsid` is not on the Mac; use `nohup … &` with `bash -lc`.

## Result

(filled by the slice)
