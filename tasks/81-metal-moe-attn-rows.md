# 81 — The rest of the hot decode step: MoE gemm, sparse attention sink, router topk, swiglu

**Status:** in progress (2026-12-20)
**Size:** L
**Base:** mac/metal (`1f5b73c6`)

## Why

Slice 80's profile (`mac80-profile-post.log`, slice-79 build with batching) put the decode step
at 62.2 ms profiled / ~109 ms bench (9.1 tok/s). `gemm_nt_ggml` is done (35.3 → 13.9 ms). What
is left, in order:

| op | ms / calls | note |
|---|---:|---|
| `moe_gemm_ggml` | 13.459 / 80 | IQ2/IQ3 MoE expert matvecs, dev |
| `attn_sparse_sink` | 9.057 / 40 | attention sparse sink, dev |
| `router_scored_topk` | 7.024 / 40 | MoE routing, dev/host — check |
| `swiglu_clamped` | 5.949 / 80 | **host-only** (libref C++ path) |
| `gemm_nt` | 4.134 / 21 | dev (bf16 dense?) |
| `mhc_mix` | 3.654 / 80 | dev, already rewritten in 78 (256-thread) |
| `stream_gate_add` 1.588/2 · `rope_rows_roundtrip` 1.423/52 · `gemm_nt_f32` 1.042/43 · `index_score` 0.921/8 · `logits_gemm_ggml` 0.707/1 · `mhc_post_collapse_rmsnorm` 0.663/78 | | small |

Prefill (`mac80-profile-post.log`, 1.96 s): `token_map` 1.27 s/3 (first-touch, own slice),
`embed_lookup_ggml` 149 ms/3, `swiglu_clamped` 128 ms/240 (host), `gemm_nt_ggml` 120 ms/1686,
`moe_gemm_ggml` 108 ms/240.

## What

Rewrite the top remaining rows, **in profile order, as many as fit** (each one properly checked;
record how far you got and the remaining profile for slice 82):

1. `moe_gemm_ggml` (13.5 ms/80) — read the TensorFold DeepSeek-V41 MoE Metal examples first,
   and the slice-75/76 MoE rows (`libr4d/r4d_ds41_moe.metal` / `_metal.mm` + the slice-76
   weight-table pointer lesson: on Apple Silicon `MTLBuffer.gpuAddress` ≠ `contents` — device
   weight tables must use `stored_ptr` / `dev_stored_ptr`).
2. `attn_sparse_sink` (9.1 ms/40) — TensorFold attention examples.
3. `router_scored_topk` (7.0 ms/40) and/or `swiglu_clamped` (5.9 ms/80, today host-only) —
   whichever the code shows is cheapest to win; swiglu_clamped is also 128 ms in prefill.
4. If `gemm_nt` / `mhc_mix` still show after 1–3, note them for slice 82 (do not start tuning
   `mhc_mix` — it is only 3.7 ms now).

Discipline as in slices 78–80: MSL + Metal shim in `libr4d/`, row table registration if a new
row is needed, kbench fixture vs libref (worst rel_l2 quoted, exactness vs the scalar row where
output must stay bit-identical — greedy text must not change), serve bench on `:8020` with the
same fresh prompts (`mac81.yaml`), answers unchanged (`1073`, the haiku, `**391`,
`Hello! How can`). Do not change ABI semantics; no HIP changes; no engine-wide refactor.

Also: refresh the Result's per-op table for the post-change build (decode + prefill) so the
next slice can pick the remainder.

## Acceptance

- Gate `radiance-mac` PASS; worktree clean; branch `night/81-metal-moe-attn-rows` committed and
  pushed `fork` (not merged); host gate 177/177; no HIP change; :8000/:8010 untouched.
- Per-row before/after kbench numbers, serve bench before/after, answers unchanged.
- Post-change profile table (decode step + prefill) in the Result; remaining rows listed.

## Result

(filled by the slice)
