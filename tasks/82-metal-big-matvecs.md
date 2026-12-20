# 82 — Deepen the two big matvec rows: `gemm_nt_ggml` and `moe_gemm_ggml`

**Status:** in progress (2026-12-20)
**Size:** L
**Base:** mac/metal (`2dc0e08c`)

## Why

After slice 81 the profiled decode step is 57.0 ms / bench ~73–85 ms (11.7–13.7 tok/s). Two
GGML matvec rows are now the top of the step and both are far from the memory roof:

| op | ms / calls | slice-81 note |
|---|---:|---|
| `gemm_nt_ggml` | 15.507 / 562 | q5_K/q6_K M=1 rows from slice 80 (`gg_mv_bf16`, one 32-lane threadgroup per row, `float gb[1024]` shared) |
| `moe_gemm_ggml` | 12.018 / 80 | 150 µs/call; slice-81 exact-order threadgroup prototype was slower (33.1 ms/80) → reverted; shared loads only |
| `embed_lookup_planes` | 10.580 / 2 | host; page-cache noisy 0.21 ↔ 10.6 ms — NOT this slice |
| `attn_sparse_sink` | 6.040 / 40 | |
| `mhc_mix` 4.231/80 · `gemm_nt` 4.121/21 · `rope_rows_roundtrip` 1.874/52 · `stream_gate_add` 1.575/2 · `gemm_nt_f32` 1.280/43 · `mhc_post_collapse_rmsnorm` 0.960/78 · `index_score` 0.788/8 · `logits_gemm_ggml` 0.717/1 | | small |

`gemm_nt_ggml`: 562 calls read ~2 GB of q5_K/q6_K blocks per decode step in 15.5 ms → effective
~120 GB/s, so the kernel is latency/occupancy bound, not bandwidth bound. `float gb[1024]` (4 KiB)
per 32-lane threadgroup plus 32-lane rows is the suspect.

## What

1. **`gemm_nt_ggml` deep pass** — read the TensorFold `deepseek_v41` / ggml Metal matvec examples
   (how they tile q6_K matvec: rows per threadgroup, lane mapping, shared vs register reduction).
   Candidate directions: multiple rows per threadgroup (e.g. 2–4 rows × 32 lanes = 64–128 threads
   sharing one threadgroup, each row with its own group-sum buffer), lower shared footprint
   (register / shuffle reduction that still reproduces the scalar `gg_dot_group` summation order
   exactly), better block-unit decode ILP per lane.
   **Exact order matters:** a simdgroup-butterfly reorder in slice 80 passed kbench but changed
   the haiku, so keep the scalar (block, unit, group) order — or prove the four serve answers
   byte-identical before keeping any reorder.
2. **`moe_gemm_ggml`** — 12.0 ms/80 calls. A faster ordering needs lane-parallel group sums with
   **less than 4 KiB threadgroup memory** or a register/shuffle reduction that preserves the
   scalar group order (slice-81 note). If a design lands, check the DS41 rows via `rows_ggml`
   fixtures + serve answers (the full skeleton MoE kbench is 101 GiB/case — skip unless needed).
3. If either row is blocked, say why, and pick up `embed_lookup_planes` hosting only if it is a
   clear win (its time is page-cache noise; measure carefully).

Same discipline as 78–81: MSL + Metal shim in `libr4d/`; kbench fixtures vs libref (worst rel_l2
quoted; rec80/rec81 fixtures must stay green); serve bench on `:8020` (`mac82.yaml` = fresh,
same prompts; answers unchanged: `1073`, exact winter haiku, `**391`, Hello continuation).
`TensorFold :8000` requests in flight inflate Mac steps to 125–155 ms — bench quiet or say so.
No HIP changes; no engine-wide refactor; no ABI semantics change.

Also refresh the post-change profile table (decode + prefill) in the Result.

## Acceptance

- Gate `radiance-mac` PASS; worktree clean; branch `night/82-metal-big-matvecs` committed and
  pushed `fork` (not merged); host gate 177/177; no HIP change; :8000/:8010 untouched.
- Per-row before/after kbench numbers, serve bench before/after (four prompts), answers unchanged.
- Post-change profile (decode step + prefill) and remaining rows for slice 83 in the Result.

## Result

(filled by the slice)
