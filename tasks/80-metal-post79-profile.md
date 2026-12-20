# 80 — Post-batching profile → the next hot decode rows

**Status:** in progress (2026-12-19)
**Size:** M/L
**Base:** mac/metal (`7f9ef974`)

## Why

Slice 79 removed the per-launch wait (launch floor 134–135 µs → 2.15–2.55 µs batched; decode
2.635 → 6.799 tok/s, 147.1 ms/step). The remaining ~147 ms step has NOT been profiled by op.
Without that table the next row to rewrite is a guess. Prefill also still carries the
unexplained `token_map` cost (~1.16 s/call at 4 calls in slice 78).

## What

1. **Profile first.** Run `--profile-ops` on the slice-79 build on the spare `:8020`
   (`RADIANCE_PROFILE_EVERY=1 radiance --config mac80.yaml`, copied from `mac79.yaml`), with a
   fresh prompt (the 29×37 and the haiku) and quote the per-op table for both the **decode
   step** and **prefill**: calls, ms, device vs host, op label + geometry/weight. Remember its
   own caveat: profiled runs add synchronisations, so compare *within* the profile, not with
   the 147 ms bench number. Save the log on the Mac (`~/ai/models/radiance-ds41/mac80-profile.log`).
2. **Attack the top row.** Rewrite the single largest remaining decode row (whatever the
   profile says — if it is `gemm_nt_ggml` on q5_K/q6_K M=1 matvecs, TensorFold
   `zig/kernels/metal/deepseek_v41/mv*.metal` is the example; if it is a fused row
   `mhc_post_collapse_rmsnorm` / `rmsnorm_rope_roundtrip` or host `embed_lookup_planes`, take
   that). Same discipline as slices 77–78: MSL + Metal shim in `libr4d/`, row table registration,
   kbench fixture/staged check vs libref, worst rel_l2 quoted. Do not rewrite more than fits —
   record the full remaining profile in the Result so the next slice can pick up where this
   one stopped.
3. If `token_map` is still in the top of the prefill table, one bounded probe is allowed
   (e.g. a warm-up/touch of the token_map buffer before serving, or a small timing probe to
   see whether the cost is first-touch or per-call) — record the finding either way; fixing it
   can be the next slice.
4. Validate: Mac kbench replay (rec78 80/80 unchanged, rec74 3/4 with its known libref mismatch)
   + Mac serve smoke + the two fresh prompts on `:8020` (before = slice-79 numbers), answers
   unchanged (`1073`, haiku, `**391`, `Hello! How can`). Gate `radiance-mac` PASS; Linux host
   177/177; no HIP change; TensorFold `:8000`, AMD `:8010` untouched; no cutover. Remember the
   Mac build tree is ONE rsync target (`~/ai/src/radiance-mac`).

## Acceptance

- Gate `radiance-mac` PASS; worktree clean; branch `night/80-metal-post79-profile` committed
  and pushed `fork` (not merged).
- The slice-80 profile table (decode + prefill, ms and calls) is in the Result.
- The top row rewritten with kbench numbers, serve before/after, answers unchanged.

## Result

Slice 80 profiled the slice-79 build first, then rewrote `gemm_nt_ggml`'s M=1 bf16 matvec
(the top decode row). Gate `radiance-mac` PASS later in the slice (digest below); no HIP
change, TensorFold :8000 / AMD :8010 untouched, no cutover.

**Profile (slice-79 build, spare :8020, `mac80.yaml` = `mac79.yaml` + `profile-ops: true`,
`RADIANCE_PROFILE_EVERY=1`, log `~/ai/models/radiance-ds41/mac80-profile.log`; a second fresh
run `mac80-profile2.log` is the clean baseline quoted here because the first run carried a
one-off `mhc_post_collapse_rmsnorm` 184 ms first-touch outlier).** Profiled runs restore
synchronisations; the absolute total is not comparable to the unprofiled 147 ms step.

Decode step (dump0→dump1), 97.823 ms total over 1431 launches:

| ms | calls | site | op | geometry (top shape) |
|---:|---:|---|---|---|
| 35.321 | 562 | dev | gemm_nt_ggml | N=1024 K=4096 q6_K 10.35 ms/216; N=1024 K=4096 q5_K 5.21/104; N=4608 K=5120 q6_K 4.87/27; N=5120 K=8192 q6_K 3.25/27 |
| 12.796 | 2 | host | embed_lookup_planes | n_embd=256 n_vocab=768022850 group=32 |
| 12.535 | 80 | dev | moe_gemm_ggml | N=4608 K=5120 / N=5120 K=2304, n_expert=384 top_k=6 iq2_xxs |
| 9.114 | 40 | dev | attn_sparse_sink | heads=64 dim=512 window=128 ratio=1..2 topk=512 |
| 7.186 | 40 | dev | router_scored_topk | n_expert=384 top_k=6 sqrtsoftplus |
| 6.352 | 80 | host | swiglu_clamped | n=2304 limit=10 |
| 4.054 | 21 | dev | gemm_nt | N=128 K=512 3.96 ms/4 |
| 3.988 | 80 | dev | mhc_mix | n=5120 hc=4 iterations=20 |
| 1.828 | 52 | dev | rope_rows_roundtrip | n_head=64 head_dim=512 rot=64 fp8_e4m3 2.06 ms/40 (+noisy tail) |
| 1.579 | 2 | dev | stream_gate_add | n=5120 hc=4 |
| 1.219 | 43 | dev | gemm_nt_f32 | N=384 K=5120 1.13 ms/40 |
| 0.941 | 78 | dev | mhc_post_collapse_rmsnorm | n=5120 hc=4 |
| 0.711 | 1 | dev | logits_gemm_ggml | n_vocab=129280 n_embd=5120 q6_K |
| 0.669 | 8 | dev | index_score | heads=32 dim=128 ratio=1..2 |

Prefill (dump0 cumulative, 3675.251 ms, 3 prefill passes):

| ms | calls | site | op | geometry |
|---:|---:|---|---|---|
| 2057.028 | 3 | dev | token_map | n_vocab=129280 |
| 607.471 | 3 | dev | embed_lookup_ggml | n_embd=5120 n_vocab=129280 q6_K |
| 207.067 | 240 | dev | mhc_mix | n=5120 hc=4 iterations=20 |
| 186.463 | 6 | host | embed_lookup_planes | n_embd=256 n_vocab=768022850 group=32 |
| 178.976 | 1686 | dev | gemm_nt_ggml | N=1024 K=4096 q6_K 37.19 ms/648 |
| 133.723 | 240 | host | swiglu_clamped | n=2304 limit=10 |
| 108.028 | 240 | dev | moe_gemm_ggml | N=4608 K=5120 n_expert=384 top_k=6 iq2_xxs |
| 97.189 | 120 | dev | attn_sparse_sink | heads=64 dim=512 window=128 ratio=2 topk=512 |
| 39.927 | 120 | dev | router_scored_topk | n_expert=384 top_k=6 |
| 18.261 | 63 | dev | gemm_nt | N=128 K=512 |
| 7.589 | 6 | dev | stream_gate_add | n=5120 hc=4 |
| 7.582 | 6 | host | mhc_post | n=5120 hc=4 |
| 6.361 | 129 | dev | gemm_nt_f32 | N=384 K=5120 |
| 5.741 | 156 | dev | rope_rows_roundtrip | n_head=64 head_dim=512 rot=64 fp8_e4m3 |
| 5.078 | 24 | host | cast | n=20480/5120 bf16->bf16 |
| 3.331 | 234 | dev | mhc_post_collapse_rmsnorm | n=5120 hc=4 |
| 2.220 | 24 | dev | index_score | heads=32 dim=128 ratio=1 |
| 2.106 | 3 | dev | logits_gemm_ggml | n_vocab=129280 |
| 1.629 | 120 | dev | moe_scatter | n_expert=384 top_k=6 |
| 1.294 | 132 | dev | rmsnorm | n=512 |

**Rewrite — `gemm_nt_ggml` M=1 q5_K/q6_K matvec (MSL `r4d_ds41_ggml.metal` + shim
`r4d_ds41_ggml_metal.mm`).** New `gg_mv_bf16` kernel: one 32-lane threadgroup per output row;
lanes decode the row's units in parallel and write each 8-value `gg_dot_group` sum to
threadgroup memory (`float gb[1024]`, so K ≤ 8192) in the scalar kernel's
(block,unit,group) order; barrier; lane 0 adds those group sums in that same order and writes
`gg_bf16`. It is bit-identical to the scalar `gg_dense_bf16` row, not a reordered
reduction, so greedy text stays identical. `metal_launch` gained a `groups` flag and
`rad_metal_dispatch` is called with `groups=1` (threadgroup grid = N, one 32-thread
threadgroup a row); `metal_pipe(4)` = `gg_mv_bf16`. Shim selects it for `!logits && M==1 &&
K<=8192`; K>8192 and M>1 and logits stay on the old rows. No row table/ABI/stride change; the
existing `gemm_nt_ggml_qk256_gemv` / `_tiled` rows serve it (both rows pass at M=1).

`--profile-ops` after the rewrite (`mac80-profile-post.log`, same prompts): profiled decode
dump0→dump1 **62.245 ms** (from 97.823), `gemm_nt_ggml` **13.860 ms / 562 calls** (from 35.321,
2.55x): remaining top decode rows for slice 81:

| ms | calls | site | op |
|---:|---:|---|---|
| 13.860 | 562 | dev | gemm_nt_ggml (now exact-order M=1 kernel) |
| 13.459 | 80 | dev | moe_gemm_ggml |
| 9.057 | 40 | dev | attn_sparse_sink |
| 7.024 | 40 | dev | router_scored_topk |
| 5.949 | 80 | host | swiglu_clamped |
| 4.134 | 21 | dev | gemm_nt |
| 3.654 | 80 | dev | mhc_mix |
| 1.588 | 2 | dev | stream_gate_add |
| 1.423 | 52 | dev | rope_rows_roundtrip |
| 1.042 | 43 | dev | gemm_nt_f32 |
| 0.921 | 8 | dev | index_score |
| 0.707 | 1 | dev | logits_gemm_ggml |
| 0.663 | 78 | dev | mhc_post_collapse_rmsnorm |
| 0.371 | 1 | host | sample_argmax |
| 0.351 | 2 | host | mhc_post |
| 0.302 | 4 | dev | mhc_collapse_rmsnorm |
| 0.286 | 8 | host | cast |
| 0.244 | 1 | dev | index_candidates |
| 0.206 | 2 | host | embed_lookup_planes |
| 0.184 | 8 | dev | index_topk |
| 0.093 | 1 | dev | token_map |
| 0.084 | 1 | dev | embed_lookup_ggml |

Post-rewrite prefill dump0 total 1963.383 ms: token_map 1273.391/3 dev; embed_lookup_ggml
148.574/3 dev; swiglu_clamped 128.038/240 host; gemm_nt_ggml 119.962/1686 dev;
moe_gemm_ggml 107.507/240 dev; attn_sparse_sink 65.032/120 dev; mhc_collapse_rmsnorm 35.983/12
dev; router_scored_topk 25.130/120 dev; gemm_nt 13.574/63 dev; mhc_mix 12.945/240 dev;
mhc_post 7.168/6 host; cast 5.219/24 host; gemm_nt_f32 5.215/129 dev; stream_gate_add 5.192/6
dev; rope_rows_roundtrip 4.079/156 dev; embed_lookup_planes 3.797/6 host. (Profiled runs add
syncs; small-row `total` has GPUEndTime event-timestamp noise/negative tails after slice-79
batching — top-row aggregates and call counts are the usable signal; note for slice 81.)

**Bounded token_map probe (finding, no code change).** It still tops prefill (1273.391 ms / 3
calls in the post profile; 2057.028 / 3 pre-rewrite) but every later call is ~0.07–0.09 ms:
dump1 adds one call with +0.093 ms in post (`+0.070 ms` in pre). So the ~1.3–2.1 s is a
first-prefill, first-touch/large-buffer cost (3 call instances, ~424–686 ms each), not
per-call kernel arithmetic; something for a later slice to pin to allocation/page-touch.
`embed_lookup_ggml` (607 ms pre / 149 ms post prefill, 3 calls) is the next prefill-first-touch
candidate.

**Kbench (Mac, libref oracle, final build).** `rec80.rkb` (recorded from `ds41.skeleton.rad`,
`--op gemm_nt_ggml --max-tok 16`, kept on Mac) `--all-rows --max-cases 0`: **1710 checked /
1710 passed / 0 failed**, worst rel_l2 **4.415e-04** (overall, M=16 tiled row; tol 8e-3); M=1
device rows worst rel_l2 **1.061e-04** (N=32768 K=1280 q6_K; max_rel 6.45e-3; tol 8e-3).
`rec78.rkb --op mhc_mix --all-rows --max-cases 0 -v`: 80/80, worst 4.418e-05 (unchanged).
`rec74.rkb --op mhc_mix --max-cases 1`: 4 checked / 3 passed / 1 failed (pre-existing libref
host exact mismatch at hc=8), device rows pass. `rows_ggml.rkb --all-rows --max-cases 1`:
22 checked / 22 passed, worst 1.824e-06 (q5_K/q6_K/q8_0 small shapes; `rows_*` suite remains green).
`--timing-only --bench --bench-warm-ms 0 --bench-reps 1 -v` on rec80 (indicative, n=1):
`gemm_nt_ggml_qk256_gemv` M=1 N=1024 K=4096 q6_K 38.69 us, N=4608 K=5120 q6_K 91.08 us,
N=5120 K=8192 q6_K 143.73 us, N=1280 K=5120 q6_K 77.26 us (cold-weight rotation; launch
floor 3.10 us / 6.25 us alone; values useful only as cold-cache ballpark).

**Serve :8020 (fresh restart, `mac80-serve.yaml` = `mac79.yaml`, cache_n=0, same prompts).**
Answers unchanged: `1073` (stop), the same 3-line winter haiku
(`Snow-capped peaks stand tall, / Winter's breath upon the ridge, / Silent, white, and still.`,
stop, 12 prompt / 23 completion), `17 multiplied by 23 is **391`, `Hello! How can` (the
`Hello` continuation is identical). Timings (slice-79 published before → after):

| prompt | prefill (before → after) | decode (before → after) | step |
|---|---|---|---|
| 29x37 | 2.683 s → 2.118 s (7.08 -> 8.97 tok/s) | 0.294 s/3 (6.799 tok/s) → 0.220 s/3 (9.103 tok/s) | 147.1 → 109.9 ms |
| winter haiku | 0.605 s → 0.398 s (19.84 -> 30.15 tok/s) | 3.179 s/23 (6.920 tok/s) → 2.364 s/23 (9.305 tok/s) | 144.5 → 107.5 ms |

Prefill moves are not attributable to the M=1-only kernel (M>1 path unchanged); they are
fresh-run/page-cache variance as before. Same-session control on the old scalar path read
132.2 / 139.1 ms/step (29x37 / haiku) against 109.9 / 107.5 after (1.17x/1.23x), so the ~17–25%
decode gain over slice-79's 147.1/144.5 is kernel-attributable. `:8020` stopped;
TensorFold :8000 and AMD :8010 untouched; no merge.

Files: `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm`,
`tasks/80-metal-post79-profile.md`, `MEMORY.md`; Mac logs
`~/ai/models/radiance-ds41/mac80-profile.log`, `mac80-profile2.log`, `mac80-profile-post.log`.

Gate: `harbor gate radiance-mac --json` → **PASS**, digest `5faa25e52bce16ee` (build-host
100% / 177 of 177 fast tests; build-mac passed, smoke-mac `radiance-on-mac-ok`). An earlier
attempt reported a single `runtime_test` host-gather read-ahead flake that passes alone and on
the rerun; unrelated to this Metal-only diff. No HIP path change; TensorFold :8000 and AMD :8010
untouched.

Open questions: pre-existing rec74 libref host exact mismatch (unchanged); `--profile-ops`
after slice-79 batching reports GPUEndTime command-buffer event timestamps with negative/over-
small rows (a future profiling fix; top-row aggregates + profiles here are quoted with that
caveat); `token_map`/`embed_lookup_ggml` first-prefill first-touch cost (~1.3–2.1 s / 0.6 s)
is still unexplained; remaining top decode rows for slice 81 are `moe_gemm_ggml`,
`attn_sparse_sink`, `router_scored_topk`, host `swiglu_clamped`, `gemm_nt`, `mhc_mix`;
`device_test` on Metal still has the 22 pre-existing unrelated failing assertions (event/gate
set passes). The slice left `gemm_nt_ggml` at 13.86 ms / 13.46 ms for `moe_gemm_ggml` — a
different summation order (plain simdgroup butterfly like TensorFold `mv*.metal`) would likely
pass kbench similarly but changed the greedy haiku; the exact-order form was kept to satisfy
"answers unchanged".
