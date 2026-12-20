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

Slice 82 landed (**PASS**, gate digest `47ecab24dbd9875a`); branch `night/82-metal-big-matvecs`, not merged.
`libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm`; no HIP/ABI change.

**`gemm_nt_ggml` (M=1, bf16 out).** Replaced slice-80's one-row `gg_mv_bf16` with an exact-order
multi-row family `gg_mv_rows<R,NGW>`: R rows share one threadgroup (one 32-lane warp a row), each row
gets its own bank-XOR-swizzled group-sum slice in the 32 KiB threadgroup pool, and R lanes add the
rows' sums side by side in the scalar (block, unit, group) order. Buckets selected by `ng = K/8`:
`32x256` (ng<=256), `16x512` (<=512), `12x640` (<=640), `10x768` (<=768), `8x1024` else, all
`K<=8192`. No M>1/logits change (`gg_dense_f32` logits unchanged). Kbench `rows_q6_K.rkb` and
`rows_q5_K.rkb` M=1 `gemm_nt_ggml_qk256_gemv` rel **0.000e+00**; rec80 passed unchanged; profile
decode row **7.762 ms / 562** (before 15.507; 2.0x). Cold timing-only ballpark on rec80:
N=1024 K=4096 q6_K 38.69 -> **31.35 us**, N=1280 K=5120 q6_K 77.26 -> **62.87 us** (n=1).

**`moe_gemm_ggml`.** The 12.0 ms row was decode-ALU bound in the shared `gg_dot_group` (iq2_xxs /
iq3_xxs byte-grid extraction + int->float per weight); it now reads precomputed **constant float grid
tables** (`kIq2xxsF` 2048 floats / 8 KiB, `kIq3xxsF` 1024 floats / 4 KiB) with two `float4` loads per
group, keeping the identical `db * grid * sign` scalar expression (integers 8/25/43 etc. exactly
representable), so greedy bits are unchanged. Profile decode row **4.355 ms / 80** (before 12.018;
2.76x). The bucket `12x640` also aids K=5120 gemv shapes.

**Rejected design.** Vectorised `uint4` x loads in `gg_dot_group` (bf16 halves `v<<16`/`v&0xffff0000`)
were built first: `rows_ggml`/`rec80` still passed and profile read gemm 10.9 / moe 7.7, but the
greedy haiku changed (`Snow-capped peaks stand tall, / silent white against the sky, / winter's frozen
breath.`) vs slice 81's exact haiku, so the whole x-vector path was reverted; exact haiku returned.
Slice-81's 32-lane threadgroup MoE prototype (33.1 ms) remains blocked/occupancy-limited.

**Kbench (Mac, libref oracle, final exact build).** `rows_ggml.rkb --all-rows --max-cases 1`:
22/22 passed, worst rel_l2 **1.824e-06** (same as slice 81; q5_K/q6_K/q8_0). `rec80.rkb
--max-cases 0`: **1140/1140** passed, worst **4.415e-04** (same as slice 80). `rows_q6_K`,
`rows_q5_K`, `rows_q8_0 --all-rows --max-cases 1`: 8/8 each (worst 4.527e-07 / 3.316e-07 /
1.355e-07). Note `rows_iq2_xxs.rkb`/`rows_iq3_xxs.rkb` fail their own host `ref_*` row too (stale
fixture vs current libref, pre-existing rec74 family); device rows agree with libref host.

**Serve :8020 (`mac82.yaml` fresh restart, cache_n=0, same prompts, quiet TensorFold; `mac82-serve3.log`).**
Answers all unchanged: `1073` (stop), exact 3-line winter haiku (`Snow-capped peaks stand tall, /
Winter's breath upon the ridge, / Silent, white, and still.`, stop, 12/23), `17 multiplied by 23 is
**391`, identical 8-token `Hello! How can\n can I help`. Baseline is the 21:41 slice-81 unmodified
quiet measurement (step = predicted_ms/predicted_n, same script); earlier TensorFold-in-flight runs
read 75-85 ms and were discarded.

| prompt | before step (tok/s) | after step (tok/s) | after prefill |
|---|---:|---:|---:|
| 29x37 | 52.3 ms (19.12) [warm 55.3-55.4] | **49.3-49.6 ms (20.15-20.29)** | 314.8 ms |
| winter haiku | 79.8 ms (12.54) | **71.1-71.4 ms (14.01-14.06)** | 253.6 ms |
| 17*23 | 62.4 ms (16.02) | **55.5-56.0 ms (17.85-18.02)** | 261.8 ms |
| Hello | 62.2 ms (16.07) | **55.5-55.6 ms (17.98-18.03)** | 198.6 ms |

All after reps 0-2 stable (first rep cold prefill only; minor ~0.3 ms spread); `.8020` stopped after
the runs.

**Post-change profile (`mac82-profile-new.log`, RADIANCE_PROFILE_EVERY=1, same prompts, spare
`:8020`, final exact build; `--profile-ops` restores syncs, absolute totals not the serve bench).**
Decode average over 22 steady dump deltas: **42.388 ms** total (before 57.002). Top rows:
`embed_lookup_planes` 11.758/2 host (page-cache noisy), `gemm_nt_ggml` **7.762/562**
(15.507 -> 2.0x), `attn_sparse_sink` 6.155/40, `moe_gemm_ggml` **4.355/80**
(12.018 -> 2.76x), `gemm_nt` 4.152/21, `mhc_mix` 3.935/80, `rope_rows_roundtrip` 1.693/52,
`stream_gate_add` 1.601/2, `gemm_nt_f32` 1.145/43, `mhc_post_collapse_rmsnorm` 0.941/78,
`index_score` 0.709/8, `logits_gemm_ggml` 0.704/1, `sample_argmax` 0.372/1 host, `index_topk`
0.350/8, `mhc_post` 0.345/2 host. Prefill dump0 this run **3200.05 ms** (first-touch cold:
`token_map` 2070.274/3, `embed_lookup_ggml` 604.550/3, host `embed_lookup_planes` 171.580/6;
`gemm_nt_ggml` **103.745/1686** vs 127.888, `moe_gemm_ggml` **84.979/240** vs 96.487,
`attn_sparse_sink` 74.086/120, `mhc_mix` 22.227/240, `gemm_nt` 17.466/63, `router_scored_topk`
16.047/120; token_map/embed first-touch still open).

Remaining rows for slice 83: `attn_sparse_sink` 6.155/40, `gemm_nt` 4.152/21, `mhc_mix` 3.935/80
(do not tune), `rope_rows_roundtrip` 1.693/52, `stream_gate_add` 1.601/2, `gemm_nt_f32` 1.145/43,
`mhc_post_collapse_rmsnorm` 0.941/78, `index_score` 0.709/8, `logits_gemm_ggml` 0.704/1, plus host
`embed_lookup_planes` (page-cache 0.2-11.8 ms/2) and `sample_argmax` 0.372/1; prefill first-touch
`token_map`/`embed_lookup_ggml` still open. Pre-existing caveats: attn precise::exp 5.342e-05,
rec74 libref own-host exact mismatch, 22 unrelated Metal device_test fails, `--profile-ops`
negative tail rows.

Open questions: the exact-bit cost of the `uint4` bf16 x-load path (bit-identical source order,
different codegen rounding) changed greedy text; a future x-vector design needs explicit fp-contract
control or four-answer proof. The MoE row (one thread per output, now 4.355 ms/80) still has no
lane-parallel exact-order reduction under 4 KiB shared; float tables were the win instead.
`rows_iq2_xxs`/`rows_iq3_xxs` fixtures are stale against libref host (need re-record if relied on).

