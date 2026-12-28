# 168 — 8-slot serving: `ref_ngram_ids` at M=32 + the M=32 decode loss (map) + one lever

Mac Metal line, base `main` `f85491f3` (v2.13.0-rc4 + 167), branch `night/168-8slots`. Quiet `:8020`
(daily `:8000` stopped, left down; `:8010` never touched), BB L8 corpus 48 req (`tools/probe_l8_ttft.py`),
`max-num-seqs` 4 vs 8, lever on/off on the same build.

## Bar

| bar | result | |
|---|---|---|
| 8 slots stable, 48-req L8 run, coherent | 4 of 5 runs 48/48; 1 run died step 524 (M=34 refusal, see below) | **partial** |
| L8 TTFT p50 ≤ 5 s / p99 ≤ 10 s (stretch 25) | **0.93 s / 2.78 s** (4 slots: 14.70 / 47.59 s) | **MET** |
| per-req decode ≥ 21 tok/s | 13.72 (lever on) / 11.7 (lever off) vs 22.71 at 4 slots | **MISS** (bar misses, −40%) |
| aggregate ≥ 58 tok/s | 74.4 (lever on) / 67.9 (off) / 63.0 (4 slots) | **MET** |
| single-stream decode/prefill ±2 %, flag off | M≤6 path untouched by construction (branch is M 17..63); `RADIANCE_GG_TILED_M=0` restores the old dispatch | by construction |
| rollback env flag | `RADIANCE_GG_TILED_M=0` | done |
| rec168 fixtures | no kernel math changed (dispatch only; the tiled kernels are the prefill M≥64 ones) | n/a |

## 1. Map: where the M=32 decode loss is (quiet :8020, `--profile-ops`, 64-step deltas, ms/step of positive device time)

8 concurrent greedy 300-token streams at `max-num-seqs` 4 (M≈16 rows, 3–4 seqs) vs 8 (M≈32–40 rows,
8 seqs). `--profile-ops` slows the step but the per-op device spans and launch counts are exact:

| op | L4 M≈16 | L8 M≈32 | ratio | why |
|---|---:|---:|---:|---|
| `gemm_nt_ggml` (dense GGUF GEMV, 562 calls/step) | 33.8 | **83.4** | 2.47 | `gg_batch` chunk loop: M 7..63 splits into `ceil(M/6)` launches at row offsets (3 launches/call = 1 686 launches/step at M=16; 6/call = 3 372 at M=32) — each ≤6-row chunk re-reads the whole dense weight |
| `moe_gemm_ggml` gate_up N=4608 iq2 | 22.4 | **42.7** | 1.91 | 36 layers, 0.62→1.19 ms/call: routed slots ∝ rows (16×6=96 → 32×6=192), each slot streams its expert weight; distinct experts ~85→~151 |
| `moe_gemm_ggml` down N=5120 | 11.4 | 22.3 | 1.96 | same, ∝ T |
| `logits_gemm_ggml` (vocab head, q6_K, 2 calls) | 6.7 | 13.1 | 1.96 | also chunked: 7→13 launches/step |
| `gemm_nt` | 8.4 | 13.0 | 1.55 | |
| `moe_gemm_q` (drafter MoE) | 5.6 | 11.1 | 1.98 | |
| `attn_sparse_sink` (decode attention) | 2.5 | 6.3 | 2.5 | rows × context |
| `mhc_post_collapse_rmsnorm_fold` | 7.9 | 7.8 | 1.0 | flat |
| `embed_lookup_planes` (host) | 3.0 | 6.6 | 2.2 | bytes ∝ rows |
| **sum** | **109.5** | **220.2** | **2.01** | |

**Where the 40 % is:** the verify step's work doubles with the row count, and the rows each sequence
verifies are fixed (`1+n_spec`), so per-req decode = tokens/step ÷ step-time halves while aggregate
stays flat (63–74 tok/s at both 4 and 8 slots). The doubling is not one bad kernel: **~38 % of it is the
dense GEMV chunk loop** (38→83 ms/step; per-call `ceil(M/6)` weight re-reads), **~33 % MoE expert-weight
bandwidth** (T×top_k slots: 34→65 ms/step, near the physical floor for this q2/q3 MoE at 8 streams),
6 % logits, 6 % attention, 5 % drafter MoE, the rest row-proportional. Per-op first-use JIT shapes are
not involved (steps 300–600 are steady state).

## 2. Lever (one, from the map): tiled dense GEMV for the 8-slot verify band

`libr4d/r4d_ds41_ggml_metal.mm` `gg_gemm_m`: for **M 17..63** (the M≤16 fast path is untouched), K≤8192,
K%32==0 — dense q8_0/q5_K/q6_K with **N ≥ 16384**, or the **logits** head (ty q6_K) — take the tiled
prefill kernels (BM=64 × 128-col tile, "same arithmetic as gg_dot"; partial-last-tile rows are the
prefill M≥64 path's own tail case) instead of the ceil(M/6) chunk launches: one weight pass a tile.
Rollback `RADIANCE_GG_TILED_M=0`.

Why the N gate: the tiled grid is `nm × nb` = `1 × ceil(N/128)` threadgroups; at N=1024/1280/512 it is
8–10 TG and collapses (measured: N=1024 K=4096 216 calls/step, 12.8→43.0 ms; N=1280 2.5→7.3), while the
wide bands win big: N=32768 K=1280 16.13→2.39 ms/step, N=32768 q5_K 7.64→1.16, N=25600 K=6144
2.86→0.81, logits 13.1→3.1 (launches 13→2). With the N gate the chosen groups save ~32 ms/step of
220 (−15 %) — measured below.

## 3. `ref_ngram_ids` at M=32

- The **fixed-shape refusal of 159 does not reproduce on this tip**: a 7-sequence decode verify at M=32
  (rows 6,5,5,4,4,4,4 summing 32, state `[8,1,8]`, W=8) passes every check. Pinned as a regression test
  `op_ngram_ids_ds41_verify_m32` in `tests/ref_test.cpp` (asserts OK and the ids formula for every row).
- **Added invariant**: `Scheduler::init` now caps `verify_rows_` at the conv window's fit —
  `conv_window_entries(d, n_spec) - (conv_width - 2)` = `1+n_spec` rows for a `RAD_KV_CONV` group — so a
  chain path cannot verify more rows than the window's shifted write-back holds.
- **What the 8-slot failures actually are**: intermittent *step* refusals of `ngram_ids` on a wide
  verify — M=18/16 with 3 seqs, M=34 with 8 seqs (hits at step 524–526 of an L8 run; 159's was M=32 at
  525). They are not a fixed geometry gap (see test). A plugin-side sanity check on the `cu` operand
  (cu[0]==0, cu[Dn]==DT, strictly increasing) **passed** on the M=34 failure, so the op refused on a
  data-dependent check (a row wider than 6 overflows `ctx-1+T > W`, or the vsz/off constants); one
  earlier failure (M=18, 3 seqs) showed a garbled `cu` (`cu[0]=53950`, `cu[1]=-1444122334`) — an engine
  staging hazard not reproducible on demand. **Root cause of the intermittent refusal is still open.**
- Stability on the final source: 4 consecutive 48-request L8 runs 48/48; with the cap and the lever off
  1 of 5 48-request runs died at step 524 (M=34).

## 4. A/B, quiet :8020, same build (final source), BB L8 corpus 48 req

| arm | ok | wall | agg tok/s | TTFT p50 / p99 | queue p50 | prefill p50 | decode tok/s p50 (p90) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `max-num-seqs` 4 (lever inactive, M=16) | 48/48 | 230.5 s | 63.0 | **14.70 / 47.59 s** | 14.2 s | 0.42 s | **22.71** (32.0) |
| `max-num-seqs` 8, lever ON | 48/48 | 195.2 s | **74.4** | **0.926 / 2.78 s** | 0.41 s | 0.49 s | **13.72** (18.5, max 22.8) |
| `max-num-seqs` 8, lever OFF | 48/48 | 207.9 s | 67.9 | 0.911 / 2.83 s | — | — | 11.69 |
| (same, 2 more reps) | 48/48 ×2 | 213.6 / 213.4 s | 68.1 / 67.1 | — | — | — | 12.28 / 12.18 |

Lever effect at 8 slots: aggregate +9.6 %, per-req decode p50 +17 % (11.69→13.72), TTFT unchanged.
TTFT tail is fixed by the slots alone (queue 97 % of it at 4 slots → 0.41 s at 8). Decode is still
−40 % vs 4 slots: one dispatch lever cannot reach 21 tok/s because the MoE weight band (33 % of the step)
scales with T and is at its floor; closing the rest needs a multi-row (M≤32) shared-weight dense GEMV
kernel and the same for MoE's slot loop.

Single-stream: the tiled branch starts at M=17, so M≤6 (1 seq, n_spec 5 → 6 rows) never reaches it and
`RADIANCE_GG_TILED_M=0` restores the previous dispatch exactly. N=1 300-token load: 164 chunks
7.6–9.1 s on the 8-slot lever-off boot (4-slot boot 137 chunks 6.4 s; different stop point, not a
±2 % control). No MSL math changed → no rec168.

## Files changed

- `libr4d/r4d_ds41_ggml_metal.mm` (+25): tiled dispatch for M 17..63 dense/logits GEMVs, `RADIANCE_GG_TILED_M=0`.
- `core/sched/scheduler.cpp` (+10): `verify_rows_` capped at the `RAD_KV_CONV` window fit.
- `tests/ref_test.cpp` (+62): `op_ngram_ids_ds41_verify_m32`.

## Artifacts (`~/m168/` on the Mac)

`out/prof4.log` (L4 profile), `out/prof8.log` (L8, all-M16..63 trial), `out/prof8_on.log` (L8, trial),
`out/ab8_on.{json,txt}`, `out/ab4.{json,txt}`, `out/ab8_off.{json,txt}` (crashed, 38/48),
`out/ab8_off2.{json,txt}`, `out/ab8_off3_{1,2}.json`, `out/diag4..6.log`, `load.py`, `mac-8020*.yaml`.

## Gate

`gate radiance-mac` **PASS** `6bac9a1ee4ba9b79` on the code tip and **PASS** `ce56f0b8469cf556` on the committed tip (docs included) (build-host after the ccache `__FILE__`
trap on `rad_suite_text`/`rad_suite_format`, build-mac, smoke-mac). `:8020` killed by PID, `:8000` left
down, `:8010` untouched.
