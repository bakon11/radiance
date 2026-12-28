# 168 — 8-slot serving: `ref_ngram_ids` at M=32 + the M=32 decode loss (map) + one lever

Mac Metal line, base `main` `f85491f3` (v2.13.0-rc4 + 167), branch `night/168-8slots`. Quiet `:8020`
(daily `:8000` stopped, left down; `:8010` never touched), BB L8 corpus 48 req (`tools/probe_l8_ttft.py`),
`max-num-seqs` 4 vs 8, lever on/off on the same build.

**168b (review reject close, base `f3c2ae1b` = rc4+167+168+169):** the M 17..63 dispatch now uses the
non-nax `gg_tile_*` pipes 24..27 (no 11-bit half weight staging); measured drift/controls, scheduler-cap
assertion, corrected wording and 169's stability evidence are in §2–§4. Code: `r4d_ds41_ggml_metal.mm`
(dispatch), `scheduler.h` + `tests/sched_test.cpp` (cap accessor/assertion).

## Bar

| bar | result | |
|---|---|---|
| 8 slots stable, 48-req L8 run, coherent | 4 of 5 runs 48/48; 1 run died step 524 (M=34 refusal, see below) | **partial** |
| L8 TTFT p50 ≤ 5 s / p99 ≤ 10 s (stretch 25) | **0.93 s / 2.78 s** (4 slots: 14.70 / 47.59 s) | **MET** |
| per-req decode ≥ 21 tok/s | 13.72 (lever on) / 11.7 (lever off) vs 22.71 at 4 slots | **MISS** (bar misses, −40%) |
| aggregate ≥ 58 tok/s | 74.4 (lever on) / 67.9 (off) / 63.0 (4 slots) | **MET** |
| single-stream decode/prefill ±2 %, flag off | **measured**: M=1 long-prompt control 3/3 token-id md5 + every logprob bit-identical on vs off; decode 45.73 vs 45.67 tok/s (+0.13 %), prefill 308.6 both, TTFT 410.2 vs 410.3 ms | **MET** |
| rollback env flag | `RADIANCE_GG_TILED_M=0` | done |
| rec168 fixtures | no MSL kernel changed (dispatch only, to the existing `gg_tile_*` 24..27 pipes) | n/a |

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
K%32==0 — dense q8_0/q5_K/q6_K with **N ≥ 16384**, or the **logits** head (ty q6_K) — take the non-nax
`gg_tile_*` prefill kernels, pipes **24..27** (BM=64 × 128-col tile, fp32 weight staging in `gg_dot`'s
block/unit/group scalar order; partial-last-tile rows are the prefill M≥64 path's own tail case) instead
of the ceil(M/6) chunk launches: one weight pass a tile. Rollback `RADIANCE_GG_TILED_M=0`.

**Arithmetic (168 review, corrected):** the nax half-`matmul2d` pipes (45..48,
`gg_nax_dense_q8/q5/q6/q6_f32`) round q6_K/q5_K weights to 11 bits —
`r4d_ds41_ggml.metal:2206-2208`, slice 100 runs dense uncompensated with text drift accepted
(`kCompDense = false`). 168's first dispatch tried those first, so "same arithmetic as gg_dot" was false
for it. 168b dispatches to `gg_tile_*` 24..27 (no half weight staging; same gg_dot scalar order). Note
`gg_tile_*` is still **not byte-identical** to the chunk path it replaces: the M≤6 chunk kernels
(`gg_warr_m*`) reduce in TensorFold's 32-chain + 5-step-tree order, a different fp32 summation order.
Measured effects are below.

Why the N gate: the tiled grid is `nm × nb` = `1 × ceil(N/128)` threadgroups; at N=1024/1280/512 it is
8–10 TG and collapses (measured: N=1024 K=4096 216 calls/step, 12.8→43.0 ms; N=1280 2.5→7.3), while the
wide bands win big: N=32768 K=1280 16.13→2.39 ms/step, N=32768 q5_K 7.64→1.16, N=25600 K=6144
2.86→0.81, logits 13.1→3.1 (launches 13→2).

**Measured drift / controls (quiet `:8020`, 168b build; scripts in `~/m168b/compare_tiled.py`,
`cmp_tiled.py`, `rep_l8.py`):**

- **M=1 single-stream control (flag on vs off):** 3 greedy 300-token prompts of 156/126/123 tokens
  (prefill M≥64 → the same dense_i8 path both arms; 1-seq decode ≤16 rows → the M≤6 path): token-id
  md5 identical 3/3, every logprob bit-identical (0 differing entries); prefill 308.6 tok/s both,
  decode 45.73 vs 45.67 tok/s (+0.13 %), TTFT 410.2 vs 410.3 ms. |Δ| ≤ 0.2 %, well inside ±2 %.
- **M 17..63 short-prompt smoke (167's `~/m167/smoke167.py` ported to `~/m168b/`):** 4 docs + image,
  prompts 18/14/18/<17 tokens. M≤16 docs (14-token DOC1, DOC3) are byte-identical flag on vs off and
  equal the 167 baseline `~/m167/smoke_out.json`; the two 18-token docs (DOC0, DOC2) change wording
  flag on vs off (coherent; lengths 347 vs 372 and 314 vs 431 chars); image "Red" both. So the tiled
  branch's summation order is observable at M=18 prefill; M≤16 is unchanged.
- **8-slot on vs off token ids/logits** (same 8 prompts, 2 reps × 8 streams × 300 greedy tokens with
  logprobs): nax dispatch: 1897/2400 and 2035/2400 token ids differ, mean |Δlogprob| 0.129/0.150, max
  1.41/1.26; final `gg_tile_*` 24..27 dispatch: 2119/2400 and 2036/2400 differ, mean |Δlogprob|
  0.226/0.217, max 1.46/1.59. **Caveat:** 8-slot live serving is not bit-reproducible run-to-run —
  two identical 8-stream greedy runs on the same boot, same flag, same prompts differed in 8/8 md5s
  and 2389/4800 logprob entries (also with `--deterministic` static placement, matching the engine's
  note that deterministic does not pin batch positions, spec §19). The on/off token diff therefore
  bounds kernel + scheduling changes together, not the tile kernel alone; the M≤16 controls above
  isolate the flag.

## 3. `ref_ngram_ids` at M=32

- **M=32 verify geometry pinned by test**: the fixed-shape geometry already passed on this tip; a
  7-sequence decode verify at M=32 (rows 6,5,5,4,4,4,4 summing 32, state `[8,1,8]`, W=8) passes every
  check. Pinned as a regression test `op_ngram_ids_ds41_verify_m32` in `tests/ref_test.cpp` (asserts OK
  and the ids formula for every row). It is not a fix for the intermittent refusal.
- **The intermittent refusal is the `cu` guard on stale/corrupted `cu` bytes** read from the
  single-buffered step slab by the host-domain op (169, `docs/reports/169-ngram-m32-crash.md`):
  diag2's `cu[0]=53950` (not 0) is impossible for any staged `cu`; the M=16 step-526 failure matches a
  stale 18-row `cu`. The window guard cannot fire on a legal verify: for ds41 (`heads=24`, `ngram=4`,
  `eos=2`, `n_spec=5`) `ctx=3`, `W=conv_width-1+n_spec=8`, `verify_rows_=6`, every draft source caps
  `n_draft<=5` → `T=1+n_draft<=6` → `ctx-1+T<=8=W` with zero slack; rows are checked per sequence, so
  an 8-seq M=34 verify (rows 6,5,5,4,4,4,3,3) needs no total-row cap. The engine staging hazard is
  open, not fixed; 169 added refusal diagnostics and `op_ngram_ids_ds41_verify_m34` (819 checks).
- **Scheduler cap kept + asserted (cheap host test):** `Scheduler::init` caps `verify_rows_` at
  `conv_window_entries(d, n_spec) - (conv_width - 2)` = `1+n_spec` rows for a `RAD_KV_CONV` group
  (169 confirms this is exact and sufficient). 168b adds a one-line `Scheduler::verify_rows()` accessor
  and `tests/sched_test.cpp::verify_rows_is_the_conv_window_fit`: `verify_rows()==6` for the fixture's
  `RAD_KV_CONV conv_width=4` group at `n_spec=5`, `verify_rows()-1==5`, the 8-seq M=34 layout rows
  `{6,5,5,4,4,4,3,3}` each `<= verify_rows()` and summing 34; `n_spec=3` → `verify_rows()==4`.
- **Stability:** 169's 12 consecutive 48-request L8 runs at 8 slots (6 pre-final + 6 final tip, walls
  190–201 s / 186–199 s, agg 73.0–75.9) were clean on the identical logic. On this 168b build the first
  final-config 48-req run was 48/48, the repeat died at 37/48: `ngram_ids refused (cu)` at step 524,
  M=32, `cu[0]=2122709449, cu[1]=-511361556` (`~/m168b/serve_on5.log`) — the same open staging hazard,
  not a geometry gap (169's diagnostics print it cleanly).

## 4. A/B, quiet :8020, same build (final source), BB L8 corpus 48 req

| arm | ok | wall | agg tok/s | TTFT p50 / p99 | queue p50 | prefill p50 | decode tok/s p50 (p90) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `max-num-seqs` 4 (lever inactive, M=16, 168) | 48/48 | 230.5 s | 63.0 | **14.70 / 47.59 s** | 14.2 s | 0.42 s | **22.71** (32.0) |
| 8 slots, lever ON, nax 45..48 (168's dispatch; 168b pre-switch) | 48/48 | 193.6 s | **74.3** | 0.883 / 2.757 s | 0.38 s | 0.49 s | 13.01 (18.8) |
| 8 slots, lever ON, final `gg_tile_*` 24..27 (168b) run 1 | 48/48 | 215.1 s | 67.6 | **0.988 / 2.848 s** | 0.48 s | 0.50 s | **12.60** (17.0) |
| same run 2 | 37/48 | 148.6 s | 58.6 (37 req) | 0.963 / 2.840 s | — | — | 12.19 |
| 8 slots, lever OFF, final (168b) | 48/48 | 210.7 s | 67.7 | 0.972 / 2.754 s | 0.46 s | 0.51 s | 11.41 (16.5) |
| (168's original nax rows) | 48/48 | 195.2 / 207.9 s | 74.4 / 67.9 | 0.926 / 0.911 s | — | — | 13.72 / 11.69 |

168b final dispatch (non-nax `gg_tile_*`, no 11-bit weight rounding): TTFT p50 0.988 s / p99 2.848 s (bar
≤5/≤10 s), agg 67.6 tok/s (bar ≥58), per-req decode p50 12.60 (+10 % vs off 11.41), p90 17.0 (off 16.5).
The win is smaller than the nax dispatch's 74.3 / +17 % decode: non-nax gg_tile_* is slower on the wide
bands (it is the fp32 tile, not the half-MMA tensor path). Run 2 died at step 524 with the known
`ngram_ids refused (cu)` staging refusal (M=32, garbled `cu`, §3, 169's open hazard), not a shape/kernel
error from this change. TTFT tail is fixed by the slots alone (queue 97 % of it at 4 slots → 0.48 s at 8).
Decode is still −40 % vs 4 slots: one dispatch lever cannot reach 21 tok/s because the MoE weight band
(33 % of the step) scales with T and is at its floor; closing the rest needs a multi-row (M≤32)
shared-weight dense GEMV kernel and the same for MoE's slot loop.

Single-stream: the tiled branch starts at M=17, so a 1-seq decode (n_spec 5 → ≤16 rows) never reaches it;
measured M=1 long-prompt control is in §2 (3/3 md5 + all logprobs identical, decode +0.13 %, prefill
identical, TTFT 410.2 vs 410.3 ms). `RADIANCE_GG_TILED_M=0` restores the chunk dispatch; no MSL math
changed → no rec168.

## Files changed

- `libr4d/r4d_ds41_ggml_metal.mm`: tiled dispatch for M 17..63 dense/logits GEMVs to `gg_tile_*`
  24..27 (168b: non-nax; `RADIANCE_GG_TILED_M=0` rollback).
- `core/sched/scheduler.cpp`: `verify_rows_` capped at the `RAD_KV_CONV` window fit (168).
- `core/sched/scheduler.h` (+2): `Scheduler::verify_rows()` accessor (168b).
- `tests/ref_test.cpp`: `op_ngram_ids_ds41_verify_m32` (168), `op_ngram_ids_ds41_verify_m34` (169).
- `tests/sched_test.cpp` (+19, 168b): `verify_rows_is_the_conv_window_fit`.

## Artifacts (`~/m168/` and `~/m168b/` on the Mac)

`~/m168/out/`: `prof4.log`, `prof8.log`, `prof8_on.log`, `ab8_on.*`, `ab4.*`, `ab8_off2.*`,
`ab8_off3_*`, `diag2/4..6.*`, `load.py`, `mac-8020*.yaml`.
`~/m168b/`: `compare_tiled.py`, `cmp_tiled.py`, `rep_l8.py`, `m1_{on2,on3,off2}.json`,
`l8_{on,on2,on3,off,off2}.json`, `ab8_on.{json,txt}` (nax), `ab8_on2.{json,txt}`,
`ab8_on3.{json,txt}` (repeat, 37/48 cu refusal), `ab8_off.{json,txt}`, `serve_*.log`,
`smoke167.py`, `smoke_out_{on,off}.json`, `smoke167_{on,off}.log`, `mac-8020*.yaml`, `cfg_base.yaml`.

## Gate

`gate radiance-mac` **PASS** `4eaf7b628a52d700` on the 168b code+docs tip (build-host after the ccache
`__FILE__` trap on `rad_suite_text` `text_test.cpp.o` and `rad_suite_format` `quant_test.cpp.o` /
`recipe_test.cpp.o` rebuilt with `CCACHE_DISABLE=1`, build-mac, smoke-mac). 168's original gate was
`6bac9a1ee4ba9b79` / `ce56f0b8469cf556`. `:8020` killed by PID, `:8000` left down, `:8010` untouched.
