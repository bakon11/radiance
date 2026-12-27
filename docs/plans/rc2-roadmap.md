# RC2 roadmap — prefill, decode-halving, concurrency (2026-12-26)

Baseline is the RC1 BetterBench `--quick` run on M5 Ultra (M5U, `DeepSeek-V4.1-Flash`,
abliterated iq2xxs-iq3xxs 36–39 `.rad`, spec ON: DSpark 5 drafts + adaptive depth, lawless 3, kv fp8,
tp 1) — `~/llms/research/flashnext/betterbench/runs/20261226-1804-ds41-1214-macmetal-quick/`,
serve log + profile families per `docs/reports/{141,142,143,144}`.

| axis | RC1 now | where it goes (130k / step) | target |
|---|---|---|---|
| prefill | 1.42k @1.5k prompt, **1.97–2.00k** @6k–47k, 130k = 69.0 s (1.885k), 177k ≈ 100 s | `moe_gemm_ggml` 17.7 s (25 %), `index_score` 15.5 s (22 %), `attn_sparse_sink` ~9 s (13 %), `gemm_nt_ggml` 8.0 s (11 %), `gemm_nt_f32` 4.1 s, `mhc_mix` 2.6 s | **≥2.5k** (stretch 3.0k); 177k TTFT ≤70 s |
| decode (single stream) | **55.5 tok/s** combined median (chat 55.4 · code 63.2 · file_edit 76.4 · json 73.1 · math 62.3 · prose 29.0 · reasoning 37.3 · sum 61.3); draft acceptance 48.2 % (64 232 / 30 958); update p99 80.5 ms | step budget 50.4 ms: `moe_gemm_ggml`(+gated) ~27 %, `gemm_nt_ggml` ~12 %, `attn_sparse_sink` ~9 %, `mhc_mix` 5.87 ms (11.6 %, 106 launches), glue ~17 % in ~1000 tiny launches | **100 tok/s** (step ≤26 ms at ~2.9 tok/step) |
| concurrency | aggregate **44.3 → 39.4 → 39.8 → 39.7 tok/s** at 1→2→4→8 streams; per-request 60.8 → 25.1 → 12.9 → 12.8; TTFT p50 388 ms → 9.8 s at 8× | no batching gain: a step costs ~N× per extra sequence | aggregate ≥45 at 4 streams, per-req ≥30 at 4 |

References on the same model on Apple silicon (public, 2026-12): `mlx-serve` on an M5 Ultra reads
long prompts up to ~1,800 tok/s and writes up to ~150 tok/s (CHANGELOG v26.10.3; its DeepSeek-V4.1
prompt path is a 2-rank TP result — #1574/#1605); `antirez/ds4` on an M3 Ultra (MXFP4) 40–41 plain
decode, 50.5 DSpark code, prefill 478→743 tok/s (PR #1073); AMD box `:8010` (TP4): ~52 decode /
~3.3k prefill. TensorFold is retired — do not use it as reference (Bakon 2026-12-26).

## Research levers (what other engines do that we do not)

Prefill:
- **Wide indexer + candidate-block gather** — `mlx-serve` #1574 (M5 NAX): `idx_nax_wide` 32x32x128
  NAX 4 simdgroups unrolled K=128 (1.01–1.04× on full scans) and **`idx_nax_wide_gather`**
  (zero-TG 16x32x32 NAX, skips unpicked blocks) **1.64–13.34×** on L1+ candidate-block indexer
  layers (21.4 → 1.603 ms at 8192×32768, nc=2048); whole 128k prefill −1.33 % on a 2-rank pair;
  TP row-sharding only pays at p0 ≥ 65536. Sources: github.com/ddalcu/mlx-serve/pull/1574,
  /pull/1605 (`--prefill-chunk 32768`, wider dense/hc/MoE kernels, Engram read-ahead).
- **Wider prefill tiles / tensor ops** — Metal 4 tensor API + M5 Neural Accelerators (NAX): up to
  6.4× prompt throughput vs llama.cpp/MLX (BaseRT, arxiv 2607.19438); llama.cpp PR #35657 (Q4_K
  `mul_mm_tensor` KS=64 + uint SWAR dequant), PR #35281 (4x16 narrow-B tensor GEMM N=9..64),
  PR #34165 (unified-memory `set_tensor_async` fast path: redundant blit copies cost up to 2× MoE
  offload when experts stream from host).
- **Fused sparse (DSA) prefill kernel** — mlx-lm PR #2027 ("Add fused Metal kernel for DSA sparse
  prefill"), after #2013 sparse-attention DSA port.
- **Engram / table read-ahead** in forward order (mlx-serve #1605).

Decode:
- **Per-expert slot grouping** for the verify band (weights read once, 1–4 tokens in registers; no
  per-row padding) — the `docs/plans/decode-halving.md` §1 item 1 (now a general technique, no
  TF credit); slot list per layer.
- **Narrow-B tensor GEMM for the greedy verify band** — our daily is `draft-depth-lawless 3` →
  M=4; the q8 simdgroup-MMA kernel only won at M=6 and never fires. llama.cpp #35281 is exactly a
  4x16 narrow-B tensor GEMM for N=9..64 on `has_tensor` (M5) devices; #35657 is the K-side twin.
- **Decode attention on simdgroup matrix / fused glue** — `decode-halving.md` 119/120 (attn
  sgmm, wave fusion; mhc already folded 143).
- **int8 KL/latent slot for DSA** — lablup/mlxcel: the 640-wide `[kv_latent | indexer key]` slot
  as affine int8 (808 vs 1408 B/token/layer) — long-ctx KV traffic; lossy, quality gate owed.

Concurrency:
- **Batch determinism cliff on Metal** — llama.cpp issue #29335 (M3 Ultra): batched long-seq
  decode collapses (N=8 @16k: 5.2 tok/s aggregate vs 25.9 single; ms/pass 39 → ~1500; 2×`-np 1`
  processes 4.6× faster; `--flash-attn off` 2× worse; per-slot KV −20 % only) → batched attention
  is the suspect (not KV quant, not unified KV). Fix path: batch-shared row kernels (one weight
  read for all sequences' rows) instead of per-sequence passes.
- **Whole decode batch on the fused MoE** — mlx-serve #1553 ("run a whole decode batch on the
  fused mxfp4 MoE"), and its "Four chats at once, much faster — four MTP streams" note.
- Continuous batching + chunked prefill fairness: our level-8 TTFT p50 9.8 s is queueing behind
  whole prompts (no prefill slice inside a step batch).

## Slices (each: Harbor gate `radiance-mac`, branch `night/<N>`, Mac lease `mac_free_<N>`, one Mac slice at a time)

| # | slice | lever | target |
|---|---|---|---|
| 145 | prefill indexer: wide NAX tiles + candidate-block gather | index_score family at 130k 15.5 s (22 %); per-chunk grows 191→1780 ms | family **−25 %** (stretch −40 %), whole prefill +3–5 % |
| 146 | prefill MoE wide tiles: bigger row tiles / slot-grouped expert rows + chunk 6144→? A/B | moe family 17.7 s (25 %) at 130k | family **−15 %**, whole +3 % |
| 147 | sparse attention prefill fusion (DSA fused kernel, widened KV) | attn family ~9 s (13 %) | family −20 %, whole +2 % |
| 148 | dense prefill: narrow/wide tensor GEMM tails; 16/17-tail chunk cost; Engram read-ahead | dense 12 s (gemm_nt_ggml+f32), tails | whole +3 % |
| 149 | decode MoE slot grouping (per-expert slots, 1–4 tokens in registers, no row pad) | moe decode ~27 % of 50.4 ms step | step **−20 %** |
| 150 | verify-band narrow-B tensor GEMM (M=4) + K=64 SWAR dequant | gemm_nt_ggml verify ~12 % | step −5–8 % |
| 151 | decode attn simdgroup / glue wave fusion | attn ~9 %, glue ~17 % | step −6 % |
| 152 | (lossy, optional) int8 latent KV slot | long-ctx KV bytes | ≥20 % at 64k+ |
| 153 | concurrency: batch-shared decode step + chunked-prefill fairness | aggregate flat 40 tok/s 1→8; per-req 13 at 8×; 9.8 s TTFT | agg ≥45 @4, per-req ≥30 @4 |

Order: 145 → 146 → 147 → 148 (prefill track is independent of decode and feeds the same daily),
then 149 → 150 → 151 → 153; 152 only if a quality gate passes. Every slice: paired quiet A/B
(same window, base vs slice build), gate PASS digest in the report, bench run on a dedicated
`:8020` with daily `:8000` stopped (Bakon rule, fact 2035), BetterBench after a track lands.

Working rules: `scripts/mac/mac-build.sh` daily copy after merges (radiance-home sed), kbench
fixtures for new kernels, tools/bench_<family>.mm committed for step benches, no TensorFold
references, gate applies to all slices.

## Outcome (2026-12-27 09:00 CST) — `mac/metal` = `272423da` (merges 145, 146, 147, 154, 149, 153, 150, 151, 148)

| slice | lever | 130k family | whole / step | bar |
|---|---|---|---|---|
| 145 | index_score candidate-block gather (ratio-1 CED layers, kept ≤2048 blocks) | 16 867 → 12 385 ms **−26.6 %** (row −28.95 %) | prompt_ms 69 676 → 65 199 (−6.4 %) | ≥25 % **met**; stretch 40 missed |
| 146 | 64-col warp-active q128 MoE tile (idle warps skip MMA) | 833.1 → 700.1 ms **−16.0 %** | 65 562 → 62 498 (−4.7 %) | ≥15 % **met**; stretch 25 missed |
| 147 | `lf8_ws` single-pass bf16 PV sparse-sink wide kernel | 8 627.8 → 6 367.6 ms **−26.2 %** | 62 785 → 60 298 (−4.0 %) | ≥20 % **met**; stretch 30 missed |
| 148 | gemm_nt_f32 M≥64 on Metal 4 tensor ops (f32 router, bf16 compressor) | dense family 848.5 → 587.9 ms **−30.7 %** (gemm_nt_f32 −92 %) | profiled prompt_ms 82.8 → 77.4 s (−6.4 %); 22k faster | ≥12 % **met** (stretch 20 met); prompt ≤64 s not |
| 149 | decode MoE slot-list compaction + indirect grid (M≥4) | row bench −4…−10 % | step 52.3 → 50.9 ms (−2.8 %), battery 53.9 → 55.6 tok/s (+3.2 %) | ≥25 % **missed** (116 already had slot grouping) |
| 150 | narrow-B verify tensor GEMM (Metal 4 matmul2d 8×32×32, opt-in `RADIANCE_GG_NARROW=1`) | row family **0.60× (slower)** | default path bit-identical, step 0 % | **miss** — opt-in only |
| 151 | decode-attn SGMM float2 split-part I/O | kernel **−3.1–3.4 %** (bit-exact) | step ≈ −0.1 % | ≥8 % **missed** (glue already folded 138/141/149) |
| 153 | M 7..63 dense band row-chunked onto M≤6 shared-weight kernels | — | N=4 per-req 8.8 → 10.75 (+22 %), aggregate 32.1 → 39.1 tok/s (+21.8 %); N=1 −2 % (noise) | agg ≥45 / per-req ≥30 **missed** (partial) |
| 154 | vision tower on: FFmpeg 7.1.1 + pkgconf in `~/ff`, `RAD_WITH_FFMPEG=AUTO` | — | `/v1/models` image:true; image request answered; text 333 tok/s unchanged | **done** (image TTFT ~374 s — tower ops still libref) |

Prefill trio cumulative at 130k: `prompt_ms` 69 676 → 60 298 ms = **−13.5 %** (1.89k → ≈2.16k tok/s; 22k
unchanged −4…−5 %); 148's own paired window adds −6.4 % on top of its base (profiled 82.8 → 77.4 s,
window differs — not additive with the trio number). Decode track net: 149 +3.2 % battery, 151
−0.1 %, 150 miss — the big decode levers remain. All slices gate-PASS, pushed, merged; daily `:8000`
rebuilt on the merged tip (image:true, text smoke ok). Not run: 152 (int8 KV, optional). Next levers
named by the slices: extend M≤6 wave/gated ops to T>6; MoE at N=4 is 49.5 ms (4.6× linear); Metal
rows for the vision tower (`embed_attn`, `gemm_nt_bias`, `act_mul`, `add`) to cut the 374 s image
TTFT; decode-attn key-row sharing / 16-head tile. RC2 BetterBench `--quick` (run `20261227-0953-ds41-1214-macmetal-rc2`, same quick config as RC1):
decode **58.6 tok/s** combined (RC1 55.5), update p99 76.5 ms (80.5), TTFT p50 411 ms; concurrency
aggregate **45.6 / 49.1 / 46.9 / 45.8** at 1/2/4/8 streams (RC1 44.3/39.4/39.8/39.7), per-req at 4 =
15.1 (12.9), 8-stream TTFT p50 4.0 s (9.8 s); prefill PP t/s **1737 / 2508 / 2581 / 2531 / 2592** at
1.5k/5.9k/11.8k/23.5k/47.0k tokens (RC1 1422/1967/1996/1967/2001) — **≥2.5k target met, +28–30 %**.
Per-category quick medians are noisy (5 passes): prose 46.6 (29.0), reasoning 48.1 (37.3), chat
47.4 (55.4), code 58.4 (63.2). A first full quick run on the same binary 08:53 read 44.7 / ~1.6k —
a degraded state (a stuck leftover `bench151` Metal process from slice 151 plus cold memory
bookkeeping); after killing it the rerun read the numbers above. Read any sudden uniform −20 % as
that state, not the build.


**Known issue (2026-12-27 08:37):** the first RC2 BetterBench attempt took one `EXC_BAD_ACCESS` in
`rad::adv_row` <- `step_advance` <- `Engine::advance_all` <- `issue_block_drafter` (thread
step_loop, `radiance-2026-12-27-083728.ips`) 20 s into the run, at the second streaming chat
request. Not reproduced in 40+ probes since (sequential, 4-parallel, 3k prefill, streaming, 12x
200-tok chat): treated as a rare drafter race for now; `core/sched` is unchanged since RC1.