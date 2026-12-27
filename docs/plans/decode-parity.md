# Decode parity — plan (2026-12-23, host-only slice 105)

Goal: Mac decode from **18–52 tok/s by row** (doc 38.1) to **TensorFold solo 94.8 tok/s**
(spec-ON; TF's own doc decode has also read 81.6 in slice 87). Prefill is at 899 vs 981
and has a ladder; this is the decode ladder. All numbers below are read from committed
reports/source and the host scratch battery JSON; no Mac command was run.

## 1. Facts

### Battery (`~/.hermes/cache/scratch/mup13/{b7,s7}.json`, `predicted_per_second`, spec ON)

| row | b7 tok/s | s7 tok/s | s7 col A n/ms | predicted_n | draft/accepted |
|---|---:|---:|---:|---:|---:|
| 29x37 | 27.5 | 28.0 | 42.0 | 3 | 5 / 1 |
| haiku | 18.5 | 18.8 | 19.7 | 23 | 80 / 6 |
| 17x23 | 46.2 | 47.0 | 53.7 | 8 | 10 / 6 |
| hello | 23.0 | 23.2 | 26.5 | 8 | 20 / 6 |
| code | 50.7 | 51.6 | 52.0 | 128 | 160 / 96 |
| doc | 36.5 | 38.1 | 38.4 | 128 | 205 / 86 |

(`b7`/`s7` are the base/slice pair of the upstream-v2.13.0 sync; column A =
`predicted_n / predicted_ms × 1000`, the report convention. The 95/96 quiet row read
doc 128 / 3284.04 ms = **38.98 n/ms**; 103's slice row read 128 / 3208 = **39.9 n/ms**.
Same tree class, ±2 % run/context noise. Decode is flat across context since slice 88
fixed the `index_topk`/`index_candidates` serial rows.)

Reference: TensorFold solo spec-ON **94.8 tok/s** (`tasks/83`, `tasks/84`), on the same M5
Ultra/Metal 4 box. Gap: **~2.5×**.

### Profile findings (committed reports)

- **91c** — spec OFF 1-row decode step, ctx 2337: 1,430 calls, **18.72 ms** positive-row
  sum (6.83 ms signed); top: `mhc_mix` 5.58, `moe_gemm_ggml` 4.54, `attn_sparse_sink`
  4.43, `logits_gemm_ggml` 0.71, `mhc_post_collapse_rmsnorm` 0.66, `gemm_nt` 0.48,
  `index_candidates` 0.46, `index_topk` 0.45, `gemm_nt_ggml` 0.45 (562 calls).
- **91c** — spec ON **q=6 step**, ctx 2337: **1,593 calls, 54.70 ms** positive-row sum
  (41.69 signed). Top: `moe_gemm_ggml` **19.92 / 80**, `gemm_nt_ggml` **9.20 / 562**,
  `attn_sparse_sink` **6.97 / 43**, `embed_lookup_planes` host **6.84 / 2**,
  `logits_gemm_ggml` 2.88 / 2, `mhc_mix` 2.57 / 86, `moe_gemm_q` 1.97 / 6 (drafter),
  `row_topk` 1.28 / 1, `moe_scatter` 0.51 / 43, `mhc_post_collapse_rmsnorm` 0.46 / 78,
  `index_candidates` 0.48 / 1, `index_topk` 0.38 / 8, `gemm_nt` 0.25 / 67.
- **95** (after MoE-bf16 cleanup, row_topk 1024-thread, attn output fold, host embed fast
  loop) — positive-row total **53.22 ms / 1199 calls** (quiet-state profile 54.61 ms);
  `moe_gemm_ggml` 20.02 / 80, `gemm_nt_ggml` 8.05 / 562, `attn_sparse_sink` 5.75 / 40,
  `embed_lookup_planes` host 3.81 / 2, `logits_gemm_ggml` 2.88 / 2, `moe_gemm_q` 1.90 /
  6, `row_topk` 0.31 / 1.
- **96** (after host embed threading + 4-thread `row_prefetch`) — same families:
  `moe_gemm_ggml` 19.85 / 80, `gemm_nt_ggml` 7.86 / 562, `attn_sparse_sink` 5.71 / 43,
  `embed_lookup_planes` host **1.92 / 2** (3.03 → 1.92 ms via threads + madvise),
  `logits_gemm_ggml` 2.88 / 2, `moe_gemm_q` 1.98 / 6, `row_topk` 0.31 / 1,
  `mhc_post_collapse_rmsnorm` 0.44 / 78, `moe_scatter` 0.46 / 43, `index_candidates`
  0.47, `index_topk` 0.42 / 8, `gemm_nt_f32` 0.39 / 46, `stream_gate_add` 0.30 / 2.
- **Launch cost (`~/m96/lbench.mm`, 96 report)**: 1,000 tiny dispatches in one command
  buffer = **8.23 ms GPU (8.2 µs/launch; CPU encode 0.16 ms total)**; separate command
  buffers **15.3 µs/launch**; wait-each **134 µs**. The step is launch-count-bound, not
  CPU-encode-bound.
- **90/91**: verify step marginal q=1→q=6 ≈ **11.0 ms/row** (dense 3.3, MoE 3.1, attn
  1.3); the unexplained gap to wall was already attributed to `advance ACCEPT` stream-sync
  + ~1,593 launches, not a hidden op. 92 moved advance to host (+~0.5 tok/s class).
- **92b — 29×37 bimodal**: 8 quiet runs, every run `engine_steps_total=2` (decode 1 +
  ahead 1), draft 5/1, `predicted_n=3`; 7 runs **73.3–73.4 ms** (36.7 ms/step) vs 1 fast
  run **12.36 ms** (6.18 ms/step) → **~30.5 ms/step extra**, same step count. Root cause
  (tiny-context spec/hybrid scheduling) **still open**.
- **MoE decode GEMV iq2/iq3**: 95 hoisted-scale `gg_dot_iq2_fast` 0.343 vs 0.365 ms bench
  but 33/165888 bf16 outputs differed ≤6 ulp → draft acceptance/text drifted → reverted;
  iq3 typed same drift; 96 threadgroup-table `gg_moe_s4_tg` 0.310 vs 0.318 ms (iq2
  gate_up), `gg_moe_s6_tg` 0.316 vs 0.330 (iq3), slower on down K=2304 → ~0.2 ms/step,
  not worth a new kernel name; 81 lane-parallel MoE was occupancy-limited (33.1 vs
  12.0 ms).
- **Attention**: `attn_sparse_sink_mh4` (M≥8→M≥2) and output-pass fold (6.85→5.72 ms);
  mh2 slower, reverted; NAX `ds_nax` is gated **M≥64** (`r4d_ds41_attn_metal.mm`), so the
  decode band M=1..6 is thread-level FMA. 99 row bench at M=2337: mh4 26.30 vs nax 10.56
  (2.49×), M64 2.53×, M256 2.04× — no M≤6 tensor attention exists.
- **Dense/GEMV**: thread-level FMA for every row below M=64 (`tf-metal-kernel-notes.md`);
  TF's answer is `tfq6_dec_merged/1sg/split` (merged split-K, per-expert-count `cnt==1`
  lite path) and `mv_mma.metal` (simdgroup-MMA matvec, claims bit-equality); TF's
  `fused.metal`/`glue_tmp.metal` fuse the phase-1 glue launches keeping bits.
- **Exactness traps already paid for**: fast-math reassociation in dense/MoE drifts greedy
  text (92 `gg_warr2` fast 40.36 / 41.76 n/ms but content drift; exact paired variant
  35.69 and slower); `num-speculative-tokens: 7` refused (drafter `block_size 5`); 98
  lowered NAX MoE gate to T≥16 and decode verify (T=36) took the M=64 tile and regressed
  26.9 % (0.02723 vs 0.03724) — gate kept at `16*top_k`.
- **Serving config** (`deploy/mac/mac-daily.yaml`): `num-speculative-tokens: 5`,
  `spec-ngram: 0`, `draft-hybrid: on`; the core already has same-step adaptive depth
  (`core/sched/draft_depth.h`: `--draft-depth adaptive`, `--draft-depth-load`) — not set
  on the Mac daily. 86: DSpark 5/0/on dominates 29x37/17x23/Hello; haiku 6/80 acceptance
  is drafter-head quality, not a Mac loss (spec-off 16.9 vs spec-on 12.6 at 86).

## 2. Where the decode step's time goes

Doc verify step (ctx 2337, spec ON q=6), battery 96: **3284.04 ms / 44 steps = 74.6 ms
per emitted step**, 2.91 emitted tok/step (128 / 44; draft 205, accepted 86–88 = 42–43 %).
Code: 2445.8 ms / 32 steps = 76.4 ms/step, 4.0 emitted tok/step (accepted 96/160 = 60 %).

| bucket | ms/step | share | source |
|---|---:|---:|---|
| GPU kernel rows, positive-row sum | 53–55 | ~72 % | 91c/95/96 |
| — `moe_gemm_ggml` (80 calls, iq2/iq3 gate_up+down) | 19.9 | 27 % | 96 |
| — `gemm_nt_ggml` (562 calls, dense verify, exact-order `gg_mvb`/`gg_warr`) | 7.9–9.2 | 11–12 % | 96/91c |
| — `attn_sparse_sink` mh4 (43 calls, thread-level FMA, ctx 2337) | 5.6–7.0 | 8–9 % | 96/91c |
| — `logits_gemm_ggml` (2) + `moe_gemm_q` (6, DSpark, ~1.98) + `row_topk` (1) | 5.2 | 7 % | 96 |
| — `embed_lookup_planes` host (2, page-fault bound) | 1.9–6.8 | 3–9 % | 96/91c |
| — ~1,000 remaining tiny calls (rmsnorm 61, swiglu 86, mhc_post_collapse 78, fill 47, rope 52, kv_store 46, cast 12, index 9, scatter 43, …) | ~12–13 | ~17 % | 91c/95 |
| launch serialization: 1,593 launches × 8.2 µs (one command buffer) | ~13 | ~17 % | 96 lbench |
| sync / host advance / waits / un-attributed | ~7–8 | ~10 % | 90 (advance ACCEPT + dispatch gap) |
| **battery per step** | **74.6** | 100 % | 96 quiet row |

Notes and unknowns:

- The per-op profile measures kernel spans (`GPUEndTime`); the **8.2 µs/launch gaps are
  not inside any row**, so the positive sum and the launch floor add. 53 + 13 + ~8 ≈ 74.6.
- Profile accounting is noisy: negative-duration rows are timestamp artifacts (91c §e),
  profiled runs restore syncs, and the 95/96 tables differ ±0.3–0.5 ms per row run to
  run. Per-row numbers are ±1–2 ms.
- **Unknown**: no phase-wall breakdown (draft pass vs verify pass vs host advance) on the
  current tree; the 85 split (proposal 8.0 ms / verify 76 ms) predates the 90–96 row wins.
  `moe_gemm_q`/`row_topk` sit inside the same 1,593-call step dump as the verify rows, so
  treat the whole step as one 74.6 ms budget.
- **Unknown**: whether the 8.2 µs floor scales with real (non-empty) kernels or is
  additive with kernel time; no M≤6 row bench exists for Metal 4 `matmul2d` / simdgroup
  MMA GEMV, and no `mv_mma`-style matvec has been tried in Radiance.
- **Unknown**: 29×37 slow path (30.5 ms/step extra in 7/8 runs) — scheduling, not kernel.
- Row bench scripts are Mac-side scratch (`~/m96/lbench.mm`, `~/m96/mb.mm`,
  `~/m93/test_attn_nax.mm`, `~/m100/bench100.mm`); none are committed in-tree, so nothing
  is provable off-line beyond reading. `data/kbench_rows/` fixtures can only replay on a
  Mac build.

## 3. Ranked levers (baseline doc 38.1 tok/s, 74.6 ms/step, 2.91 tok/step)

| # | lever | expected gain | effort | risk | evidence |
|---|---|---|---:|---|---|
| 1 | **Decode GEMV on the tensor path (M=1..6)** — simdgroup-MMA / Metal 4 `matmul2d` bf16×bf16→fp32 for `moe_gemm_ggml` (20 ms), then `gemm_nt_ggml` (8), `logits` (2.9), `moe_gemm_q` (2). TF does exactly this (`tfq6_dec_merged/1sg/split` per-count, `mv_mma` bit-equality claim). | **+6–10 tok/s** (32.8 ms → 16–22 ms @1.5–2×) | L | High: drift (95/92 fast-math/text traps); needs its own Metal module (97: touching `ggml.metal` drifted other kernels; separate `MTLLibrary` fixed it); new kernel names + kbench fixture | 95/96 row shares; `tf-metal-kernel-notes.md`; 97 bit-exact i8 precedent; 81 occupancy lesson |
| 2 | **Launch-count cut: glue fusion / batch families** — 1,593 calls, ~425 are glue (norm/rope/kv/fill/swiglu/scatter), 562 are `gemm_nt_ggml` at ~14 µs each. TF's `fused.metal` fuses phase-1 glue keeping bits; 91b's `gg_g8` removed 280 launches exact. Cut 500–800 launches → −4 to −7 ms; batch/fuse tail kernels too → −5 to −8 ms total. | **+3–4.5 tok/s** (74.6 → 67–70 ms) | M | Low–med: exactness of fused glue (bit order), new kernel name needs kbench row + ratchet fixture; farms must not break 98's M-gates | 96 lbench 8.2 µs/launch; 91c/95 tail counts; 91b `gg_g8`; TF `fused.metal`/`glue_tmp.metal` |
| 3 | **Spec acceptance / depth** — doc 2.9 tok/step (88/205 accepted = 43 %); haiku 1.44 tok/step (6/80). +0.5 tok/step is ×1.17 on every prompt with no kernel change. Levers: enable/A-B the existing adaptive depth (`--draft-depth adaptive`, `--draft-depth-load on`, already in `core/sched/draft_depth.h`, not in daily yaml); `spec-ngram` (currently 0) / hybrid; spec-off fallback for low-acceptance rows (haiku 16.9 spec-off vs 18.5 spec-on). | **+5–8 tok/s** doc at +0.5–0.7 tok/step; haiku ≥ spec-off | M | Med: any schedule change re-baselines contents (drift); haiku acceptance is model-bound (86) | 92/92c draft counts; 86 spec sweep; 90 per-position acceptance 0.85/0.65/0.64/0.71/0.80 |
| 4 | **Attention decode small-M** — NAX `ds_nax` is M≥64; decode M=1..6 is FMA mh4 at 5.7 ms. A tensor-path small-M attention (or folding into #1's module) saves ~2–3 ms. | **+1.5 tok/s** (or subsumed by #1) | M | Med: drift; NAX fixture rec91c_attn/re91c_attn_m3 exist; 95 mh2 slower precedent | 96 attn row; 99 row bench (NAX 2.49× at M=2337, none at M≤6) |
| 5 | **29×37 slow-path / bimodal schedule** — 30.5 ms/step extra in 7/8 quiet runs, root cause open; fast run shows 12.36 ms. Fixes 29x37 (27.5 → ~150+ tok/s) only. | row-only, up to ~5× on 29x37 | S–M | Low if probe-only; unknown root cause | 92b 8-run table; 92/92c |
| 6 | **Host embed / misc** — `embed_lookup_planes` 1.92 ms (2 calls); MoE tg-table 0.2 ms; dense pair/slower, mh2 slower, q=7 refused (closed doors). | +1 tok/s | S | Low | 96/95 |

**Ceiling check.** Doing #1 at 1.5× on all dense/MoE/logits rows (−13 ms) + #2 (−6 ms)
gives ~55.6 ms/step; with #3 at 3.5 tok/step that is ~63 tok/s. 94.8 needs ~30 ms/step
at today's 2.9 tok/step, or ~40 ms/step at 3.8 tok/step. No single lever reaches 94.8:
it is TF's combination of fused glue + per-expert-count/tensor decode GEMV (and, on the
doc row, higher drafted/accepted width). The ladder order below is by cost-to-first-real-
gain, not by size; #1 is where the 94.8 parity ultimately comes from.

## 4. Slice drafts

### Slice A (recommended first) — `decode-launches`: launch audit + glue fusion

Scope, smallest complete: (a) add a host launch counter/phase-wall probe on the decode
path (`core/device/metal.cpp` `rad_metal_dispatch`) to confirm the per-step call count and
the draft/verify/host-advance split the reports can only infer; (b) fuse/batch the cheapest
repeating glue families without changing arithmetic: extend the 91b `gg_g8` batch pattern to
same-shape `gemm_nt_ggml` call groups (562 calls) and fuse per-layer glue pairs where the
order is trivial (norm+rope / kv_store+fill / swiglu+scatter), targeting −500–800 launches.
Files: `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm`,
`libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`,
`libr4d/r4d_ds41_moe.metal`, `core/device/metal.cpp`; new kernel names → `data/kbench_rows/`
fixture + ratchet + manifest.
Bench: row/launch bench first (recreate `lbench.mm`-style count under the new dispatch),
then kbench `rows_ggml` 22/22, `rec78` 40/40, `rec91c_attn` 144/144, `rec91c_attn_m3`
56/56, then quiet six-row battery (expect −4 to −8 ms/step → **41–43 tok/s** doc).
Gate risk: **low**; no drift expected (fusion must preserve per-lane order), fixture rows
needed for any new kernel name.

### Slice B — `decode-gemv-mma`: MoE/dense decode GEMV on simdgroup MMA / `matmul2d`

Scope: bench-first prototype for the M=1..6 band: `matmul2d(32,128,32)` bf16×bf16→fp32
(Path A in `tf-metal-kernel-notes.md`) or `simdgroup_matrix` matvec on iq2/iq3 gate_up
and down shapes against `gg_moe_bf16`; require bit-identical (or pinned deterministic
re-baseline) output, then dispatch gated to the decode band only (never let it catch the
T=36 verify / T=78 prefill tiles — 98's 26.9 % decode regression). Separate Metal module
`libr4d/r4d_ds41_ggml_dec.metal` (97 precedent) added to `CMakeLists.txt`; if MoE wins,
extend to `gemm_nt_ggml`/`logits_gemm_ggml` dense rows.
Files: new `libr4d/r4d_ds41_ggml_dec.metal`, `libr4d/r4d_ds41_ggml_metal.mm`,
`CMakeLists.txt`, `data/kbench_rows/rec*_dec.rkb` + ratchets, report.
Bench: row bench (iq2/iq3 gate_up/down, M=1,2,4,6; ms + bitdiff) before any serve;
kbench `rows_ggml` 22/22 + new fixture; quiet battery (expect MoE −8 to −12 ms → **+5–8
tok/s**).
Gate risk: **high** on drift and new-module build; kbench fixture mandatory.

### Slice C — `decode-spec-acceptance`: depth/ngram A-B + 29×37 probe

Scope: no kernel code. (a) A/B the existing adaptive depth knobs
(`core/sched/draft_depth.h`, `core/engine_draft.cpp`, `deploy/mac/mac-daily.yaml`:
`--draft-depth`, `--draft-depth-load`, `spec-ngram`, hybrid) on the six-row battery and
per-row draft counts; add a spec-off fallback for low-acceptance rows if it wins on haiku.
(b) Probe the 29×37 30.5 ms/step extra with phase/step timers in
`core/sched/scheduler.cpp`/`core/engine.cpp` and state the root cause (or file it).
Files: `deploy/mac/mac-daily.yaml`, `core/sched/draft_depth.h`, `core/engine_draft.cpp`,
`core/sched/scheduler.cpp`, `core/engine.cpp`.
Bench: six-row battery, target +0.5 tok/step doc (**~44–46 tok/s**), haiku ≥ spec-off 16.9.
Gate risk: **low** if config-only; schedule changes re-baseline contents (expected drift);
adaptive depth must not slow the doc row's 44-step schedule.

### Slice D (only if #1/#2 leave attention > ~4 ms) — `decode-attn-smallM`

Scope: row-bench a small-M tensor attention using the existing `ds_nax` machinery
(`libr4d/r4d_ds41_attn.metal`, unchanged M≥64 gate) or fold attention into slice B's
GEMV module; dispatch only M≤8 with a kbench row.
Files: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`,
`data/kbench_rows/` (`rec91c_attn*` replay).
Bench: M=1..6 attention row bench vs mh4, then `rec91c_attn*` 1238/1238 class + battery
(expect −2 to −3 ms → **+1.5 tok/s**).
Gate risk: med (drift + new kernel name/fixture).
