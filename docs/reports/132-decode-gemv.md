# 132 — decode GEMV on the tensor path (simdgroup MMA)

**Result:** landed one decode-band tensor-path win: `gg_mmawk8_q8_bf16` in
`libr4d/r4d_ds41_ggml_dec.metal`, dispatched from `gg_gemm_m` for q8_0 `gemm_nt_ggml` at **M=6**
(the decode verify band; never prefill M≥64, never T=36 verify / T=78 prefill — those are MoE rows
and M≥64 dense takes the NAX tile before this gate). Row bench (repo kernels, min of 11 rounds,
`~/m132/bench132f`): **5120×2304 q8_0 M=6 0.0310 → 0.0232 ms (1.34×)**, 4608×5120 q8_0 M=6
0.0505 → 0.0410 ms (1.23×); at M=4 the same shape is 0.0228 → 0.0232 (0.98×) and at M=1
0.0216 → 0.0213 (1.01×, bit-exact 0/5120). Not bit-exact at M≥4: 5/30720 outputs differ ≤8 ulp
(rel_l2 1.25e-6) at 5120×2304 M=6, 1/27648 (maxd 1) at 4608×5120 — deterministic re-baseline (the
fp32 unit sum is an 8×8×8 MMA tree then one fma with the block scale, instead of per-group
thread sums with the scale folded into each weight). Quiet `:8020` 22k A/B (p22k, max_tokens 32,
spec ON and OFF, env `RADIANCE_GG_MMA_Q8` 0/1): spec OFF 41.74 → 41.77 ms/step (flat, M=1 not
gated); spec ON 56.29 → 53.86 ms/step first pair, matched-content pair (md5 `2cd4c76a`, drafts
47/21 both) **55.8 → 52.8 ms/step (−5.4 %)**, but the daily `draft-depth-lawless: 3` verifies 3
drafts = **M=4**, which the M=6 gate does not change, and the q8 5120×2304 M=6 row is ≤0.3 ms/step
of the total: the ON step reads flat within the ±3–5 % run-to-run/content drift (spec-ON content
itself varies per boot: `da8609e7`/`aa9b8aec`/`2cd4c76a`). Rollback knob `RADIANCE_GG_MMA_Q8=0`.
kbench task-listed fixtures all pass (rows_ggml 22/22, rec78 40/40, rec91c_attn 144/144,
rec91c_attn_m3 56/56, rec97 4/4, rec113 8/8, rec116 8/8; rec74 29/30 with the pre-existing
`mhc_mix hc=8` exact fail). Code gate **`55e5aa462a4241b2` PASS** on `a273dc3c`; report commit gate
run after this file (see summary); no merge.

## What landed

- `libr4d/r4d_ds41_ggml_dec.metal` — `gg_mmawq8_stage` + `gg_mmawk8_q8_bf16` (inside
  `#if __METAL_VERSION__ >= 310`). One 32-lane warp handles 8 output columns (`tg * 8`), 8 warps
  per threadgroup split K. Lane roles: `(r = lane & 7, ul = lane >> 3)` — 8 output rows × 4 units
  per step; each lane loads **one** q8_0 block (1× weight read), stages its 32 exact int8 codes as
  bfloat in threadgroup `sw[8][8*136]` (paired `bfloat2` stores, SW=136 gives a conflict-free
  `simdgroup_load`), and stages the block's fp32 scale once (`ss[8][32]`). Then for each of the
  4 staged units × 4 8-value groups the warp runs `simdgroup_load` + 4× `simdgroup_multiply_accumulate`
  (8×8×8 bf16×bf16→f32, all four groups accumulated into one `dot` because q8_0 has **one scale per
  32-value unit**), then one `fma(dot, d, acc)`. Split-K partials in `red[8*64]` reduce in warp 0;
  output is bf16 (no logits arm; logits is f32).
- `libr4d/r4d_ds41_ggml_metal.mm` — `g_pipe_mma_q8` created with `make_pipe_dec` (missing kernel is
  non-fatal: the pipe is not in `g_init_ok`), and a gate in `gg_gemm_m` after the 112 col-kernel
  check, before the `gg_warr` M=2..6 band: `M == 6 && ty == 0 && !logits && N % 8 == 0 &&
  K % 32 == 0 && K <= 8192`. `RADIANCE_GG_MMA_Q8=0` rolls back to `gg_warr_m6_bf16`.

## Row bench (`~/m132/bench132f`, Mac, repo `ggml.metal` + `dec.metal`, 11 rounds; min/median)

| shape | M | old kernel | old ms | new ms | speedup | bitdiff |
|---|---:|---|---:|---:|---:|---|
| 5120×2304 q8_0 | 1 | `gg_mv16_512_bf16` | 0.0216 | 0.0213 | **1.01×** | 0/5120 |
| 5120×2304 q8_0 | 4 | `gg_warr_m4_bf16` | 0.0228 | 0.0232 | **0.98×** | 2/20480 maxd 8 |
| 5120×2304 q8_0 | 6 | `gg_warr_m6_bf16` | 0.0310 | 0.0232 | **1.34×** | 5/30720 maxd 8, rel_l2 1.25e-6 |
| 4608×5120 q8_0 | 1 | `gg_mv12_640_bf16` | 0.0332 | 0.0369 | 0.90× | 0/4608 |
| 4608×5120 q8_0 | 4 | `gg_warr_m4_bf16` | 0.0371 | 0.0405 | 0.92× | 1/18432 maxd 1 |
| 4608×5120 q8_0 | 6 | `gg_warr_m6_bf16` | 0.0505 | 0.0410 | **1.23×** | 1/27648 maxd 1 |

M=1 is bit-exact; M=4/6 deterministic re-baseline. The new kernel is ~M-independent (0.021–0.024 ms
for 5120×2304) while the old `gg_warr_m<M>` grows with M's FMA/x-load rows; that is why M=6 wins and
M=4 (old's 4-row kernel is already tight) is 2 % either side. At 4608×5120 the 1.23× M=6 gain
comes from the same mechanism (old M=6 0.0505, new 0.0410). Only shapes the gate admits are
q8_0 `gemm_nt_ggml` calls; no new op name, no fixture.

## Tensor-path graveyard (all measured on the Mac, same bench)

- **q6_K / q5_K int-code dense** (`gg_mmatk4`/`gg_mmawk4` transposed, int-code + per-group fp32
  scale, unit-lane smem): correct (10/30720, 0.3–0.9e-6 rel_l2) but 0.6–1.0× across M=1/4/6 on
  5120×8192/4608×5120/32768×1280. Decode+smem staging costs more than `gg_warr`'s M×FMA at M≤4;
  best was 1.16× at 32768×1280 M=6. `simdgroup_matrix` persistent-accumulator variants
  (`gg_mma8*`, 121's array trap) were 0.4–0.6× and often miscompiled; only float2-carried
  accumulators were reliable.
- **MoE gated iq2/iq3 tensor** (`moe132.metal`): transposed direct MMA 0.39–0.48× (constant-table
  divergence + 4× raw loads), unit-lane smem MMA 0.44–0.48× vs `gg_dec_moe_gated_iq2` 0.210 ms
  at T=24/ne=384 (score 0.458 ms); the existing `gg_dec_moe_iq2_bf16` matmul2d 8×128×32 is 0.34×
  and `gg_nax_moe_iq2_bf16` 0.29× at T=24 (both M=8/64 padding dominate at cnt 1–2). MoE remains
  the slot kernel's game at decode.
- **Dense NAX** (`gg_nax_dense_q6_bf16`, 64×128×32 bf16): 0.45 ms at 5120×8192 M=4 (7.6× slower)
  — the tile's M=64 row staging and 40-TG grid do not fit decode.

## Exactness / re-baseline

- Repo row bench: M=1 diff 0/5120; M=4 2/20480 maxd 8 of a bf16 word (rel_l2 1.5e-6); M=6
  5/30720 maxd 8 (rel_l2 1.25e-6); 4608×5120 M=6 1/27648 maxd 1.
- Deterministic: every run of the kernel returns the same words; the diff is only the fp32 sum
  order (8-value MMA tree + one unit-scale fma vs per-group thread sums with `d*sbyte` folded in
  each product). Compatible with 116's deterministic re-baseline precedent; any content re-pin
  would follow a text/moe A/B on a path that actually raises draft depth to 5.
- Engine content: spec OFF `aa9b8aec` on both arms (32 tokens, 31 steps, 41.74 vs 41.77 ms/step).
  Spec ON content moves per boot (`da8609e7` len 160, `aa9b8aec` len 164, `2cd4c76a`) even with the
  same arm and binary: adaptive draft depth changes verify M and the dense kernels are M-order
  dependent; the matched ON pair (`2cd4c76a`, 47/21 drafts) read 55.8 → 52.8 ms/step.

## Engine A/B (`~/m132/probe132.sh`, quiet `:8020`, daily config, p22k, max_tokens 32)

| arm | env | step ms | tok/step | draft/accepted | content |
|---|---|---:|---:|---|---|
| on base | 0 | 56.29 | 1.82 | 51/14 | `da8609e7` |
| on slice | 1 | 53.86 | 2.29 | 42/18 | `aa9b8aec` |
| on base2 | 0 | 55.8 | 2.4 | 47/21 | `2cd4c76a` |
| on slice2 | 1 | 52.8 | 2.4 | 47/21 | `2cd4c76a` |
| off base | 0 | 41.74 | 1.00 | 0/0 | `aa9b8aec` |
| off slice | 1 | 41.77 | 1.00 | 0/0 | `aa9b8aec` |

`:8000` daily untouched; `:8020` killed after every arm (qwatch `max_requests_running` 0, samples
135–162, steps 6/6). Notes: p22k spec ON at lawless 3 proposes 3 drafts/step → verify **M=4**;
the q8 5120×2304 M=6 gate therefore does not fire on those steps (expected gain if it did:
40 calls × 0.0078 ms = 0.31 ms/step = 0.55 %, below the ±3–5 % serve noise). Spec OFF is M=1 and
flat. The ON step delta is content/noise, not a kernel claim; this slice's row-bench win is a
depth-5 verify-step win (M=6) and future `num-speculative-tokens` 5 / non-lawless rows.

## kbench (`build/bin/rad-kbench --all-rows`, final code)

- `~/m93b/rows_ggml.rkb` **22/22** (worst 1.824e-06)
- `~/m93b/rec78.rkb` **40/40** (4.418e-05)
- `~/m93b/rec91c_attn.rkb` **144/144** (4.236e-04)
- `~/m93b/rec91c_attn_m3.rkb` **56/56** (1.635e-04)
- `~/m93b/rec74.rkb` 29/30 (pre-existing `mhc_mix hc=8` exact fail, 1.055e-08; not in task list)
- `data/kbench_rows/rec97_nax_i8.rkb` **4/4** (7.390e-03)
- `data/kbench_rows/rec113_dec256.rkb` **8/8** (1.652e-05)
- `data/kbench_rows/rec116_slots.rkb` **8/8** (7.785e-05)
- plus `rec121_attn_dec.rkb` 8/8 (5.311e-05), `rec122_glue.rkb` 64/64 (6.821e-04),
  `rec93b_prefill.rkb` 16/16 (7.390e-03). No new fixture: kernel name is internal to the
  `gemm_nt_ggml` op row.

## Gate

- Code gate **`55e5aa462a4241b2` PASS** on `a273dc3c` (build-host 29.3 s, build-mac 5.0 s,
  smoke-mac 0.4 s; first run failed the known ccache `__FILE__` text/quant/recipe tests → 3
  objects rebuilt with `CCACHE_DISABLE=1 ./build.sh --no-hip -b build-host`). After the gate the
  Mac `build/bin/radiance` mtime was stale (14:36) → `rm -f build/bin/radiance && make -C build -j8
  radiance` relinked it at 14:38; the decoded.metal `.inc` and mm `.o` were 14:38; engine A/B and
  row bench ran on that binary.
- Report commit gate: see summary / MEMORY.

## Files

- `libr4d/r4d_ds41_ggml_dec.metal` — `gg_mmawq8_stage`, `gg_mmawk8_q8_bf16`
- `libr4d/r4d_ds41_ggml_metal.mm` — `g_pipe_mma_q8`, `gg_gemm_m` M=6 q8_0 gate, rollback env
- `docs/reports/132-decode-gemv.md`, `tasks/132-decode-gemv.md`, `MEMORY.md`

## Risks / notes

- **Gate reach:** `draft-depth-lawless: 3` (greedy rows, temperature 0) verifies 3 drafts → M=4,
  so the daily `22k` doc path does not execute the new kernel. M=6 fires on depth-5 verify steps
  (non-lawless/adaptive-5 rows, code-like prompts, future `--draft-depth-lawless 5`). If M=4
  coverage is wanted, the kernel at M=4 is 0.98× and would be a slight regression on 5120×2304
  q8_0 — leave the gate at M=6 rather than take that.
- **Re-baseline:** 5/30720 bf16 outputs ≤8 ulp at the one winning row; deterministic, no
  non-finite; a text re-pin is only needed if depth-5 verification is enabled and drifts.
- **MoE/dense q6/q5 tensor paths still lose** at M=1..6 on this box (numbers above); the old
  `gg_warr`/slot FMA kernels are near-issue-bound already at M=4. The next decode lever is
  per-expert-count MoE specialization (TF `tfq6_dec_merged`), not simdgroup MMA.
- MSL include `<metal_simdgroup_matrix>` is inside `#if __METAL_VERSION__ >= 310`; a pre-3.1
  fallback compile would compile the kernel out and the pipe is nil → `gg_warr` (safe).
