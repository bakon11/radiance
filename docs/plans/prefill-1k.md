# Prefill ≥ 1000 — plan (2026-12-23, from 96/97 measurements + research)

Goal: doc-2337 prefill from **589.62** (96 quiet) to **≥ 1000** tok/s on the M5 Ultra (TF on the same Mac: 981).
**State after 98 (2026-12-23):** gates lowered → parity (i8 ≈ half at 36.5 rows/expert; NAX tail slower than 95's scalar). Best quiet row `t1`: 594.06 / 0.04010 / 0.05235; doc text re-baselined to 393 / `1ac81e4f`. After-98 profile: moe 1036, gemm_nt 894, attn 697, other ~1009 (table 0 3636 ms).

Gap 1.6–1.7×. Measured quiet prefill profile (94 report, 3725 ms total, doc 2337):

| family | ms | share | slice |
|---|---:|---:|---|
| `moe_gemm_ggml` | 1129.3 | 30 % | **98** (this branch) |
| `attn_sparse_sink` | 862.7 | 23 % | 99 |
| `gemm_nt_ggml` | 836.3 | 22 % | 100 |
| other (all rows) | 896.9 | 24 % | 101 if still short |

## 98 — MoE doc band: i8 NAX at 36.5 rows/expert + NAX for the 16/17-token tails

- 97 landed `gg_nax_moe_i8` (int8×int8 NAX, bitdiff 0 vs pinned recipe) but its gate `T >= 64*ne`
  keeps the doc main chunk (36.5 rows/expert) on the half kernel; the kernel bench there is parity
  (−2.1 % gate_up, −1.1 % down) — so the gate alone is ~1 %.
- **The lever is the tails**: the scheduler splits 2337 = 2304 + 16 + 17. The two tail chunks
  (T=96/102 after top-k, `T < 24*ne = 9216`) run `gg_xf_convert` + `gg_moe_f_bf16` (scalar float) and
  cost **~25 % of MoE profile time** (6–7 ms per gate_up call vs 3.9 ms for nax at T=102).
  omlx #6485 shows the same pattern on M5 (lower the NAX threshold to 16 → 1.27–1.62× short prefill).
- Change: (a) gate the half NAX kernel at `T >= 16` (was `T >= 24*ne`) so the tail chunks take
  `gg_nax_moe`; (b) gate i8 at `T >= 16*ne` (was `64*ne`) so the main chunk takes `gg_nax_moe_i8`.
  Both gates let the doc text drift (i8 recipe is lossy; half-rounded weights vs float scalar) —
  accept and record the new six hashes.
- Expected: ~25 % of MoE off the scalar path + ~2 % i8 → **~8–10 %** whole prefill (589 → ~640).

## 99 — attention prefill: NAX sparse sink

- 93 tried NAX attention and changed doc text → reverted. With text drift now accepted (98 already
  re-baselines), re-attempt the NAX `attn_sparse_sink` path (862.7 ms, 23 %).
- Reference: m5int8-mlx / BaseRT: attention prefill on the M5 tensor path (mpp matmul2d).

## 100 — dense prefill: int8 activations (W4A8) on `gemm_nt_ggml`

- 836.3 ms (22 %). arXiv 2611.00486 (M5): int8×int8 `matmul2d` = 2× fp16 rate; **unpack each
  layer's weights once per call into an int8 buffer**, then a plain int8 matmul2d (in-loop unpack is
  0.39–0.48× fp16). W4A8 is 1.37–1.90× faster than MXFP4 quantized_matmul at 512–4096 tokens.
- omlx 0.7.4: INT8-activation prefill for MXFP4/MXFP8 builds (#5058).

## 101 — remaining levers (only if still short)

- omlx #5031: bounded buffer pool through the layer loop = 43–48 % faster prefill on M5 Ultra
  (check whether Radiance's Metal executor allocates per layer — `core/device/metal.cpp` m_alloc).
- `other` family (896.9 ms, 24 %) — profile after 98–100 to see what is left.
- mlx sorted NAX MoE narrow tiles BM=32/BN=64: 1.17–1.46× sorted MoE prefill.
