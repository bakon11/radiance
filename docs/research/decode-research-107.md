# 107 — Metal decode refresher (2026-12-23, host-only, web)

Fresh check since 98–103 for an M5 Ultra / Metal 4 box (no Mac, no gate). Feeds `docs/plans/decode-parity.md` levers: **A** launch fusion, **B** decode-gemv-mma, **C** spec/depth; batch invariance is 104's open item (6-row verify ≠ plain decode).

## Top 5 stealable ideas

1. **MLX 0.32.5 multi-row quantized matvec on the matrix units (3–16 rows)** — <https://github.com/ml-explore/mlx/releases/tag/v0.32.5> (`qmv_mma` #4787, `qmv_nax` #4712, staged split-K `affine_qmm_t_nax` #4682, `sdpa_split` mid-row verify #4723). One weight pass for all rows, MMA/NAX per row; M5 Max nvfp4 batch-8 1.66×, batch-16 2.00×; M2 Pro batch-8 2.89×; DFlash verify 1.7×; batch 1 unchanged. `quantized.cpp` switches 4-bit affine `qmv_nax` at **M≥4**, other paths at M≥6. Gain: the slice-B target (+6–10 tok/s) — and says the win lives at **M=4–6 verify**, not M=1. Feeds **B** (+C verify width).

2. **omlx `decode_nax.py`: NAX `matmul2d` 16×32×16, MAX_ROWS=16, shape-only K split** — <https://github.com/jundot/omlx/blob/b4f405ca/omlx/patches/deepseek_v41/decode_nax.py>, <https://github.com/jundot/omlx/pull/6775>. Up to 16 rows per tile, one weight pass per call (9–16-row verify previously split into two column tiles); #6775 routes 4–16-row layers to `nax_rows`: **+5.6% at M=4, +12–22% at M=8–16**. Exactness rule to copy: “K split S depends on the matrix shape and GPU, never on NB” → identical bits at NB=1 and inside any verify batch. Gain: slice B kernel spec + invariance by construction. Feeds **B** / 104. (Warning: omlx #6865 — verify bit-exactness broke when 4–16 rows hit `nax_rows` without `exact_rows` armed; keep the exact path gated.)

3. **TensorFold 1.4.9 #11198: row-count-independent verify (fixes drafted-vs-plain drift)** — <https://github.com/ashhart/TensorFold/pull/11198>. NAX CSA2 split count fixed across rows 1..16 (4 SWA / 8 compressed, `max_row_splits` 128); 1-row FP8 GEMV scales weights per element inside each 32-element FMA chain and reduces tiles through the same binary pair-tree as multi-row; multi-token TFQ6 dots accumulate `pk.x` then `pk.y` matching m1. Gain: no direct tok/s, but removes 104's blocker — slice B can take the tensor verify band without re-baselining content. Feeds **B** / 104.

4. **TensorFold 1.4.9 #11441: 0-ULP glue fold (`rot_combine` + `hc_post`)** — <https://github.com/ashhart/TensorFold/pull/11441>. One dispatch, one barrier and one intermediate re-read removed per MoE layer per decode round: **−40 to −61 dispatches and barriers/token**, 0-ULP, 352,000/352,000 exact host words (`fp contract(off)` plus planted controls). Gain: only 0.33–0.5 ms/step at 8.2 µs/launch (~+0.2 tok/s), but the pattern and host-exact test transfer to Radiance `mhc_post_collapse_rmsnorm` (0.44 ms, 78 calls), norm+rope, swiglu+scatter. Feeds **A**.

5. **OptiQ speculative-decoding measurements: n-gram draft wins, adaptive depth loses on Metal** — <https://mlx-optiq.com/docs/speculative>. `--ngram-draft 16`: 31.1→50.5 tok/s (**1.62×** coding-agent turns), 33.8→37.6 (1.11×) chat on an M4; draft length gated per step from recent acceptance and verify cost. On MTP: depth 2–4 never beat depth 1 because Metal verify scales ~linearly with K; HF's adaptive-depth heuristic lost **4–17%**. Gain: Radiance daily has `spec-ngram: 0` → A/B `spec-ngram 16` (code row 51.6 tok/s could gain most), and test fixed q before enabling `--draft-depth adaptive`. Feeds **C**.

## Also seen (lower rank / cautions)

- **BaseRT 0.6.2** (22 Dec, <https://github.com/basecompute/baseRT/releases>): M5 Ultra gets its own tuning; Qwen3.8-27B 4-bit decode **58.6 vs 57.2 tok/s (+2.4%)**, output can differ because “the faster kernel rounds differently”. BaseRT's M5 paper (<https://arxiv.org/html/2607.19438>) keeps decode on its SIMD kernels (tensor units only for prefill; M=1 decode is bandwidth-bound) — expect flat M=1 in slice B and take the win on the multi-row verify band.
- **mlxcel block-vs-chain exactness probe** (<https://github.com/lablup/mlxcel/issues/1186>): MLX's `qmv`→`qmv_wide` flip at M≥2 on gen 15+ (M3/M4/M5) changes K reduction order and diverges; batch limit is 10/12/up to 32 by chip. They propose a memoized runtime probe per (model, width) failing closed to plain decode — cheaper than trusting a static gate. MLX PR #4279 (closed, not merged) shows the canonical-row fallback costs 10–25% at M=2–8.
- **MoE spec paper** (<https://arxiv.org/html/2610.34440v1>): deduplicating experts beats per-slot only from 5–8 tokens/pass or never on Metal/MLX/llama.cpp (per-slot kernel has higher effective bandwidth). Don't assume dedup/merge wins in the verify band.
- **omlx #6545** (<https://github.com/jundot/omlx/pull/6545>): `NAX_DECODE_ROWS = 32` for Qwen4/Trellis in a chained forward (prefill wins above 32 rows; rows ≤32 stay decode). 98 saw T=36 take the M=64 tile and regress 26.9% — keep Radiance's `16*top_k` gate unless the threshold-32 case is re-benched.

## Radiance release notes after v2.13.0

None as of 2026-12-23 23:35 CST: Codeberg tags and the changelog list v2.13.0 (23 Dec, ABI 53) as latest.
