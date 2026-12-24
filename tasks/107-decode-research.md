# 107 — decode refresher research (host-only, web)

**Status:** ready
**Size:** S · **Base:** `mac/metal` @ `098289d7` · **Branch:** `night/107-decode-research`
**Time-box:** 25 min. Host-only (web + repo reading), no Mac, no gate.

## What

Before the decode slices (see `docs/plans/decode-parity.md`) — a fresh online check for
shortcuts / updates since the last research round (slices 98–103 came from omlx #6485 NAX
threshold=16, omlx #5031 bounded buffer pool, m5int8-mlx / BaseRT tensor paths, TensorFold's
`tfq6_dec_merged/1sg/split` and `mv_mma.metal`).

## Goal

Search the web (web_search / web_extract) for the newest Metal LLM **decode** optimizations
relevant to an M5 Ultra / Metal 4 box, e.g.:

- MLX / omlx recent commits & issues on decode GEMV, Metal 4 `matmul2d`, simdgroup MMA
  matvec, kernel-launch fusion, `mv_mma`
- TensorFold changelog / commits if public (fused.metal, glue fusion, tfq6, verify bands)
- m5int8-mlx, BaseRT, any new M5 decode reports (Dec 2025 → now)
- speculative decoding acceptance / adaptive draft depth / ngram tricks
- anything on **verify-band batch invariance** (104's open item: a 6-row verify batch is not
  bit-identical to plain decode)

## Deliverable

`docs/research/decode-research-107.md` (25–60 lines): top 5 stealable ideas with link,
expected gain, and which slice they feed (B = decode-gemv-mma, C = spec/depth); plus any
Radiance release notes after v2.13.0. Commit + push fork `night/107-decode-research`;
Result into this task file. No gate (docs only), no merge.

## Result

Docs-only (no code, no Mac, no gate): `docs/research/decode-research-107.md` (26 lines)
committed and pushed on fork `night/107-decode-research` (base `mac/metal` @ `098289d7`).

- **Top 5** (link + gain + slice in the memo): (1) MLX 0.32.5 multi-row `qmv_mma`/`qmv_nax`
  for 3–16 rows (M5 Max nvfp4 b8 1.66×, b16 2.00×; DFlash verify 1.7×; M≥4 threshold) → B;
  (2) omlx `decode_nax.py` NAX `matmul2d` 16×32×16, MAX_ROWS=16, shape-only K split
  (`+5.6% M=4`, `+12–22% M=8–16`; bit-exact at NB=1 and in verify) → B/104; (3) TensorFold
  1.4.9 #11198 row-count-independent verify (split fixed, per-element scale + pair-tree,
  `pk.x` before `pk.y`) → B/104; (4) TF #11441 0-ULP glue fold (`-40..-61` dispatches and
  barriers/token) → A; (5) OptiQ spec: `--ngram-draft 16` 1.62× coding-agent turns, fixed
  depth 1 beats depth 2–4 and adaptive depth (-4..-17%) on Metal; daily `spec-ngram: 0` → C.
- **Cautions**: BaseRT 0.6.2 M5 Ultra tuning +2.4% decode but rounds differently and keeps
  M=1 decode off the tensor units; mlxcel #1186 runtime block-vs-chain probe (qmv→qmv_wide
  flip at M≥2 on gen 15+); MoE dedup only wins at 5–8 tokens/pass on Metal; omlx #6545
  threshold 32 vs 98's T=36 M=64-tile 26.9% regression — keep `16*top_k` gate.
- **Radiance releases after v2.13.0**: none as of 2026-12-23 23:35 CST (Codeberg tags /
  changelog still list v2.13.0, ABI 53, as latest).
- **Recommended action**: fold #11198 + `decode_nax` rules into slice B (shape-only K split,
  same FMA order for NB=1 and verify band); A/B `spec-ngram 16` with fixed depth in slice C.
