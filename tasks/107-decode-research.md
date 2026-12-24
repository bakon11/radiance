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
