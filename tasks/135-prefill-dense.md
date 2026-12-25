# 135 — prefill dense: `gemm_nt_ggml` (≈580 ms, ~18 % of the 22k chunk) + `gemm_nt_f32` (≈200 ms)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `cb8bdc93` (133 merged) · **Branch:** `night/135-prefill-dense`

## What

Post-128 the 22k prefill chunk is ~2.9 s: `moe_gemm_ggml` ~880 (134 attacks), `attn_sparse_sink`
~600 (128), **`gemm_nt_ggml` ~584 ms (≈18 %)**, `gemm_nt_f32` ~200 ms (6 %), `mhc_mix` ~120,
`gemm_nt` ~107, rope ~61, index ~57. 126 made the dense W4A8 band (int8 activations) — re-profile
at the current tip to see which dense path the 22k chunk still spends 584 ms in (which
quant/geometry band, kernel symbol) before choosing the lever.

**Goal: ≥20 % off `gemm_nt_ggml` on the 22k chunk (or `gemm_nt_f32` if the probe says it is the
cheaper win) and ≥4 % on the chunk; exactness held; report.**

## How

1. Re-profile at the current tip (22k chunk, family table) and probe the `gemm_nt_ggml` /
   `gemm_nt_f32` rows: which kernels (symbol names), which shapes (M=256 rows? N/K), share of time.
2. Land ONE lever on the largest band (tile shape / staging / int8 path extension to the band
   still on bf16 / f32 cast path), ≥20 % on that family.
3. Quiet `:8020` engine A/B at 22k (family table), kbench exactness (rows_ggml, rec78,
   rec91c_attn, rec97, rec113, rec116), report `docs/reports/135-prefill-dense.md` + Result +
   MEMORY, gate PASS, push branch, no merge. Env rollback knob.

## Constraints

- Mac `:8000` daily (pid 29421) LIVE — Bakon's traffic may be active; never kill it; `:8020`
  only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** 134 owns the Mac now; poll for `/home/don/.hermes/cache/scratch/mac_free_134`
  (60 s) before any Mac ssh/build/bench; do host-side reading/coding first. When fully done
  (server killed) `touch /home/don/.hermes/cache/scratch/mac_free_135`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/135-prefill-dense`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/135-prefill-dense`.
