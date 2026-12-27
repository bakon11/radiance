# 135 — prefill dense: `gemm_nt_ggml` (≈580 ms, ~18 % of the 22k chunk) + `gemm_nt_f32` (≈200 ms)

**Status:** done · **Size:** L · **Base:** `mac/metal` @ `cb8bdc93` (133 merged) · **Branch:** `night/135-prefill-dense`

## Result

Landed the 128-K block W4A8 dense path (`libr4d/r4d_ds41_ggml.metal` `gg_unpack_i8_128_q5/q6/q8`,
`r4d_ds41_ggml_i8.metal` `gg_quant_x_i8_128` + `gg_nax_dense_i8_q128`, `r4d_ds41_ggml_metal.mm`
pipes + dispatch): per-128 x/w scales and one K=128 int8 `matmul2d` per block, so the scale apply
runs once per 128 K instead of four times (probe: apply was ~70–75 % of the slice-126 gemm; `vhoist`
bit-exact was only 1.05–1.19×; `sum128` only −20.8 % predicted). Row bench M=6144 chain old→new:
5120×8192 q6 5.406→3.199 (1.69×), 25600×6144 engram 20.389→13.080 (1.56×), 4608×5120 q6
2.809→1.813 (1.55×), 1024×4096 q6 0.587→0.406 (1.45×), 32768×1280 q6 3.901→2.833 (1.38×), q8
1.40–1.51×; rel_l2 vs old half 7.49e-3 (slice-126 6.30e-3), nonfinite 0. Quiet `:8020` profile A/B
(`RADIANCE_DENSE_K128=0/1`, pair a0/b1; `:8000` untouched, max requests_running 0): `gemm_nt_ggml`
590.8→**388.1 ms (−34.3 %)**, chunk 2807.3→2605.8 (**−7.2 %**; pair c0/d1 594.0→391.1, chunk 2/3
−7.0/−6.8 %), 22k `prompt_ms` 12444.0→11621.5 (**−6.61 %**), doc 1929.6→1811.6 (−6.11 %); second
pair dense rows 594.0→391.1. Unprofiled spec-OFF 22k `prompt_ms` 12182.0→11391.2 (−6.49 %), doc and
22k 16-token continuations byte-identical (`60676ab8`/`17b28504`); spec ON doc identical, 22k
per-boot as 132. Kbench floors same as 131 (rows_ggml 22/22, rec78 40/40, rec91c 56/56+144/144,
rec74 29/30 + index 10/10, rec93b 16/16, rec97 4/4, rec113 8/8, rec116 8/8); no fixture hits dense
W4A8 (N=200). Rollback `RADIANCE_DENSE_K128=0` (old per-32 kernels kept); `RADIANCE_DENSE_I8=0`
still off. Report `docs/reports/135-prefill-dense.md`; gate PASS; fork `night/135-prefill-dense`;
no merge.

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
