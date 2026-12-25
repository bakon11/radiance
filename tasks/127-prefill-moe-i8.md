# 127 — prefill, next lever after 126: MoE (33 %) or `attn_sparse_sink` (20 %)

**Status:** ready
**Size:** L · **Base:** `night/126-prefill-parity` @ `8758f7f5` (126 = dense W4A8) · **Branch:** `night/127-prefill-moe-i8`
**Deadline: report + push by 03:30 CST (review + merge must end by 07:00).**

## What

After 126 the 22k prefill chunk is (126 profile, `~/.hermes/cache/scratch/m126/prof126.log`): `moe_gemm_ggml` **1 359.7 ms (33.5 %)**, `gemm_nt_ggml` 1 151.8 (28.4 %, now −13.5 %), `attn_sparse_sink` **810.9 (20.0 %)**, `gemm_nt_f32` 203.2, `mhc_mix` 124.6, `gemm_nt` 100.6; doc dump: moe 889.3, planes 781.2, gemm_nt_ggml 653.0, attn 436.2. Target 5 000 tok/s (mlx-serve) needs both remaining big families materially faster.

## How

1. **Re-profile** the 22k chunk on top of 126 (a short read — do not redo the whole 126 profile).
2. **Pick ONE family and land the biggest lever (≥20 % on that family, ≥5 % on the 22k chunk):**
   - **MoE prefill**: check whether the prefill MoE path already goes through the W4A8 `gg_nax_moe_i8` kernel (`libr4d/r4d_ds41_ggml_i8.metal`, BM 16/32/64 narrow tiles from 106) or whether some shapes/types fall back to the old half-NAX / fine-grained path (iq2 vs iq3, gate_up vs down, N%128, K%128, T…). Close the gap: dispatch those shapes to i8, or improve the i8 tile (N=128 with 8 SG: is one tile per 128 columns optimal here? Split-K for down shapes N=5120 K=2304 with few rows per expert?).
   - **attn_sparse_sink prefill** (811 ms): does the long-context prefill attention go through a tensor/NAX sparse-sink path or a scalar/thread path? Check 99 (`prefill-attn-nax`) coverage at 22k/112k live widths; the indexer picks K slots per query — is the gather/sink pass reviewing `sink`/sliding window with a block tile?
   Any other family the fresh profile puts first is allowed.
3. Row bench first, then the 22k prefill row A/B (`RADIANCE_PROFILE_EVERY=1` family table), kbench exactness, `docs/reports/127-prefill-moe-i8.md` + Result + MEMORY, gate PASS, push `night/127-prefill-moe-i8`, no merge.

## Constraints

- **Mac is free now.** `ssh -i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE** (we may merge 121/125/126 and restart it under you — that is us, not a failure).
- Shared tree `~/ai/src/radiance-mac`: our merges may rsync+build main over it; re-run your gate after, and `make -C build clean` if a `_r4d_*` dlopen symbol is missing.
- Repo `/home/don/llms/models/research/radiance-mac`, worktree `.worktrees/night/127-prefill-moe-i8`.
- Commit as baKon <mike.ski83@gmail.com>. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/127-prefill-moe-i8` (delete remote branch first if non-ff).
- Gate: `cd "$PWD" && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD" --json`.
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
