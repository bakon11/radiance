# 132 — decode GEMV on the tensor path (M=1..6): simdgroup MMA for MoE + dense decode

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `55b168b4` (129 merged) · **Branch:** `night/132-decode-gemv`

## What

The decode step at 22k spec ON (129 §2) is 55.4 ms profiled / 46.2 unprofiled and dominated by
GEMV rows: `moe_gemm_ggml_gated` 7.28 ms (0.182 × 40), `gemm_nt_ggml` 4.77 (0.029 × 162),
`moe_gemm_ggml` 3.67 (0.092 × 40), `logits_gemm_ggml` 1.69, `moe_gemm_q` 1.56 — ~19 ms of
kernel rows. `docs/plans/decode-parity.md` lever #1: **decode GEMV on the tensor path (M=1..6)**
— simdgroup-MMA / Metal 4 `matmul2d` bf16×bf16→fp32 (TF does exactly this; the plan's ceiling
check names it as where parity comes from). Decode attention 121 already went sgmm; this is the
GEMM side. 120's `gg_dec_moe_gated_iq2/iq3` (libr4d/r4d_ds41_ggml_dec.metal) is the MoE gate_up
slot GEMV (thread-level), the dense decode path is in `r4d_ds41_dense.metal` / `gg_mml*`.

**Goal: one ≥1.3× row-bench win on the M=1..6 band for ONE family (start with `moe_gemm_ggml_gated`
or `gemm_nt_ggml`), bit-exact or pinned deterministic re-baseline, dispatch gated strictly to the
decode band (never catch T=36 verify / T=78 prefill tiles — 98's 26.9 % decode regression), quiet
`:8020` engine A/B, report.**

## How

1. Read the plan §3 #1 and the existing decode GEMV kernels; row-bench the current kernel at the
   decode shapes first (M=1, 4, 6; gate_up N=4608 K=5120 iq2; dense N/K from `gemm_nt_ggml` call
   shapes) to get ms/call.
2. Prototype the tensor path (simdgroup MMA or `matmul2d`) for that one family; verify output
   bit-exact vs the current kernel (or record determinism if re-baselined), then dispatch gated on
   the M band only.
3. Quiet `:8020` engine A/B (22k step, spec ON and OFF), kbench (rows_ggml, rec78, rec91c_attn,
   rec91c_attn_m3, rec97, rec113, rec116, fixture rows for any new kernel name), report
   `docs/reports/132-decode-gemv.md` + Result + MEMORY, gate PASS, push branch, no merge. Env
   rollback knob for the new path.

## Constraints

- Mac `:8000` daily (pid 95237) LIVE but idle — never kill it; `:8020` only; kill your server
  after; no broad `pkill -f radiance`.
- **The Mac is leased.** 130 runs now, 131 queues behind it, you queue behind 131: poll for
  `/home/don/.hermes/cache/scratch/mac_free_131` (60 s) before any Mac ssh work; do host-side
  reading/coding first. When fully done (server killed), touch
  `/home/don/.hermes/cache/scratch/mac_free_132`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/132-decode-gemv`. Gate command
  and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/132-decode-gemv`.
