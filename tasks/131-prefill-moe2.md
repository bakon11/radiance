# 131 — prefill MoE round 2: `gg_nax_moe_dev_iq2/iq3` (997 ms, ~32 % of the 22k chunk)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `55b168b4` (129 merged) · **Branch:** `night/131-prefill-moe2`

## What

After 126/127/128 the 22k prefill chunk is ~2.9 s; the top family is **`moe_gemm_ggml`**
(997 ms, ~32 %; 127 made it i8 activation: `gg_quant_moesort_i8` → `gg_nax_moe_dev_iq2/iq3` in
`libr4d/r4d_ds41_ggml_i8.metal`, `RADIANCE_MOE_QXQ=0` rollback). The remaining families:
`attn_sparse_sink` ~600 (128), `gemm_nt_ggml` ~584 (126 dense W4A8), `gemm_nt_f32` ~200.

**Goal: cut `moe_gemm_ggml` prefill by ≥25 % on the 22k chunk family (≥8 % chunk), exactness
held (i8 path is already lossy vs bf16 — compare new vs current i8 kernel bit-exact or record the
new content determinism), then the report.**

## How

1. Re-profile / row-bench `gg_nax_moe_dev_iq2/iq3` at the chunk shape (tokens 5550, top_k 6,
   ne 384 ≈ 87 rows/expert; 127's `~/m127/bench127f.mm` is the row bench to reuse) and probe where
   its time goes (MMA vs weight read vs staging vs sort/quant).
2. Land ONE lever on the kernel (tile shape / K staging / weight layout / occupancy — your pick
   from the probe), ≥25 % on the bench shape.
3. Quiet `:8020` engine A/B at 22k (family table), kbench exactness (rec78 40/40, rec91c_attn,
   rec97, rec113, rec116, rows_ggml), report `docs/reports/131-prefill-moe2.md` + Result +
   MEMORY, gate PASS, push branch, no merge. Keep the old path behind an env knob if a new kernel
   is added.

## Constraints

- Mac `:8000` daily (pid 95237) LIVE but idle — never kill it; `:8020` only; kill your server
  after; no broad `pkill -f radiance`.
- **The Mac is leased.** Another slice (130) is running on it now, and 132 is queued behind you:
  before any Mac ssh work, wait for the flag file `/home/don/.hermes/cache/scratch/mac_free_130`
  to exist (poll 60 s; it appears when 130 is done). Do host-side reading/coding first. When you
  are completely done (server killed), `touch /home/don/.hermes/cache/scratch/mac_free_131`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/131-prefill-moe2`. Gate
  command and traps (ccache `__FILE__`, stale `build/bin/radiance`) in
  `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/131-prefill-moe2`.
