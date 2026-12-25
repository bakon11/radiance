# 134 — prefill MoE round 3: the hot-expert kernel (`moe_gemm_ggml` is still ~880 ms, the #1 prefill family)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `cb8bdc93` (133 merged) · **Branch:** `night/134-prefill-moe-hot`

## What

131 (`docs/reports/131-prefill-moe2.md`) merged BM64+BM16/32 tiles (`gg_nax_moe_dev_iq2_m2/iq3_m2`):
moe 961.0 → 878.6 ms (−8.6 %), `prompt_ms` 12.81 → 12.49 s, short of its ≥25 % target because
**the Pareto routing puts 67 % of rows in hot experts (~400–500 rows each)** and the merged tile
gains only on the 65–96-expert band (32/384 experts); 128-row pair64 spills ×0.53–0.68.
131 names the next lever: a **hot-expert kernel that stages a 128-K weight block once for many
row chunks** (or the warp-512 kernel with N=16 strips: 1.39× pure-hot, 1.01–1.15× mixed).

**Goal: ≥20 % off the `moe_gemm_ggml` family on the real 22k chunk (routing ~Pareto: 67 % rows in
hot experts), i.e. ~880 → ≤700 ms, and ≥5 % on the chunk; exactness held (the i8 path is already
lossy, compare vs the current m2 kernel bit-exact or record content determinism).**

## How

1. Re-profile/row-bench on the true skew: take the 22k chunk's real expert histogram (131 probed
   it) and bench `gg_nax_moe_dev_iq2_m2` at the hot band (≥65 rows/expert, 44 experts >160 rows)
   and the cold bands.
2. Land ONE hot-expert path (own tile: weight block staged once, loop over row chunks; or
   warp-512 N=16 strips) gated to the hot band only — the cold/tail bands keep the m2 kernel.
3. Quiet `:8020` engine A/B at 22k (family table), kbench exactness (rec78, rec91c_attn,
   rec97, rec113, rec116, rows_ggml), report `docs/reports/134-prefill-moe-hot.md` + Result +
   MEMORY, gate PASS, push branch, no merge. Env rollback knob for the new path.

## Constraints

- Mac `:8000` daily (pid 29421, merged 131/132/133 build) LIVE — Bakon's traffic may be active;
  never kill it; `:8020` only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** you own the Mac now (133 done, `mac_free_133` touched). 135 is queued behind
  you: when completely done (server killed) `touch /home/don/.hermes/cache/scratch/mac_free_134`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/134-prefill-moe-hot`. Gate
  command and traps (ccache `__FILE__`, stale `build/bin/radiance`): see
  `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/134-prefill-moe-hot`.
