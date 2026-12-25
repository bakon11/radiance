# 134 — prefill MoE round 3: the hot-expert kernel (`moe_gemm_ggml` is still ~880 ms, the #1 prefill family)

**Status:** done · **Size:** L · **Base:** `mac/metal` @ `cb8bdc93` (133 merged) · **Branch:** `night/134-prefill-moe-hot`

## Result

Landed `gg_nax_moe_dev_iq2_hot` / `_iq3_hot` (`libr4d/r4d_ds41_ggml_i8.metal` +190,
`r4d_ds41_ggml_metal.mm` +12, rollback `RADIANCE_MOE_HOT=0`): the only difference from m2 is the
`rem > 96` branch — `gg_nax_moe_dev_hot_tile` runs 8 warps × two `execution_simdgroup` 32×32×32
tiles (rows 0..63 then 64..127) on one m2 weight-staging pass (`gg_w_tile_s7_2u`), so hot experts
stage 128 rows/pass instead of the m2 pair's 96; ≤96-row experts keep the m2 palette unchanged.
Bit-identical to m2 (row-bench diff 0/N on gate/down iq2/iq3). Row bench on the MOHIST-derived
`real` dist (T=36 871, 347 experts): gate_up iq2 18.34→**17.91 ms (1.024×)**, hot band `band7`
(59 experts, 24 527 rows) 11.24→**10.83 (1.038×)**, down iq2 8.97→8.85 (1.013×), gate iq3
20.28→19.37 (1.047×), down iq3 9.78→9.58 (1.020×). Engine A/B (`:8020`, profile-ops, doc then
22k, `:8000` untouched): 3×6144-token chunk moe **902.4/895.0/893.9 → 889.1/870.2/872.1 ms,
mean 897.1→877.1 (−2.2 %, −20 ms)**; iq2 gate_up 15.56→15.13 ms/call, down 7.43→7.34, iq3 gate
11.72→11.54, iq3 down 5.69→5.56; tail chunk 799.1→776.6. **Goal ≥20 % family / ≥5 % chunk NOT
met** (−2.2 % / ~−0.6 %): apply is ~60 % of the kernel at the 128-reg 8-warp ceiling and staging
pass count only saves ~2 %. Rejected probes (all bench134): warp-512 16-warp 0.937–0.97× mixed
(64 regs), 512t m2-style 0.83×, strips 8/12/16 0.97–0.98×, hot walker 0.986×, dual dispatch
0.79×, int-sum 0.91× and float-sum 0.92× (sum[] spills; +30 219 diffs), staging prefetch =,
same-weight test says staging is not DRAM-bound, MMA micro shows op.run cost ∝ warps not outputs
(N=16 strips double MMA instructions). Kbench identical floors to 127–131 (rows_ggml 22/22
1.824e-6, rec78 40/40, rec91c_m3 56/56, rec91c_attn 144/144, rec74 29/30 + index 10/10
pre-existing mhc_mix, rec93b 16/16 7.390e-3, rec97 4/4, rec113 8/8, rec116 8/8; prefill fixtures
identical with `RADIANCE_MOE_HOT=0`). Report `docs/reports/134-prefill-moe-hot.md`; code gate
`cfb5afa390b61126` PASS (working tree), final gate `c4c9eed4d893d256` PASS on `5466e2de`; fork
`night/134-prefill-moe-hot`; no merge.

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
