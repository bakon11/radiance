# 131 — prefill MoE round 2: `gg_nax_moe_dev_iq2/iq3` (997 ms, ~32 % of the 22k chunk)

**Status:** done — bar missed: −8.6 % family / −2.6 % chunk · **Size:** L · **Base:** `mac/metal` @ `55b168b4` (129 merged) · **Branch:** `night/131-prefill-moe2`

## Result

Landed `gg_nax_moe_dev_iq2_m2` / `_iq3_m2` (`libr4d/r4d_ds41_ggml_i8.metal` +281,
`r4d_ds41_ggml_metal.mm` +15, rollback `RADIANCE_MOE_M2=0`): head BM64 + tail BM1 (16/32)
share one weight staging pass per 128-K block, >96-row experts loop `pair32` chunks (96
rows/pass), every tile (8/16/32/64 and pair) uses the parity-folded `kSign7P` s7 decode,
slice-FMA `acc += cg*(wv*xs)` apply and 8-byte bf16×4 stores. Row bench 127 shape (gate_up iq2,
5550 tok × 6 / 384): dev **17.62 → 14.14 ms (1.246×**, total incl quant 18.21→14.73, −19.2 %),
bitdiff 26 937/153 446 400 = 0.0176 % ≤1 bf16 ULP, 0 non-finite. Real 22k chunk is 6144 tokens
(T=36 864) with **Pareto routing** (MOHIST: 43 zero / 81 ≤8 / 29 9–16 / 48 17–32 / 52 33–64 /
32 65–96 / 44 97–160 / 55 >160, 67 % rows in 55 hot experts ~402–500 rows; the 127 bench LCG
is degenerate 65–108) — realistic-skew bench base 18.43 → m2 17.09 ms (1.078×) matches the
engine. Engine A/B same binary (`:8020`, profile-ops, doc then 22k, `:8000` untouched): 4 big
chunk moe **1005.8/971.9/980.4/885.7 → 918.6/898.8/894.1/802.9 ms, mean 961.0→878.6 (−8.6 %)**;
gate_up −7.4/−9.1 %, down −8.9/−9.3 %, iq3 −9.3/−9.9 %; chunk pos-sum −2.6 %/chunk,
prompt_ms 12 813.9→12 493.5 (−2.5 %), doc 2002.9→1931.6 (−3.6 %), tail flat. **Goal ≥25 %
family / ≥8 % chunk missed** (only 32/384 experts hit the 65–96 merge band; >96-row pair64
spills registers, 0.53–0.68×; 210/384 small experts get only the s7/vec delta). Rejected probes:
BM96 1.09×, 16-sg 512-thread MMA 0.78×, warp-level 512-thread 1.01–1.15× mixed (1.39× pure
hot), 256 KB combo table 0.89× (const cache), prefetch =, isum/sum-apply slower/spill.
Kbench floors identical to 127/128/129 (rows_ggml 22/22 1.824e-6, rec78 40/40, rec91c_m3 56/56,
rec91c_attn 144/144, rec74 29/30 + index 10/10 pre-existing mhc_mix, rec93b 16/16 7.390e-3,
rec97 4/4, rec113 8/8, rec116 8/8; same with M2=0). Report
`docs/reports/131-prefill-moe2.md`; code gate `19c5ac9ca75cb590` PASS (working tree), final gate
**`b555fdd2195acb34` PASS** on `c39f081e`; fork `night/131-prefill-moe2`; no merge.

Review fix `night/131-fix` (`131-fix`): the Status line above now states the missed bar; real
22k spec-OFF engine content hashes recorded on 131's tree (`RADIANCE_MOE_M2=1` md5 `17b28504`
len 98 vs `M2=0` md5 `8968a114` len 78, each same-arm repeatable 2/2; the flip is the known
≤1-ULP association-drift greedy re-baseline) and on current `mac/metal` `4176c766` (default
knobs: 137 `q128` masks M2, both arms `8968a114` len 78; `Q128=0 HOT=0` isolates 131's knob,
both arms `17b28504` len 98); report §6.1/§7. Fix gate **`1e91c697ab150d21` PASS** on the
working tree (docs-only); fork `night/131-fix`; no merge.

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
