# 137 — prefill MoE round 4: attack the apply (≈60 % of the kernel), not the staging

**Status:** done · **Size:** L · **Base:** `mac/metal` @ `52dc5422` (135 merged) · **Branch:** `night/137-prefill-moe-apply`

## What

After 131 (m2 tiles, −8.6 %) and 134 (hot tile, bit-identical, −2.2 %), `moe_gemm_ggml` is still
~877 ms on the 22k chunk. 134's measured explanation (`docs/reports/134-prefill-moe-hot.md`):
the **apply is ~60 %** of the kernel (3 ops/output/32-K slice at the 8-warp 128-reg ceiling;
512 t = 64 regs spills), staging only ~20 % (true stage-only 3.76 of 18.6 ms; same-weight test
says it is ALU/latency, not DRAM). Its named next lever: **bf16/fp16 matmul with the scales folded
into the staged weights** (or a ≤64-reg 16-warp kernel) rather than more row chunking.

**Goal: ≥15 % off `moe_gemm_ggml` on the 22k chunk family, exactness held (bit-identical if
possible; lossy re-baseline recorded if not), report.** 131/134 precision context: the i8 path is
already lossy vs bf16 (127), 134's tile is bit-identical to m2; keep that bar where you can.

## How

1. Row-bench the current `gg_nax_moe_dev_*` kernels at the real skew (m134 bench or 127's
   `~/m127/bench127f.mm`), confirm the apply share.
2. Land ONE apply lever: e.g. fold the per-32 scales into a staged bf16/fp16 weight once per
   block and run the apply as bf16 MMA (or the ≤64-reg 16-warp kernel), gated to the band it
   wins; keep m2/hot for the rest.
3. Quiet `:8020` engine A/B at 22k (family table), kbench, report
   `docs/reports/137-prefill-moe-apply.md` + Result + MEMORY, gate PASS, push branch, no merge.
   Env rollback knob.

## Constraints

- Mac `:8000` daily (pid 48914) LIVE — never kill it; `:8020` only; kill your server after; no
  broad `pkill -f radiance`.
- **Mac lease:** 136 owns the Mac now; poll for `/home/don/.hermes/cache/scratch/mac_free_136`
  (60 s) before any Mac ssh/build/bench; do host-side reading/coding first. When fully done
  (server killed) `touch /home/don/.hermes/cache/scratch/mac_free_137`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/137-prefill-moe-apply`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/137-prefill-moe-apply`.

## Result

Landed the 128-K W4A8 apply lever (`gg_nax_moe_dev_iq2/iq3_q128`, rollback `RADIANCE_MOE_Q128=0`):
engine `:8020` A/B 22k `moe_gemm_ggml` 877.9 → 849.8 ms mean of three 6144-token chunks
(**−3.2 %**), row bench `real` gate iq2 17.86 → 17.30 ms (1.032×, 1.061× vs m2), gate iq3 1.017×,
down iq2 1.030×, down iq3 1.029×; lossy rel_l2 1.88e-2 / 1.48e-2, kbench passes (prefill worst
7.39e-3 → 1.886e-2 of the 3e-2 moe tolerance). **Goal ≥15 % missed** (−3.2 % family): full-use
micros show the 127/134 apply shares were DCE-inflated and the kernel is MMA-bound (int8
matmul2d ≈ 250 TOPS; half ≈ 130 TFLOPS so the fp16 fold is ×0.74; ≤64-reg 16-warp ×0.67–0.72).
Report `docs/reports/137-prefill-moe-apply.md`.
