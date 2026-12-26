# 143 — direct step-time bench of `mhc_mix` on the current decode tip

**Status:** done · **Size:** S · **Base:** `mac/metal` @ `e6b2547d` · **Branch:** `night/143-decode-mhc-stepbench`

The standing goal's last open item is "direct step-time bench of `mhc_mix` (172 launches)".
Slice 112 measured it in a scratch `.mm` (`bench112mhc`: 86 calls / 172 launches / 0.053 ms/call
/ 4.58 ms/step, 5.8 % of a 78.2 ms step) — but that was before 138/141 fused the mix/post/collapse
glue kernels, the scratch bench is gone, and nothing in the tree reruns it. Land the measurement
properly on the current tip.

## Do

1. Find what the `mhc_mix` family of ops actually issues on a decode step at this tip
   (`arch/deepseek41/deepseek41.cpp` `mhc_mix` / `mhc_post` / `mhc_collapse*` and the libr4d Metal
   rows: `mhc_mix_bf16` (`ds_mhc_mix_qf` from 138), `mhc_post_collapse_rmsnorm` /
   `mhc_post_collapse_rmsnorm_fold` (from 138-fix3), any split-K part+fin). Get the per-call
   launch count from the code and confirm it with `RADIANCE_LAUNCH_PROBE=1` on a real decode step
   if cheap (state where the number comes from).
2. Commit a rerunnable bench (template: `tools/bench141.mm` — compiles the repo `.metal` directly,
   no radiance build; put the new one in `tools/bench_mhc_step.mm` with its build/run command in
   the header) that times the real decode shapes: rows = decode verify width (M=6 / T=6), n=5120,
   hc=4, iterations 20 (the 112 shape), median over ≥5 rounds, warm buffers, one dispatch buffer.
   Report **ms/call, launches per call, calls per step, ms/step and % of the current quiet
   spec-ON step** (use the current tip's step ms from the 141 report: 50.4 ms spec-ON; say what
   you used). If the current tip's family is cheaper than 112's 4.58 ms, give the old vs new
   numbers and attribute the gap to the 138/141 folds by name.
3. Write `docs/reports/143-decode-mhc-stepbench.md` in the house format (Result first, method,
   table, what changed, skipped/risks) and add a line to `docs/plans/decode-halving.md` if it
   tracks the checklist. Task Result + `MEMORY.md` line as usual.
4. No kernel change expected — if the bench exposes a regression or a surprise (launch count
   higher than 172, or ms/step worse than 4.58), report it; do not fix kernels in this slice.

## Constraints

- Mac: `ssh -i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8000` daily runs from a SEPARATE
  copy `~/ai/src/radiance-mac-daily` — never kill it; don't touch that dir. Shared tree
  `~/ai/src/radiance-mac` is yours (no other slice holds the Mac). `:8020` only; kill your
  server after. Clean the shared build before the gate (`rm -rf ~/ai/src/radiance-mac/build`).
- Gate: `cd "$PWD" && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD" --json`
  (ccache `__FILE__` trap: `text_test`/`quant_test`/`recipe_test` → rm those 3 `.o`,
  `CCACHE_DISABLE=1 ./build.sh --no-hip -b build-host`, re-gate).
- Commit as `git -c user.name=baKon -c user.email=mike.ski83@gmail.com commit`; push
  `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/143-decode-mhc-stepbench`.
  Do NOT merge. `touch /home/don/.hermes/cache/scratch/mac_free_143` when done.
- Harness notes: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.

## Result

**Result:** landed the rerunnable `tools/bench_mhc_step.mm` (compiles repo
`r4d_ds41_attn.metal` + `r4d_ds41_dense.metal` directly; run command in header) and measured
`M=6, n=5120, hc=4, iters=20, hc_eps=1e-6`: **106 mhc ops / 106 launches / 5.87 ms/step
(11.64 % of 50.4 ms)**; mix-bearing calls **86 / 86 launches / 5.42 ms whole-call (10.76 %)** =
9 `ds_mhc_mix_qf` (0.0447 ms, 1 launch each) + 77 `ds_pcn_mix_qf` folds (0.0652 ms, 1 launch,
0.1090 ms old risk at M=6: +0.9 µs vs the old 0.0643 3-launch chain). Other 20: 4 plain pcn
0.0221, 8 cn 0.0331, 5 post 0.0124, 3 contract 0.0094, all 1 launch (0.44 ms/step). Old 112
86/172/0.0532/4.58 (5.8 % of 78.2); attributed pure-mix share 3.72 ms = −0.86 ms / −18.8 % vs
112, like-for-like old split rerun 4.42 → −0.70 ms / −15.8 %, attributed to 138
`ds_mhc_mix_qf` and `ds_pcn_mix_qf` / `mhc_post_collapse_rmsnorm_fold`; whole-call mix-bearing
flat (5.41→5.42) because fold includes pcn work and is 1.3 µs slower at M=6. 141 folds
(`ds_attn_dec_sgmm`, `gemm_nt_ggml_rope`, `gemm_nt_ggml_gated`) do not touch mHC; only the step
baseline moved 78.2→50.4 and total launches 1094→941 (probe at tip 808/11/122 = 941). Counts
from `~/m143/prof.log` steady-step delta + `RADIANCE_LAUNCH_PROBE=1`; bench diff 0 on all
compared outputs; no kernel/config change; no regression (whole mHC flat). Report `docs/reports/143-decode-mhc-stepbench.md`; gate **`a61b93c29d49a435` PASS** (host
202/202 after ccache trap rebuild, build-mac 150 s, smoke-mac ok); no merge.
