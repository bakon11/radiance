# 121 — decode attention on simdgroup MMA (`csa2_attn_dec` + `csa2_sgmm`)

**Status:** done
**Size:** M–L · **Base:** `mac/metal` @ `cafdb79e` · **Branch:** `night/121-attn-decode-sgmm`
**Deadline: report + push by 19:00 CST.**

## What

`docs/plans/decode-halving.md` §4 #3 / §5 draft 4. Ours is `attn_sparse_sink` (`libr4d/r4d_ds41_attn.metal`): thread FMA, 5.6–7.0 ms/step (43 calls, 9 % of the 74.6 budget).
TF's two shapes: **`csa2_attn_dec`** — 1 simdgroup per head, SWA-only, no threadgroup memory or barrier; **`csa2_sgmm`** — 4-sg 128-thread, `simdgroup_matrix<float,8,8>` QK^T and PV over window+512 selected, split-K parts + one merge. Needs a new rec fixture (rec91c_attn* replays only M≥64).
Estimate **−4 ms/step** (re-baseline).

## How

1. Read the plan (§1, §2 attn row, §4 #3, §5 draft 4), `docs/reports/117-attn-longctx.md` (attention is flat in ctx — do not touch the indexer), the attn kernels + `r4d_ds41_attn_metal.mm` wiring.
2. Row bench first at decode M on the 117 harness fixtures; then implement for the decode band, leave prefill/tiled intact; kbench; paired battery on `:8020`; gate PASS; report `docs/reports/121-attn-decode-sgmm.md` + Result + MEMORY; push fork `night/121-attn-decode-sgmm`; **no merge**.

## Acceptance

- Row bench: new kernel wins (or record + drop); paired battery (doc, code) on `:8020` vs base: no regression + measured gain; hashes recorded; kbench fixtures pass (quote counts); no prefill regression; gate PASS on final tip; report + Result.

## Constraints

- **Mac is serialised: wait for `/home/don/.hermes/cache/scratch/mac_free_120` (poll 60 s) before any ssh/build/bench** — 120 owns the Mac until its report; do host-side code work first. When done: `touch /home/don/.hermes/cache/scratch/mac_free_121`.
- ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE** (Radiance Metal, `cafdb79e`, pid 83545) — leave it alone; TF parked; AMD `:8010` untouched; `deploy/mac/mac-daily.yaml` keep `api-key-env` commented.
- Repo root `/home/don/llms/models/research/radiance-mac` (worktree `.worktrees/night/121-attn-decode-sgmm`).
- Commit as you go. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/121-attn-decode-sgmm`; Harbor denies `-f` — delete remote branch then push `-u` if non-ff.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` (ccache `__FILE__` quirk: rebuild text/quant/recipe test objs with `CCACHE_DISABLE=1`).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.

**Result:** TF's decode attention landed as `ds_attn_dec_sgmm` (4-simdgroup 128-thread, 8x8 bf16 QK^T + f32 PV `simdgroup_matrix`, window+selected block-table gather, split-K f32 `(m, l, 512)` parts + `ds_attn_dec_sgmm_merge`) selected for the Metal decode band (`M < 64`, `H % 8 == 0`, added `AttnA.splits` ABI append, scratch hook `r4d_rad_ds41_attn_sparse_sink_scratch` / `attn_dec_parts_max`); split policy 4 while `M*(H/8) < 192` else 2, empty-scratch fallback one split; prefill (M >= 64) untouched. TF's `csa2_attn_dec` (swa, 1 sg/head) was implemented and benched, then dropped (record + drop): 3.1-3.8x slower than the sgmm kernel+merge total at M <= 32 (0.099-0.173 ms vs 0.032-0.053 ms window-only); it is not in the metal. Row bench (M5U, H=64 win128 topk512 ctx 2337): ratio1 lf8 at the split the selector picks (s4 while M*(H/8)<192, s2 above): M=1 0.1580 -> 0.0928 ms (1.70x), M=6 0.1824 -> 0.0910 (2.00x), M=16 0.3369 -> 0.1292 (2.61x), M=32 s2 0.5435 -> 0.2616 (2.08x; s4 0.2371 unselected), M=40 s2 0.6389 -> 0.2909 (2.20x); ratio2 M=1/6/16 1.36x/1.72x/2.28x, M=32 s2 0.5309 -> 0.2993 (1.77x); window-only at the selected split, paired kernel+merge total: M=1 0.0375 (old path is the single `ds_attn_sparse_sink_768`, bench121_final.log) -> 0.0316 (s4, 1.19x), M=6 0.0468 (mh4) -> 0.0320 (s4, 1.46x), M=32 0.0981 (mh4) -> 0.0529 (s2, 1.85x); the paired total is measured back-to-back in one encoder (not the kern+merge columns summed). Two levers found: `simdgroup_matrix` C arrays stay in thread-local memory (two `alloca [16 x ...]`, only 2 matrix ops in the IR) so the 16-way loops are flattened to named variables (0.497 -> 0.284 ms s1 at M=6, 3.4x before split-K); and a shared `sh.any` skip flag raced across warps (M=16..40 cases 2-9e-2 rel_l2) so every block now runs with absent keys masked in the softmax. New decode fixture `data/kbench_rows/rec121_attn_dec.rkb` (+ `.md`, coverage ratchets): **8 checked, 8 passed, worst rel_l2 5.306e-05** on the final-code Mac build (build of `9658a9b8`, post-rebase, swa deleted; pre-rebase run 5.311e-05); main five / idx / 93b / 97 / 113 / 116 re-run there too (libref answers re-recorded on the Mac: host-recorded rerecord failed libref's exact check at 2.062e-06); main five fixtures 276 checked / 275 passed (pre-existing rec74 mhc_mix hc=8 exact, 1.055e-08), rec74 --op index 10/10, rec93b_prefill 16/16, rec97 4/4, rec113 8/8, rec116 8/8. Paired battery on `:8020` (3 pairs, `:8000` daily untouched, paired-not-quiet vq=1, b2 contended): doc decode 3115 -> 2877 ms (-7.6 %; 41.1 -> 44.5 tok/s, +8.3 %) with per-step 77.9 -> 66.9 ms/step (-14.1 %) on 40 vs 43 steps (draft 88/200 vs 85/210), small rows same 2 steps each: 29x37 -10.8 %, 17x23 -9.5 %, hello -7.7 % ms (+8.4..+11.0 % tok/s), code 31 vs 33 steps (draft 97/150 vs 95/165) per-step 69.5 -> 65.8 ms (-5.3 %) but wall +2.2 % with the content variant swapped (093ad835 -> c2f6cbc4, 117's base text), prefill parity (no prefill regression); slice deterministic 3/3 boots, 3/6 contents byte-identical to base, haiku/code/doc differ deterministically (non-bit-exact, rel_l2 4.05e-05) with haiku predicted_n 23 -> 21 (draft_n_accepted 6 -> 5, draft_n 80 -> 75). Gate `a9226a991d65bb00` PASS on `f3a28881` (first `4a3b3d04e58512fd` on `3ac1c0b8` pre-race-fix); final tip gate quoted in the report; fork `night/121-attn-decode-sgmm` pushed; no merge.
