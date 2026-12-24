# 119 — dense decode chains: TF's 32-chain + 5-step-tree order

**Status:** ready
**Size:** M · **Base:** `mac/metal` @ `e971d31d` · **Branch:** `night/119-dense-decode-chains`
**Deadline: report + push by 18:00 CST.**

## What

112 step profile (T=6, doc 2337, spec 5): `gemm_nt_ggml` **23.02 ms / 562 calls / 282 launches (29.4 %)**, `logits_gemm_ggml` 3.09 / 2, `moe_gemm_q` 1.53 / 6 — the dense decode paths go through `gg_warr_*`.
`docs/plans/decode-halving.md` §4 #2 and §5 draft 3: replace `gg_warr_m*`'s serial tail (lanes 0..M-1 add 4×32 dependent sums per 32-unit chunk → 640 dependent adds per output row at K=5120, 6 of 32 lanes busy) with TensorFold's **32-chain + 5-step tree** order (§1.5; `mv_mma` reproduces it bit-for-bit). Estimate −6.5 ms/step.

## How

1. Read `docs/plans/decode-halving.md` (§1, §4 #2, §5 draft 3) and `docs/reports/112-decode-stepbench.md`. Read `gg_warr_*` in `libr4d/r4d_ds41_ggml.metal` + `libr4d/r4d_ds41_ggml_metal.mm` + the dispatch gate (`gg_gemm_m` / `gg_gemm_nt`): find every call path at M=1..6 and the shapes the verify profile's 562 calls hit (q/kv/compressor projections, wo_a/wo_b, shared expert, logits, …).
2. Implement the 32 independent chains over K-in-32-unit chunks + 5-step tree (TF order, f32). Prove equivalence vs current `gg_warr` on the same inputs (TF claims the order is bit-identical and launch-independent); also test an `mv_mma`-shape (16×16 `simdgroup_matrix<float,8,8>`, 32 chains) variant at M≥16 if it wins — pick by row bench.
3. Row bench before/after on the real shapes (name them), then paired battery on Mac `:8020` (doc + code, same window), kbench fixtures (`rows_ggml`, `rec78`, `rec91c_attn_m3`, `rec91c_attn`, `rec97`), gate PASS on the final commit.
4. Report `docs/reports/119-dense-decode-chains.md` + Result + `MEMORY.md`; push fork `night/119-dense-decode-chains`; **no merge**.

## Acceptance

- Row bench: the new order wins on the affected real shapes (or record the attempt and drop it); results bit-exact or a documented deterministic re-baseline with max ulp diff;
- no prefill / tensor-path regression; kbench fixtures pass (quote counts);
- paired battery (doc, code) on `:8020` vs base: no regression + the measured gain; hashes recorded;
- gate PASS on final tip; report + Result present.

## Constraints

- **Mac is yours** (no other slice runs; `mac_free_116/117/118` exist). ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`. `:8020` only — kill it after; **`:8000` daily is LIVE** (Radiance Metal on `e971d31d`, restarted 14:05) — leave it alone; TF parked; AMD `:8010` untouched.
- `deploy/mac/mac-daily.yaml`: keep `api-key-env` commented (no key atm).
- Repo root: `/home/don/llms/models/research/radiance-mac` (your worktree `.worktrees/night/119-dense-decode-chains`).
- Commit as you go (owner cuts happen). Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/119-dense-decode-chains`; Harbor denies `-f` — if non-ff, delete the remote branch first, then push `-u`.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` (ccache `__FILE__` quirk: rebuild text/quant/recipe test objs with `CCACHE_DISABLE=1`).
- Mac harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
