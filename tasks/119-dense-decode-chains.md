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

## Result

Landed TF's 32-chain + 5-step-`simd_shuffle_xor`-tree order in `gg_warr_row`
(`libr4d/r4d_ds41_ggml.metal`, M=2..6 bf16/f32; `gg_g8_m*` shares the body): lane l accumulates the four 8-value group sums of its 32-value weight units U = l, l+32, ... in `gg_dot`'s
(unit, group) order, then a 5-step xor tree; no smem, no barrier, 3 KiB/threadgroup freed.
Also moved the `129280x5120` logits head from 112's column kernel onto this order (1.15x there)
and deleted the now-dead `gg_col_m*_f32` kernels; `32768x1280` engram_kv keeps 112's bf16
column kernel (1.38x faster than the chain, exact `gg_dot` order). Row bench M=6
(`~/m119/bench119`, 5x200, `~/m119/rowbench.txt`): 1024x4096 g8 1.19-1.22x, 5120x8192
q6/q5 1.60x/1.71x, 5120x2304 1.32x/1.50x, 4608x5120 1.58x/1.75x, 1280x5120 1.54x/1.50x,
512x5120 1.32x/1.41x, 25600x6144 1.46x, logits f32 1.15x vs col = **-5.65 ms/step** predicted
(19.93->14.28 ms over 524 calls); M=2..5 1.59-2.04x. Bitdiff 0-49/7680-153600 outputs, 1-15
bf16 ulp, rel_l2 <=1.3e-6; f32 logits rel_l2 4.7e-7 -> deterministic re-baseline. A literal
per-element `k mod 32` chain variant benched slower (1.16x q6, 0.82x q8, 0.48x g8, 0.30x iq2)
and was dropped. kbench: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn
144/144, rec97_nax_i8 4/4 (same floors). Paired quiet battery (`~/m119/warm` b1/s1, b2/s2;
`:8020` killed; `:8000` daily untouched and idle vq=0): **-4.9 to -5.4 ms/step (-7.0 to
-7.4 %)** on all six rows; 4 contents identical, `code`/`doc` re-pinned (`c2f6cbc4`,
`45578d2c`) and deterministic, which moves DSpark acceptance (code steps 30->36) so raw tok/s
is doc 43.02->44.06 (+2.4 %), code 61.62->55.49 (-10.0 %); prefill parity (doc 2495.8 vs
2500.7 ms). Gate **`f7937bea1948b8c4` PASS** on `09d96a0f` (code gate `9bff9912196b26ad` PASS on `e026e198`); report `docs/reports/119-dense-decode-chains.md`;
branch `night/119-dense-decode-chains`; no merge.
