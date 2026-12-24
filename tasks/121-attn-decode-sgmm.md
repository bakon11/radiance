# 121 — decode attention on simdgroup MMA (`csa2_attn_dec` + `csa2_sgmm`)

**Status:** ready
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
