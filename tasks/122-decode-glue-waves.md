# 122 — decode glue folds + projection waves

**Status:** ready
**Size:** S–M · **Base:** `mac/metal` @ `cafdb79e` · **Branch:** `night/122-decode-glue-waves`
**Deadline: report + push by 19:30 CST.**

## What

`docs/plans/decode-halving.md` §4 #4 / §5 draft 5 (TF `fused.metal` / `fold.metal`):
- hc post into the next prenorm (= `fold.prenormPost`);
- `f.normq`;
- `f.kv`;
- join+hc post (already in 120's `down_reduce_combpost` — coordinate, don't duplicate);
- `x3ProjWaveBatch`: same-shape independent projections in ONE dispatch (wq_a+wkv+comp, wo_a's G groups, …).
**Bit-exact**, no battery re-pin. Estimate **−6 to −8 ms/step**.

## How

1. Read the plan (§1, §4 #4, §5 draft 5), `docs/reports/112-decode-stepbench.md` (the launch/glue profile: 78 `mhc_post_collapse_rmsnorm`, 86 swiglu, 43+43 scatter/gather, …), `docs/reports/119-dense-decode-chains.md`, `docs/reports/120-moe-decode-fuse.md` (if landed — 120 is the MoE fuse; don't re-do its joins).
2. Row bench first, then integrate the folds + the wave batch (new kernels or fused dispatch helpers in `libr4d/r4d_ds41_*` + `arch/deepseek41/deepseek41.cpp`); require bit-identical outputs (bit-exact claim in the plan).
3. kbench; paired battery on `:8020`; gate PASS; report `docs/reports/122-decode-glue-waves.md` + Result + MEMORY; push fork `night/122-decode-glue-waves`; **no merge**.

## Acceptance

- Row bench: folds win (or record + drop); bit-exact (diff 0) or explain; paired battery (doc, code): no regression + measured gain; kbench pass counts; no prefill regression; gate PASS; report + Result.

## Constraints

- **Mac is serialised: wait for `/home/don/.hermes/cache/scratch/mac_free_121` (poll 60 s) before any ssh/build/bench**; 120 then 121 own the Mac until their reports; do host-side code work first. When done: `touch /home/don/.hermes/cache/scratch/mac_free_122`.
- ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE** (Radiance Metal, `cafdb79e`, pid 83545) — leave it alone; TF parked; AMD `:8010` untouched; `deploy/mac/mac-daily.yaml` keep `api-key-env` commented.
- Repo root `/home/don/llms/models/research/radiance-mac` (worktree `.worktrees/night/122-decode-glue-waves`).
- Commit as you go. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/122-decode-glue-waves`; Harbor denies `-f` — delete remote branch then push `-u` if non-ff.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` (ccache `__FILE__` quirk: rebuild text/quant/recipe test objs with `CCACHE_DISABLE=1`).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
