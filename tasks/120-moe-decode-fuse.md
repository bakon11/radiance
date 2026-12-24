# 120 — MoE decode fusions: `gu_reduce` + `down_reduce_combpost`

**Status:** ready
**Size:** M · **Base:** `mac/metal` @ `52049b15` (116 merged) · **Branch:** `night/120-moe-decode-fuse`
**Deadline: report + push by 18:00 CST.**

## What

After 116 the decode MoE runs the TF-style slot GEMV (`gg_dec_moe_slots_iq2/iq3` in `libr4d/r4d_ds41_ggml_dec.metal`). The 112 step profile still shows the unfused glue around it: 86 `swiglu_clamped`, 43 `moe_scatter` + 43 `moe_gather`, 78 `mhc_post_collapse_rmsnorm` and the eout round trip.
`docs/plans/decode-halving.md` §4 #1 "its two fusions" · §5 draft 2: TF's
- **`gu_reduce`** — split-K reduce + FWHT-128 × sv + clamped SwiGLU × route weight + bf16 round + down prep;
- **`down_reduce_combpost`** — reduce + 8-group top-k tree + shared-expert add + hc post.
Estimate **−3 to −5 ms/step**.

## How

1. Read `docs/plans/decode-halving.md` (§1 TF structuring, §4 #1/#4, §5 draft 2), `docs/reports/116-moe-decode-slots.md`, `docs/reports/112-decode-stepbench.md`. Read the current glue: `swiglu_clamped`, `moe_scatter/gather`, `mhc_post_collapse_rmsnorm`, the slot GEMV's partial buffer + `gg_dec_moe_slots_*` in `libr4d/r4d_ds41_ggml_dec.metal` / `r4d_ds41_ggml_metal.mm` / `r4d_ds41_ggml.inc`, plus wherever the decode path calls them (`arch/deepseek41/`…).
2. Implement the two fusions on the decode slot path, gated to the same sparse decode band as 116 (`T<=6*top_k && T<4*n_expert`); leave other paths (prefill, dense band) working as they are. TF's `fused.metal` claims the glue's bits — try bit-exact; if the order forces drift, state a deterministic re-baseline with max ulp diff.
3. Row bench first on the 116 harness (real T=36 / ne=384 shapes) then integrate; paired battery on `:8020`; kbench; gate PASS; report `docs/reports/120-moe-decode-fuse.md` + Result + `MEMORY.md`; push fork `night/120-moe-decode-fuse`; **no merge**.

## Acceptance

- Row bench: the fusions win (or record + drop); paired battery (doc, code) on `:8020` vs base: no regression + the measured gain; hashes/determinism recorded;
- kbench fixtures pass (quote counts); no prefill regression; gate PASS on the final tip; report + Result present.

## Constraints

- **Mac is yours** (`mac_free_119` exists; no other slice runs). ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`. `:8020` only, kill after; **`:8000` daily is LIVE** (Radiance Metal on `52049b15`, pid 42059) — leave it alone; TF parked; AMD `:8010` untouched.
- `deploy/mac/mac-daily.yaml`: keep `api-key-env` commented (no key atm).
- Repo root `/home/don/llms/models/research/radiance-mac` (your worktree `.worktrees/night/120-moe-decode-fuse`). Note 119-dense-decode-chains is pending review on `night/119-dense-decode-chains` (`gg_warr_row` / logits changes) — if mac/metal advances under you, rebase at the end.
- Commit as you go (cuts happen). Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/120-moe-decode-fuse`; Harbor denies `-f` — if non-ff, delete remote branch then push `-u`.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` (ccache `__FILE__` quirk: rebuild text/quant/recipe test objs with `CCACHE_DISABLE=1`).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
