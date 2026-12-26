# 141 — decode glue folds round 2 (the 138-skipped families)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `cff1b3a8` (140 merged) · **Branch:** `night/141-decode-fuse2`

## What

138 (`docs/reports/138-decode-launches.md`) cut 1 265 → 1 094 launches (−171) with
`ds_mhc_mix_qf`, `ds_mhc_collapse_norm`, `ds_pcn_mix_qf` (bitdiff 0), and explicitly left on the
table: **attention merge (~86 launches), q_b+rope (~40), swiglu/shexp, kv/q_an folds** — the
−500–800 launch target was not reached. 140 then cut attention 2.79 → 0.47 ms/step (splits);
138's spec-ON matched-content gains were −1.2 to −2.75 ms/step per −171 launches.

**Goal: ≥150 more launches off a spec-ON decode step and ≥1 ms/step (matched content) or the
measured truth; exactness held (per-lane order preserved / bit-identical where claimed); report.**

## How

1. Audit the decode step's remaining launches at the current tip (`RADIANCE_LAUNCH_PROBE=1`,
   slices 138/96 method) — list the families > 20 calls (glue pairs first; attention merge is
   the big one).
2. Fuse/batch ONE or TWO families per the 138 pattern (`RADIANCE_DEC_FUSE=0` rollback family),
   no arithmetic change; new kernel names → `data/kbench_rows/` fixture + ratchet + manifest.
3. Quiet `:8020` engine A/B at 22k (spec ON matched content / spec OFF deterministic), kbench
   (all floors: rows_ggml, rec78, rec91c_attn 144/144, m3 56/56, rec121, rec140, rec93b, rec97,
   rec113, rec116), report `docs/reports/141-decode-fuse2.md` + Result + MEMORY, gate PASS, push
   branch, no merge.

## Constraints

- Mac `:8000` daily (pid 25757, cff1b3a8 build) LIVE — Bakon's traffic may be active; never
  kill it; `:8020` only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** you own the Mac now; when completely done (server killed)
  `touch /home/don/.hermes/cache/scratch/mac_free_141`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/141-decode-fuse2`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Note 138's known risk: `ds_pcn_mix_qf` is 1.3 µs slower at M=6 than the 3-launch arm (if you
  touch pcn rows>4, re-bench M=4/6).
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/141-decode-fuse2`.
