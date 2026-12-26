# 139 — decode spec acceptance: depth/ngram A/B + the 29×37 slow-path probe (decode-parity plan lever #3, Slice C)

**Status:** open · **Size:** M · **Base:** `mac/metal` @ `f6eef252` (138 merged) · **Branch:** `night/139-decode-spec`

## What

`docs/plans/decode-parity.md` §3 lever #3: doc row is 2.9 tok/step (88/205 accepted = 43 %),
haiku 1.44 tok/step (6/80). +0.5 tok/step = ×1.17 on every prompt with no kernel change. §4
Slice C (no kernel code): (a) A/B the existing adaptive depth knobs (`core/sched/draft_depth.h`,
`core/engine_draft.cpp`, `deploy/mac/mac-daily.yaml`: `--draft-depth`, `--draft-depth-load`,
`spec-ngram`, hybrid) on the six-row battery and per-row draft counts; add a spec-off fallback
for low-acceptance rows if it wins on haiku. (b) Probe the 29×37 30.5 ms/step extra (7/8 quiet
runs 73.3 ms vs 1 fast 12.36 ms, same step count — 92b, still open) with phase/step timers in
`core/sched/scheduler.cpp` / `core/engine.cpp` and state the root cause (or file it).

**Goal: +0.5 tok/step on the doc row (≥44–46 tok/s class) or a measured config win; haiku ≥
spec-off 16.9; the 29×37 root cause stated or filed. Report exact numbers per row.**

## How

1. Six-row battery at the current tip (`~/.hermes/cache/scratch/mup13/` battery scripts; the
   Mac battery convention is in the 103/49 reports) as the baseline, quiet `:8020`, `:8000` daily
   untouched.
2. A/B the adaptive depth knobs per the plan; note 136's `wide` attention path needs
   `cbs==ratio` single-seq (a depth change must not hit its gates), and 138's `ds_pcn_mix_qf`
   is 1.3 µs slower at M=6 than the 3-launch arm (switch `rows>4` if depth 5 verify wins).
3. 29×37 probe: phase/step timers as in §4C(b).
4. Report `docs/reports/139-decode-spec.md` + Result + MEMORY, gate PASS (config/sched changes
   rebaseline contents — expected drift), push branch, no merge.

## Constraints

- Mac `:8000` daily (pid 91791, f6eef252 build) LIVE — Bakon's traffic may be active; never
  kill it; `:8020` only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** you own the Mac now; when completely done (server killed)
  `touch /home/don/.hermes/cache/scratch/mac_free_139`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/139-decode-spec`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/139-decode-spec`.
