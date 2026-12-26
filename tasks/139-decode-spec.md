# 139 — decode spec acceptance: depth/ngram A/B + the 29×37 slow-path probe (decode-parity plan lever #3, Slice C)

**Status:** done · **Size:** M · **Base:** `mac/metal` @ `f6eef252` (138 merged) · **Branch:** `night/139-decode-spec`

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

## Result

**Result:** no config change — `deploy/mac/mac-daily.yaml` stays adaptive + lawless 3. Baseline
(six-row battery, 4 boots, `:8000` daily live 1 request throughout): **doc 49.67 tok/s
[46.77–52.95] / 2.68 tok/step [2.51–2.91]** (doc content varies per boot: `abc8eae9`×2,
`c1befef7`, `fff3a392`), **haiku 28.32 ≥ spec-off 16.9**, code 59.13, 17x23 78.83, hello 39.39.
No knob adds +0.5 tok/step on doc: `draft-depth-lawless: 4` is the only doc/code gain (doc
**51.19 tok/s / 3.03 tok/step**, +0.35 mean, +0.46 on one boot; code 62.51 / 3.56) but loses
haiku 25.22, 17x23 71.47, hello 34.68 and is not a battery win; lawless 2 (doc 48.06 / 2.33),
lawless 5 (42.73 / 2.72), `draft-hybrid: off` (48.84 / 2.61), `draft-window: adaptive` (43.53 /
2.61), `draft-suffix: on` (no-op), lookup-only `spec-ngram: 5` (28.50 / 1.31) all lose doc;
`dspark-walk: on` refused at startup on Metal (no `dflash_markov_greedy_f32` row). Spec-off
fallback `draft-min-accept: 1.6` wins haiku **32.50** (+15 %) but gates doc at verify 2 (ewma
1.25 vs 1.6) → doc **24.49 / 1.03**; `kAccWarm` 4 still gates doc at ewma 1.50 → doc 36.02,
haiku 30.80; reverted, not landed. **29×37 is one prefill + one decode step** (`steps_total=2`;
`ahead=1` is a flag on the decode step). The decode verify costs ~48 ms (M=4 lawless 3) and its
host sync (`step_advance` / `Ctx::host_join` on unified Metal) lands either in the prefill's
`issue_ahead` before first token (fast: pred_ms 9.0–9.4, prompt 294) or in the decode step's
`issue_block_drafter` (slow: pred_ms 48.2–53.4, prompt 231–253); prompt+predicted unchanged
(~280–307 ms) — 92b's 30.5 ms/step was `(73.35−12.36)/2` on that one step. Added env-gated
per-step timer `RADIANCE_STEP_TIMING=1` (`core/engine.cpp/.h`) splitting `draft`/`ahead`/
`finish`/`tail`; no behavior change. Report `docs/reports/139-decode-spec.md`; gate see below;
fork `night/139-decode-spec`; no merge.
