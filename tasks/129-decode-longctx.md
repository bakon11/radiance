# 129 — decode at long context: profile it, then cut the family that grows

**Status:** open
**Size:** L · **Base:** `mac/metal` @ `a7196c0c` (128 merged) · **Branch:** `night/129-decode-longctx`

## What

The live daily `:8000` today (pid 85345, 128 build) is at `decode_step_seconds_recent` **8.90 s** (`decode_tokens_per_second` 0.49) while its sessions are **220–248k tokens** deep (252 msgs / 35 tools). Log rows: `prompt=236513 cache=235856 gen=1404 ttft=18.94s 0.5 tok/s 3021.66s`; `prompt=247087 ttft=565.81s 0.3 tok/s`; `prompt=221848` aborted 599.9 s. Small requests starve behind it: `prompt=5204` aborted at 30 s, ttft 19–21 s; `prompt=11` ttft 6.44 s.

Short ctx is fine: 91c spec-off **18.7 ms/step at 2.3k**; 121 **66.9 ms/step** (spec on) at a 128-token doc → 41–44 tok/s. So the cost is **ctx-scaling**, and **no profile exists past ~22k**. Prefill also sags (22k row 1.7k tok/s vs `prefill_tokens_per_second` 319 on the giant prompts).

**Goal: a decode-step family profile at 3 ctx points (≈22k, ≈64k, ≈130k; spec off and spec on if cheap), find the family that grows, and land the biggest lever (or report the profile alone if the lever is not a one-slice job).**

## How

1. Load `:8020` with the Mac daily model (config `deploy/mac/mac-daily.yaml` minus `profile-ops`/same), send one long prompt at each ctx point (`max_tokens` 4–8, `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`), dump the family table per point. Keep the prompt text/prefix shared so cache behaviour is the same (or note `cache 0`).
2. Compare: which families grow with ctx (`index_score`, `index_candidates`, `attn_sparse_sink`, `moe_gemm_ggml`, ...)? Give ms/call × calls per step at each point and the share of the 8.9 s (or of whatever step time you measure).
3. If one lever is obvious and ≤ one slice: land it (row bench first, exactness, 22k/64k A/B, then the long point), report `docs/reports/129-decode-longctx.md` + Result + MEMORY, gate PASS, push branch, no merge. If not: the report is the deliverable, no code.
4. Note the open question from the live log: `engine_steps_ahead_total 213` (spec/`ahead` steps) — check whether spec depth (`num-speculative-tokens` 5, ngram) multiplies the long-ctx cost; a spec-off row at each ctx point is the control.

## Constraints

- **Mac is free but the daily `:8000` (pid 85345) is LIVE and BUSY** (long sessions). Never kill it; `:8020` only, kill your server after; do not use broad `pkill -f radiance` (match your pid/port). Loading a second 161 GiB engine beside it fits 512 GB (128's slice did it).
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/129-decode-longctx`. Gate command and traps: see `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md` (ccache `__FILE__` trap; check `build/bin/radiance` mtime after gate, `rm -f build/bin/radiance && make -C build -j8 radiance` if stale).
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/129-decode-longctx`.
