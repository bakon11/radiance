# 142 — long-context prefill (130k–176k prompts): the real-traffic cost

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `3f79aee7` (141 merged) · **Branch:** `night/142-longctx-prefill`

## What

Real traffic on `:8000` is long prompts: a 174 020-token request ran `ttft` 127.2 s (~1.37k tok/s)
and a 176 507-token one `ttft` 248.5 s (~710 tok/s) on 2026-12-25 — 3× slower per token than the
22k row (~2.1k tok/s after 136: 22 147 prompt `prompt_ms` 10.5 s unprofiled). All the prefill
slices (126/128/131/134/135/136/137) were measured at 22k only. Long prompts are what Bakon's
traffic actually sends.

**Goal: profile the long-context prefill chunk (take 130k as the bench row, verify at 175k),
name the growth term, and cut the largest family ≥20 % at 130k (or ≥8 % prompt_ms) without
regressing the 22k row. Report exact family table at 130k before/after.**

## How

1. Quiet `:8020` profile at 130k-ish prompt (`--profile-ops`, the 129/136 method; 129 did
   decode at 130k, prefill was only done at 22k) — the 4-chunk family table; compare with the
   22k table (136 report) to see what grows: e.g. `attn_sparse_sink` (does 136's wide path
   apply at 130k? its gate: lf8 prefill NAX, single-seq, cbs==ratio, M≥64, H%16, nk≤768),
   index rows (index_score/index_topk), MoE, dense.
2. Probe the biggest growing family (kernel-level row bench at the real M/ctx), land ONE lever
   gated so the 22k row does not regress (e.g. cap/tiling, split, cache); rollback knob.
3. Quiet `:8020` engine A/B at 130k and a 22k regression check; kbench floors (rows_ggml,
   rec78, rec91c_attn 144/144, m3 56/56, rec121, rec140, rec141, rec93b, rec97, rec113,
   rec116); report `docs/reports/142-longctx-prefill.md` + Result + MEMORY, gate PASS, push
   branch, no merge.

## Constraints

- Mac `:8000` daily (pid 66369, 3f79aee7 build) LIVE — Bakon's traffic may be active; never
  kill it; `:8020` only; kill your server after; no broad `pkill -f radiance`. Long 130k
  prompts are slow: use `max_tokens` small, and expect each prefill to take seconds-minutes.
- **Mac lease:** 136-fix owns the Mac now; poll for
  `/home/don/.hermes/cache/scratch/mac_free_136fix` (60 s) before any Mac ssh/build/bench; do
  host reading/coding first. When completely done (server killed)
  `touch /home/don/.hermes/cache/scratch/mac_free_142`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/142-longctx-prefill`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/142-longctx-prefill`.
