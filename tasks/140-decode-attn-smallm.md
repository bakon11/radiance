# 140 — decode attention small-M tensor path (decode-parity plan lever #4, Slice D)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `79be7c1b` (139 merged) · **Branch:** `night/140-decode-attn-smallm`

## What

`docs/plans/decode-parity.md` §3 lever #4 / §4 Slice D: the NAX `ds_nax` attention is gated
**M≥64** (`r4d_ds41_attn_metal.mm`); decode M=1..6 runs the thread-level FMA `attn_sparse_sink_mh4`
at ~5.7 ms/step (91c/95). 99 row bench at M=2337: mh4 26.30 vs nax 10.56 ms (2.49×); M64 2.53×,
M256 2.04× — **no M≤6 tensor attention exists**. Lever: a small-M tensor attention using the
existing `ds_nax` machinery (unchanged M≥64 gate) or a new metal row, dispatched only M≤8 with a
kbench row. Saves ~2–3 ms/step (≈+1.5 tok/s).

**Goal: ≥1.5 ms/step off a quiet spec-ON decode step at 22k, exactness held (bit-identical or a
pinned deterministic re-baseline recorded), report.**

## How

1. Row-bench the decode attention at the real shapes (M=1,2,4,6; 22k ctx; ratio 1/2; lf8 keys)
   against the current mh4 row; confirm the 5.7 ms/step share at the current tip (136 widened the
   lf8 prefill path for single-seq — do not disturb it; its gate is `S==1, cbs==ratio, M≥64`).
2. Land ONE small-M tensor path (reuse `ds_nax` machinery or a new kernel), gated **only**
   M≤8 so prefill/verify tiles are untouched (98's 26.9 % decode regression is the precedent
   trap). New kernel names need `data/kbench_rows/` fixture + ratchet + manifest (97/98).
3. Quiet `:8020` engine A/B at 22k (spec ON/OFF), kbench (rec91c_attn 144/144,
   rec91c_attn_m3 56/56, rec93b 16/16, rec78 40/40, rows_ggml 22/22), report
   `docs/reports/140-decode-attn-smallm.md` + Result + MEMORY, gate PASS, push branch, no merge.
   Env rollback knob.

## Constraints

- Mac `:8000` daily (pid follows 21:02 restart, 79be7c1b build) LIVE — Bakon's traffic may be
  active; never kill it; `:8020` only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** you own the Mac now; when completely done (server killed)
  `touch /home/don/.hermes/cache/scratch/mac_free_140`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/140-decode-attn-smallm`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/140-decode-attn-smallm`.
