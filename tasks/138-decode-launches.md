# 138 — decode launches: the launch-count cut (decode-parity plan lever #2)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `d03440ad` (137 merged) · **Branch:** `night/138-decode-launches`

## What

`docs/plans/decode-parity.md` §3 ranks the decode levers: #1 (tensor-path GEMV) was slice 132
(landed at M=6 only), **#2 launch-count cut is next**: a spec-ON decode step is ~1,593 calls
(~425 glue norm/rope/kv/fill/swiglu/scatter + 562 `gemm_nt_ggml` at ~14 µs each); 96's
`lbench.mm` measured 8.2 µs/launch in one command buffer, 15.3 µs separate, 134 µs wait-each.
Slice A in §4: (a) a host launch counter / phase-wall probe on the decode path
(`core/device/metal.cpp` `rad_metal_dispatch`) to confirm the per-step call count and the
draft/verify/host-advance split; (b) fuse/batch the cheapest repeating glue families **without
changing arithmetic** — extend the 91b `gg_g8` batch pattern to same-shape `gemm_nt_ggml` call
groups and fuse per-layer glue pairs where the order is trivial (norm+rope / kv_store+fill /
swiglu+scatter), targeting −500–800 launches.

**Goal: ≥4 ms/step off a quiet spec-ON decode step (doc row ≥40 tok/s class), launch count
stated before/after, exactness held (fusion preserves per-lane order; kbench + content).**

## How

1. Add the launch/phase probe (host, cheap) and record the real per-step call count at the
   current tip (spec ON at 22k) — the plan's numbers are from 91c/96.
2. Batch/fuse per §4A; bit-exact where possible; new kernel names → `data/kbench_rows/` fixture
   + ratchet + manifest (97/98 precedent).
3. Quiet `:8020` engine A/B at 22k (spec ON / OFF, step ms + tok/s), kbench (rows_ggml 22/22,
   rec78 40/40, rec91c_attn 144/144, rec91c_attn_m3 56/56, rec93b 16/16, rec97 4/4, rec113 8/8,
   rec116 8/8), report `docs/reports/138-decode-launches.md` + Result + MEMORY, gate PASS, push
   branch, no merge. Env rollback knob.

## Constraints

- Mac `:8000` daily (pid 65301, d03440ad build) LIVE — Bakon's traffic may be active; never
  kill it; `:8020` only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** you own the Mac now; when completely done (server killed)
  `touch /home/don/.hermes/cache/scratch/mac_free_138`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/138-decode-launches`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/138-decode-launches`.
