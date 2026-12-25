# 130 — decode long ctx, next growing term: `index_topk` multi-part radix

**Status:** open
**Size:** L · **Base:** `mac/metal` @ `55b168b4` (129 merged) · **Branch:** `night/130-decode-topk`

## What

129 (`docs/reports/129-decode-longctx.md` §6) cut `index_score` (parts 8→128) and left **`index_topk`
as the largest growing decode term**: 0.74 ms/step at 22k → 1.85 at 64k → **3.70 ms/step at 130k**
(0.462 ms × 8 calls; ~7.6 ms at 245k) — 8 × one-threadgroup-per-row radix passes over the whole
reach. M=4 → 4 TGs on 80 cores; it is sequential in its four radix passes per row, so a grid cap
does not split it. 129's candidates: global atomic histogram + second-launch threshold, or a
two-launch reduction. `index_candidates` (0.41 ms/step) is the tiny neighbour.

## How

1. Read the `index_topk` kernel in `libr4d/r4d_ds41_attn.metal` and its host dispatch
   (`r4d_ds41_attn_metal.mm`); row-bench it at 130k reach first to confirm 0.46 ms/call × 8.
2. Split the work across parts: e.g. per-part histograms into a global atomic histogram, then a
   second launch with the offset threshold; or a two-launch reduce of per-part top-k candidates.
   Keep the selected-set **bit-identical** to the old kernel (tie order, `sel` tail `-1` fill).
3. Row bench first (old vs new, diff 0 on the selected indices across the reach/ties), then the
   quiet `:8020` engine A/B (22k/64k/130k step, spec ON and OFF like 129), kbench (`rec74 --op
   index` 10/10, main five, rec93b, rec97, rec113, rec116), report
   `docs/reports/130-decode-topk.md` + Result + MEMORY, gate PASS, push branch, no merge.
4. Keep an env rollback knob (like 129's `RADIANCE_INDEX_SCORE_SPLIT=8`) — e.g.
   `RADIANCE_INDEX_TOPK_SPLIT=0` → the old kernel.

## Constraints

- **Mac `:8000` daily (pid 95237) is LIVE but IDLE (Bakon paused traffic)** — do not kill it; `:8020`
  only, kill your server after; no broad `pkill -f radiance` (match your pid/port).
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/130-decode-topk`. Gate command
  and traps (ccache `__FILE__`, stale `build/bin/radiance` mtime → `rm -f build/bin/radiance &&
  make -C build -j8 radiance`): `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/130-decode-topk`.
