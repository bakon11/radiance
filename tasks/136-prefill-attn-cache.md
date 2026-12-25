# 136 — prefill attention after 128: the key-load path (`attn_sparse_sink` ≈590 ms, ~20 % of the 22k chunk)

**Status:** open · **Size:** L · **Base:** `mac/metal` @ `52dc5422` (135 merged) · **Branch:** `night/136-prefill-attn-cache`

## What

128 (`docs/reports/128-prefill-attn.md`) cut `attn_sparse_sink` 26.5 % (→ ~590 ms / 9.5–21.6 ms per
call, `ds_attn_sparse_sink_nax_lf8`); its report and the child's notes: the tile is still
**key-load bound** — the selected 512 entries are read as one 4-byte-per-lane scattered load and
decoded in-kernel per block; the next big lever is a **pre-widened bf16 key cache** (the selected
entries are decoded ~5000× per call), or otherwise a cheaper key read/decode. 128's row bench at
the chunk shape: 18.6 ms/call after KC.

**Goal: ≥20 % off `attn_sparse_sink` on the 22k chunk (≥4 % chunk), exactness held (bit-identical
or the lossy change recorded), report.**

## How

1. Re-profile / row-bench the 22k chunk shape at the current tip (`~/m128/bench128.mm`-style):
   confirm the `attn_sparse_sink` cost and where it goes now (key read vs MMA/softmax).
2. Land ONE lever: e.g. pre-widened bf16 key cache with a per-call bound (128's note: needs the
   per-call entry count, max `sel`), or another measured cut of the key-load path.
3. Quiet `:8020` engine A/B at 22k (family table), kbench (rec93b 16/16, rec91c_attn 144/144,
   rec91c_attn_m3 56/56, rec74 --op index 10/10, rows_ggml), report
   `docs/reports/136-prefill-attn-cache.md` + Result + MEMORY, gate PASS, push branch, no merge.
   Env rollback knob.

## Constraints

- Mac `:8000` daily (pid 48914, 52dc5422 build) LIVE — Bakon's traffic may be active; never kill
  it; `:8020` only; kill your server after; no broad `pkill -f radiance`.
- **Mac lease:** you own the Mac now; 137 is queued behind you — when completely done (server
  killed) `touch /home/don/.hermes/cache/scratch/mac_free_136`.
- Shared tree `~/ai/src/radiance-mac`; worktree `.worktrees/night/136-prefill-attn-cache`. Gate
  command and traps: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
- Commit as baKon <mike.ski83@gmail.com>; push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/136-prefill-attn-cache`.
