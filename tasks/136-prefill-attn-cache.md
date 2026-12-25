# 136 — prefill attention after 128: the key-load path (`attn_sparse_sink` ≈590 ms, ~20 % of the 22k chunk)

**Status:** done · **Size:** L · **Base:** `mac/metal` @ `52dc5422` (135 merged) · **Branch:** `night/136-prefill-attn-cache`

## Result

Landed the pre-widened bf16 key cache (`libr4d/r4d_ds41_attn.metal` `ds_attn_widen_lf8` +
`ds_attn_sparse_sink_nax_lf8_w`, `r4d_ds41_attn_metal.mm` pipes + per-stream buffer + dispatch):
the call's block-table pitch `ncbt` bounds the widened entries (`S == 1`, `cbs == ratio`), the
widen kernel decodes each entry once via `e4a` (bit-identical), and the QK loop reads one aligned
bf16 `bfloat4` a key with no scale/e4a/fallback branch (`RADIANCE_ATTN_KW=0` = slice 128
decode-on-read, rollback/A-B). Row bench at the chunk shape old→new: **18.74→12.53 ms (1.50×)
ratio 1**, **18.60→13.09 (1.42×) ratio 2**, all-valid 1.53×/1.46×, 256-valid 1.47×/1.40×, M=2048
1.50×/1.41×, **bitdiff 0** on all 201 326 592 + 67 108 864 outputs, non-finite 0. Quiet `:8020`
profile A/B (`RADIANCE_ATTN_KW=0/1`, two pairs, `:8000` untouched, max requests_running 0):
**`attn_sparse_sink` 4-chunk sum 2386.0/2381.5 → 1633.7/1636.2 ms (−31.5/−31.3 %)** — ratio 1
10.70→7.09 ms/call (−33.8 %), ratio 2 20.82→14.45 (−30.6 %); chunks 11062.2/10933.9 →
10153.6/10259.3 ms (**−8.2/−6.2 %**), 22k `prompt_ms` 11703.9/11575.6 → 10800.8/10910.0
(**−7.7/−5.8 %**). Unprofiled spec-OFF 22k `prompt_ms` 11277.0→10528.3 (**−6.64 %**), doc and
22k 16-token continuations byte-identical (`60676ab8`/`17b28504`). Kbench floors unchanged
(rows_ggml 22/22, rec78 40/40, rec91c_m3 56/56, rec91c_attn 144/144, rec74 29/30 pre-existing +
index 10/10, rec93b 16/16, rec97 4/4, rec113 8/8, rec116 8/8; rec93b hits the wide path and
`KW=0` gives the same floors). Report `docs/reports/136-prefill-attn-cache.md`; gate **de91a7685d382b58
PASS**; fork `night/136-prefill-attn-cache`; no merge.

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
