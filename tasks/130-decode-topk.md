# 130 — decode long ctx, next growing term: `index_topk` multi-part radix

**Status:** done
**Size:** L · **Base:** `mac/metal` @ `55b168b4` (129 merged) · **Branch:** `night/130-decode-topk`

## Result

`index_topk` is now a two-launch multi-part radix: `ds_index_topk_part` (grid `(M, parts)`, each
part runs the same 4-pass radix select on its slice of the row's reach and writes its local K
positions to scratch) + `ds_index_topk_merge` (global K-th key radix, lowest-position tie radix,
ascending position sort, `-1` tail) — **bit-identical** to the old kernel (0 differing ints over
2,024,384 selected-entry comparisons across 20 bench cases / 136 part sweeps incl. all-tie, keep
mask, few-valid take-all, short C, K 64/512/2048, M 1..256). Row bench at 130k: old 0.661 ms/call
(M=1) / 0.629 (M=4) → **0.189 / 0.186 at parts 8 (3.5×)**, 245k 1.155 → 0.235 (4.9×), 22k flat
(0.131 → 0.130); p8 is the knee (sweep p2..p32). Quiet `:8020` same-binary engine A/B
(`RADIANCE_INDEX_TOPK_SPLIT` 0 → 8; shared-prefix 22 081/64 081/130 099 tok, `max_tokens 8`):
profiled `index_topk` **0.62/1.86/3.69 → 0.59/0.86/1.05 ms/step spec ON** (0.461 → 0.131 ms/call ×
8 at 130k, 3.5×) and **0.63/1.83/3.85 → 0.59/0.71/1.03 spec OFF**; unprofiled step **spec ON
43.8/49.2/54.8 → 43.8/48.5/52.3 ms (−2.5 ms, −4.6 % at 130k)**, **spec OFF 38.0/44.9/42.9 →
37.4/43.9/39.9 ms (−3.0 ms, −7.0 % at 130k)**; profiled step 130k spec ON 61.6 → 59.9, spec OFF
48.7 → 45.9. kbench: `rows_ggml` 22/22, `rec78` 40/40, `rec91c_attn_m3` 56/56, `rec91c_attn`
144/144, `rec74` 29/30 (pre-existing `mhc_mix hc=8`), **`rec74 --op index` 10/10 exact 0.000e+00
on both default and split 0**, `rec93b` 16/16, `rec97` 4/4, `rec113` 8/8, `rec116` 8/8. Rollback
**`RADIANCE_INDEX_TOPK_SPLIT=0`** → old kernel; `M > 32` (prefill) stays the old kernel unchanged.
Prefill untouched (`M=256` rows take the old kernel). Report `docs/reports/130-decode-topk.md`;
code gate `aa36bf341c17cde6` PASS on the working tree (build-host 202 tests, build-mac, smoke-mac;
known ccache `__FILE__` text/quant/recipe objects rebuilt `CCACHE_DISABLE=1`), final gate
**`9a6f4e2f0e7d2b44` PASS** on `8f366bee`; fork `night/130-decode-topk`; no merge.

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
