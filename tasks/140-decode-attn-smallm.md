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

## Result

**Result:** the small-M tensor attention at this tip is slice 121's `ds_attn_dec_sgmm` + merge
(M < 64), not `mh4`; its split-K count was fixed at 4 and latency-bound (22k attention 2.79 ms/step
profile, 0.090–0.110 ms/call row bench). Raised `attn_dec_splits` **only for `rows <= 8`** to
`min(16, 512/(rows*H/8))` (M=1..4 16, M=5 12, M=6 10, M=7 9, M=8 8; M=9..63 keeps 121's 4/2;
prefill M>=64 NAX/mh8 and 136's wide lf8 gate untouched), `libr4d/r4d_ds41_attn_metal.mm` (+18,
rollback `RADIANCE_ATTN_DEC_SPLIT=0`). Row bench 22k lf8 H=64 M=1/2/4/6 ratio 1/2: mh4
0.159–0.184 ms, old sgmm s4 0.090–0.110 ms, new 0.042–0.064 ms (M=4 0.091/0.110 → 0.049/0.053);
NAX is 0.258–0.294 ms at M<=6 (slower than mh4), so reusing `ds_nax` at small M was rejected.
Paired same-binary `:8020` A/B at 22k (`:8000` daily live 1 streaming request throughout, not
TF-quiet): spec ON old mean 53.30 / median 53.34 → new **50.82 / 50.69 ms/step** (−2.48 / −2.65
ms, −4.7 %, 4 boots each); spec OFF deterministic **41.00 → 37.84 ms/step** (−3.16 ms, −7.7 %),
content `2bc6b2de` byte-identical 31 steps both. Profile attention 2.79 → 0.47 ms/step, other
families flat. New fixture `data/kbench_rows/rec140_attn_dec.rkb` (7 cases) + manifest + coverage
ratchets: **12/12, worst rel_l2 5.307e-05**, 2 vacuous; floors unchanged (rec121 8/8 5.307e-05,
rec91c_attn 144/144, m3 56/56, rows_ggml 22/22, rec78 40/40, rec93b 16/16, rec97 4/4, rec74 29/30
pre-existing + index 10/10). Report `docs/reports/140-decode-attn-smallm.md`; code commit
`1c0b1d0c` gate **`aa32320d74ea1be5` PASS** (build-host 202/202 after ccache `__FILE__` trap,
build-mac, smoke-mac); fork `night/140-decode-attn-smallm`; no merge.

## Gate

- Code commit `1c0b1d0c` gate **`aa32320d74ea1be5` PASS** (build-host 202/202 tests after the
  known ccache `__FILE__` trap rebuilt `text_test`/`quant_test`/`recipe_test` with
  `CCACHE_DISABLE=1`, build-mac, smoke-mac `radiance-on-mac-ok`).
- Report/task/MEMORY commit `cb624af0` final gate **`6e49e3374269a7ae` PASS**
  (build-host 22.6 s / 202 tests, build-mac 5.2 s, smoke-mac 0.1 s); digest cited in the
  following citation commit.
