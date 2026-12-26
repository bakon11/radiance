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

## Result

**Result:** at 130k tokens the 21-chunk prefill (`:8020` quiet, `--profile-ops`, spec ON, prompt
`130 099` pt) is 73 677.7 ms device sum with **`index_score` 19 700.4 ms (26.7 %)** the growth
term: per chunk 191 → 1 780 ms linear in live compressed reach (6 indexer layers × 24 row_part
runs of 256 rows), while `moe_gemm_ggml` 831–854, `attn_sparse_sink` 427–444, `gemm_nt_ggml`
382–386, `gemm_nt_f32` 196, `mhc_mix` 124 ms/chunk stay flat (`index_topk` 1 125.0 ms,
`index_candidates` 259.0 ms total). Landed **`ds_index_score_q4`** (H=32 lf8 fast path: aligned
`threadgroup uint4 q4[512]` read as one 128-bit q load per 4 `i` = 4× fewer q loads, key read as
one `uint2` per 4 `i` instead of 8 byte loads; bit-exact, row bench diff 0) + long-reach grid.y
headroom (`M >= 64`, live `C >= 32768`: `parts = min(128, 8192/M, C/256)`, M=256 → 32 vs 8).
**130k `index_score` 19 700.4 → 15 512.2 ms (−21.3 %; 4-chunk window 16–19 6 590.8 → 5 171.4
−21.5 %, per chunk −19.7…−21.8 %), prefill pos sum 73 677.7 → 69 756.4 (−5.3 %), profiled
`prompt_ms` 75 315.1 → 71 379.7 (−5.2 %)**; unprofiled `prompt_ms`: 22k **13 057.8 → 12 929.6
(−0.98 %, no regression)**, 130k **73 367.8 → 68 993.6 (−5.96 %)**, 175k **109 438.9 → 101 571.8
(−7.19 %)**; spec-OFF 22k 10 590.7 → 10 472.8 (−1.11 %) with content md5 `7e6de7fe…`
byte-identical. Rollback **`RADIANCE_INDEX_SCORE_Q4=0`** (old kernel + old parts). Kbench floors
unchanged: rows_ggml 22/22, rec78 40/40, rec91c_m3 56/56, rec91c_attn 144/144, rec74 29/30
pre-existing + index 10/10 exact 0.000 both arms, rec93b 16/16, rec97 4/4, rec113 8/8, rec116
8/8, rec121 8/8, rec140 12/12, rec141 14/14. Gate **`2fcc1384e1045fc4` PASS** on working tree
(host 202/202 after ccache `__FILE__` trap fix, build-mac, smoke-mac ok). Report
`docs/reports/142-longctx-prefill.md`; fork `night/142-longctx-prefill`; no merge.
