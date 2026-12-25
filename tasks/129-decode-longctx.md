# 129 — decode at long context: profile it, then cut the family that grows

**Status:** done
**Size:** L · **Base:** `mac/metal` @ `a7196c0c` (128 merged) · **Branch:** `night/129-decode-longctx`

## Result

Quiet `:8020` family profile (daily config, `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`,
shared-prefix prompts 22 081 / 64 081 / 130 099 tok, `max_tokens 8`) on the branch build = step
**55.4 / 59.6 / 67.4 ms** spec ON, **46.9 / 48.9 / 55.0 ms** spec OFF. The only ctx-growing family
is the **indexer**: `index_score` **0.90 → 3.33 → 7.21 ms/step** (0.112/0.416/0.902 ms/call × 8
= 1.6 → 5.6 → 10.7 % of the spec-ON step; spec OFF 1.18 → 3.49 → 7.49 ms = 13.6 % at 130k),
`index_topk` 0.74 → 1.85 → 3.70 ms (0.093/0.231/0.462 × 8; spec OFF 3.84 ms) and
`index_candidates` 0.17 → 0.26 → 0.41 ms — indexer subtotal **3.3 → 9.1 → 16.8 %** of the step
spec ON (4.5 → 11.5 → 21.3 % spec OFF). Everything else is flat: `moe_gemm_ggml_gated`
7.28 → 7.76, `gemm_nt_ggml` 4.77 → 4.78, `attn_sparse_sink` 2.94 → 3.13, `moe_gemm_ggml`
3.67 → 4.19, `logits`/`mhc_mix`/`moe_gemm_q` ±2 %; `embed_lookup_planes` host row is noise
(2.56 → 4.06 spec ON, 1.06 → 0.98 spec OFF). Spec depth (verify M=4 vs plain M=1) does not
multiply the indexer per call (row bench M=4 1.407 vs M=1 1.431 ms/call at 130k parts=8; engine
indexer 11.33 spec ON vs 11.74 spec OFF at 130k); it multiplies the other rows (+11.1 ms profiled
step at 130k, paid back at ≥2 tok/step). Long point 244 970 tok single client (unprofiled spec
ON) = **58.3 ms/step** (2.67 tok/step, draft 5/9 accepted) and **51.9 ms/step** on the full-cache
repeat — no 220–248k cliff, so the live 8.90 s step is not single-client ctx scaling.
**Landed lever:** `libr4d/r4d_ds41_attn_metal.mm` `index_score_m` grid.y parts cap **8 → 128**
(+ `parts <= C/64` for short ctx; `RADIANCE_INDEX_SCORE_SPLIT=8` = rollback/A-B arm), kernel
unchanged and bit-equal. Row bench M=1 130k **1.431 → 0.252 ms/call (5.7×)**, M=4 130k
**1.407 → 0.499 (2.8×)**, M=1 245k 2.594 → 0.339 (7.7×); 0 differing floats over ~2.15e9
comparisons; `rec74 --op index` 10/10 exact both arms; main five 276/275 (pre-existing
`rec74 mhc_mix hc=8` exact fail), rec93b 16/16, rec97 4/4. Same-binary quiet A/B (split 8 →
128): profiled spec-ON step 55.4 → 55.0 / 59.6 → 56.6 / 67.4 → **61.9 ms**; unprofiled spec-ON
46.2 → 43.8 / 53.7 → 51.2 / 62.4 → **55.0 ms (−11.9 % at 130k)**; profiled spec-OFF 46.9 → 44.6 /
48.9 → 45.7 / 55.0 → **48.6 ms (−11.6 %)**; prefill unchanged. Report
`docs/reports/129-decode-longctx.md`; code gate `06878538f1fab7d9` PASS (working tree),
final gate **`c6eae5c71f849f39` PASS** on `6751f0de`; fork `night/129-decode-longctx`;
no merge.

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
