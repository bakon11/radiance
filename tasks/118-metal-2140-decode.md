# 118 — Root-cause & fix the merged-main single-stream decode regression (M5U −43 %)

**Status:** ready · **Size:** L · **Base:** `night/117-metal-2140-e2e` (`865c0399`) · **Branch:** `night/118-metal-2140-decode` · **Date:** 2026-12-29

## Why

117's M5U E2E on the merged v2.14 `main` line (C = `~/ai/src/radiance-214` build) vs RC8 (A):
quality holds (HE 158 vs 159 / GSM 196 vs 197), prefill holds (+0.25 % @32k, +0.64 % @64k),
4-conc agg better (+10.1 %, TTFT p50 470 vs 624 ms), **but single-stream 48-token decode is
34.1 vs 60.0 tok/s (−43 %; −49 % on code; recorded RC8 74.4)** → NO PROMOTE. Everything else is fine,
so the blocker is one decode-path defect. Find it, fix it (keep both sides), then promote.

## What

1. **Isolate** with paired A/C on `:8011` (Mac daily `:8000` down in the window only; AMD `:8010` stays UP;
   same `mac-daily.yaml` 4-slot shape): 
   - spec off (`num-speculative-tokens: 0`) both arms → kernel-path decode; 
   - spec on both arms → compare proposal/acceptance counts from `/tmp/mac117-a.log` vs `/tmp/mac117-c.log`
     (spechub rows, `MTP coupled verify`, draft depth); 
   - check 4-conc per-req; confirm 34 vs 60 reproduces.
2. **Diff the decode path** RC8(`main` `ad249f94`) vs merged (`night/117` tip) on `arch/deepseek41/deepseek41.cpp`
   + Metal rows + spechub plugin: suspect (i) 2.14 upstream decode change, (ii) merge hunk that dropped a Metal
   decode optimization (`ggml_dec` path, fusion, qkv_wave, `kv_fs` gating: 117's `kv_fs only when !ced` change!),
   (iii) spechub 2.13-only plugin vs 2.14 core API. 117 already changed `kv_fs` → check it does not slow
   decode with CED (kv_f==kv_st chain per layer on every decode step).
3. **Fix** the cause in minimal code (keep both sides), gate, rebuild Mac (`~/ai/src/radiance-214`), re-run
   decode x3 both arms + quick quality (HE/GSM as in 117 if time) — promote Mac daily + FF `main` only if
   decode is within noise of A (≥ ~58 on code48) and quality holds. If it can't be fixed in the slice,
   record the isolation + diff evidence and next candidate.

## Deliverable

`docs/reports/118-metal-2140-decode.md` (isolation table, diff findings, fix, numbers, verdict/promote),
Result, ONE appended `MEMORY.md` line, push fork `night/118-metal-2140-decode`. Hard stop 150 min.

## Harness

- Same window pattern as 117: ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; daily RC8 pid 6111 on
  `:8000` (restored 11:56); stop daily for the window, restore via `cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh`.
- Logs `/tmp/mac117-a.log` / `/tmp/mac117-c.log`; probes `/tmp/mac117_dec.py`, `~/m178/run178_perf.py`.
- Harbor hook: no `git push ... main` literal / -f on the same line; push branch by name; fork=GitHub.

## Result

- **Root cause (merge `b83ae04a`):** `core/engine.cpp` lost v2.14's comment-terminator line
  `* immediately for a kind that is not its own. Skip publishing if draft CPU-tail lost rows. */`, so the
  block comment opened above swallowed the `if (!draft_rows_lost) { finish_block_drafter(so) ... }` block.
  `block_end()` never ran; `draft_hi/lo` stayed 0/0; `draft_floor` answered `ctx_len`; reach guard
  (`next_lo − 129 + 1 ≥ lo`) declined drafting on every step → 34 tok/s unspeculated. Spec-off A/C both
  ~34–35 tok/s (A 35.39/34.41/34.97 vs C 35.74/35.13/35.07) so Metal rows, 117's `kv_fs !ced` change and
  the 2.14 `spechub.so` are not the cost.
- **Fix:** restore that one line (`core/engine.cpp`, code commit `13e1c0a8`), rebuild C (4.9 s).
  Harbor gate PASS `c72e60fff2d4dbc5` (`radiance-1214-hip --repo <worktree>`).
- **Numbers after fix:** decode A 66.71/47.97/65.27 vs C 66.69/48.09/65.38 (mean 59.98 vs 60.05), metrics
  identical to A (57 steps, 0 unspec, 171 drafts, 87 accepted, 0 reach-declined); 10 further long probes
  63.4–71.7 tok/s. HE 159/164 = A 159; GSM 197/200 = A 197 (both pass ±2 bar 157/195). Prefill 32k
  3421.7 tok/s (+0.29 % vs A), 64k 3374.9 (+0.60 %), 6/6 md5 identical.
- **PROMOTE:** installed via `scripts/mac/mac-build.sh` into `~/ai/src/radiance-mac`, daily restarted
  (`serve-mac-daily.sh`, pid 13336 script / 13347 radiance) → `:8000` HTTP 200, ready, `loaded ... 16.0 s,
  164.80 GiB`; post-promote probe 66.71/47.99/65.23. `main` fast-forwarded; fork branch
  `night/118-metal-2140-decode` pushed; AMD `:8010` untouched, HTTP 200.
