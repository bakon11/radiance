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
