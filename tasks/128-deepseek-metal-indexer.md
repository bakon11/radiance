# 128 — DeepSeek Metal: exact 4-row indexer scorer (ds4 #1267 pattern) + byte-budget / 8-slot meter check

**Status:** ready · **Size:** M · **Base:** `night/127-mistral-metal-verify` (`bacbe4c3`) · **Branch:** `night/128-deepseek-metal-indexer` · **Date:** 2026-12-30

## Why (back to DeepSeek Metal after Mistral)

Mac daily `:8000` = DeepSeek-V4.1-Flash (2.14.0 `715e169d`, 4 slots, decode ~60 tok/s). rc8 open
line: 8-slot per-req ≥21 needs a NAX dense kernel + MoE slot rewrite; indexer 2× at depth;
per-block partial-exchange attention barrier. Survey (`/home/don/.hermes/cache/scratch/research/deepseek-metal-survey.md`)
clue #3: ds4 #1267 exact **4-rows-per-SIMD-group** scorer — one SIMD group per four rows, four
float4 keys in registers, `q4[lane]` loaded once and reused for four dots, no threadgroup memory
or barriers, a TG covers 16 rows; 1,048,576 rows **7.93 → 2.89 ms (68 → 186 GB/s, 2.75×)**;
with #1262 130K score pass **1,413 → 657 µs**; keep `#pragma clang fp contract(off)` (removing it
moves 334k rows by 1 ulp). Survey clue #1: byte-budget first and settle the 8-slot metric
(8 × 12.8 = 102.4 ≠ 74.6 aggregate).

## What (timeboxed; stop 05:50)

1. **Baseline** current Metal indexer score/topk: row bench + `--profile-ops` on a served daily
   at `:8020` (64k/130k prefill shapes and decode-at-depth); record calls/ms per shape.
2. **Port the exact 4-row scorer** into the Metal `ds_index_score` (or matching) kernel family:
   one SIMD group per 4 rows (16 rows per TG), keys in registers, K loaded once, no barriers;
   keep all existing generic-shape paths / block-8 gather path intact; `fp contract(off)`.
   This is an exactness change — not approximate NAX scoring.
3. kbench vs libref (bit or tol), end-to-end quality (daily 4/4 set), gate `radiance-1214-hip`,
   measure e2e vs base (130k / 64k prefill + decode). Report every number honestly.
4. **Byte-budget in the report** (no code): estimate active bytes/token of the daily DS41
   model path (what profiling metadata gives: per-step weight reads from op geometry / pack
   size), compare with the roofs: 1.2 TB/s → 8×21 needs ≤7.14 GB/token; 773 GB/s → ≤4.60 GB;
   note the 8×12.8-agg mismatch and what metric should be used.
5. Report `docs/reports/128-deepseek-metal-indexer.md`, Result, ONE MEMORY line, push branch.

## Harness / rules

- Mac ssh `-i ~/.ssh/id_ed25519_mac hlabs1@192.168.1.165`; sync to `~/ai/src/radiance-mac`;
  build `cmake --build build --target libr4d -j6`; artifacts `~/m128/`.
- Daily `:8000` UP → stop over ssh (confirm 000), serve daily model on `:8020`
  (deploy/mac/mac-daily.yaml copy / temp yaml with port 8020); RESTORE at end
  (`cd ~/ai/src/radiance-mac && nohup ./scripts/mac/serve-mac-daily.sh > /tmp/mac-daily-restore10.log 2>&1 &`
  wait 200) + tiny DeepSeek generation check (`DeepSeek-V4.1-Flash`).
- **AMD `:8010` stays 200.** Harbor hook: no literal `git push ... main` / `-f`; fork=GitHub; push
  branch name; ls-remote == HEAD. Gate `radiance-1214-hip`. Cap 70 min, STOP by 05:50.
