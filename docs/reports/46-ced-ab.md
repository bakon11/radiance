# 46 — CED controlled A/B

**Branch:** `night/46-ced-ab` (base `night/45-ced-replay-fix`)
**Status:** in progress

## Kickoff brief

Task: turn slice 45's single-run CED speed smoke into a controlled three-arm A/B on spare
`:8011`, using the same container and arm config. Build a fixed binary from
`night/45-ced-replay-fix` and a baseline binary from `night/43-ced-audit-fixes` (the same CED
code before the replay/pinned fix) with the same `radiance-1214-hip` configure. Run three arms:
(a) fixed CED-on, (b) fixed CED-off (`RADIANCE_DS41_CED=0`), (c) baseline CED-on. Measure the
five s44 prompts A/B/C/D/E (nominal 6144, 5397, 4053, 11987, 11597 tokens) with a unique
per-rep nonce/salt, 3 cold reps per prompt per arm, `max_tokens=3`, fresh HOME/prefix cache,
`cache 0` proven from the server `done from` line, server idle between reps. Report per-prompt
and combined medians/spread, baseline-vs-fixed delta, output content/logprob hash parity, exact
configs/commands, and no-crash evidence. No code changes: only `docs/reports/46-ced-ab.md` (plus
append-only `MEMORY.md`). No live promotion; restore `:8010` on
`ds41-1214-uncensored-dspark-20261215` with `serve-watchdog.timer` active and verify health and
answers.

Plan:
1. Commit this kickoff brief.
2. Export `night/45-ced-replay-fix` and `night/43-ced-audit-fixes` archives to scratch and build
   both with the `radiance-1214-hip` configure (`cmake -S . -B build -G Ninja
   -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201`); keep each binary + `radiance_home`.
3. Prepare one arm config copied from `daily-host.yaml` (spare `:8011`, `max-num-batched-tokens:
   6144`, `num-speculative-tokens: 0`, `spec-ngram: 0`, cold prefix cache) and a salted 15-prompt
   matrix (5 prompts x 3 reps) with content/logprob hashing.
4. Stop `serve-watchdog.timer`, take the daily down, boot each arm with its own fresh HOME and
   run the 15 cold requests; capture arm logs to prove `(cache 0)`, no crash, and server idle.
5. Summarise per-prompt/combined medians, min/max spread, hashes and baseline-vs-fixed delta;
   restore the daily, verify `:8010` health/answers and watchdog; append durable memory; push
   the branch and run the `radiance-1214-hip` gate.

Acceptance: `docs/reports/46-ced-ab.md` records all three arms, 5 prompts x 3 cold reps,
medians/spread, parity hashes, baseline-vs-fixed delta, and a clear verdict on whether the CED
prefill gain is real and whether the fix is speed-neutral on clean runs; `harbor gate`
(`radiance-1214-hip`) passes; daily health proof; no repo code edits.

## Setup

TBD

## Results

TBD
