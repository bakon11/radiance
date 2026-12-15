# 42 — 1214 ngram-12 divergence and hybrid lookup correctness

**Branch:** `night/42-1214-ngram-verify` (base `night/41-1214-dspark-hybrid`)
**Status:** in progress

## Kickoff brief

Task: on the promoted freeze binary `417de3ea…` (uncensored 1214 toolfix freeze,
source `3e7add5b` + `6587ef94`) and the uncensored 1214 container, measure why the old
daily `spec-ngram: 12` arm diverged from spec-off on the three 1024-token greedy code
prompts while DSpark-hybrid did not. Test the 48-row exact decode-band hypothesis with
sequence-count and window controls, and test the live DSpark-hybrid config's lookup half
against spec-off on a verbatim-repeat prompt and the three code prompts, proving with
`/metrics` whether `hybrid_lookup` or `hybrid_head` served each step. No engine changes;
leave `ds41-1214-uncensored-dspark-20261215` on `:8010` healthy with watchdog active.

Plan:
1. Write this kickoff report and commit it.
2. Stop watchdog and the `:8010` daily for one GPU window; each arm boots on spare `:8011`
   from the frozen `417de3ea…` binary/home with its own fresh `HOME` and dropped caches.
3. Run the same 3 x 1024-token greedy natural-stop code prompts (`correctness.py` from the
   s41 scratch) on: spec-off (`max-num-seqs: 4`, spec 0); ngram-12 seq4 (`spec-ngram: 12`,
   `num-speculative-tokens: 12`, `max-num-seqs: 4`, the old daily config); ngram-11 seq4
   (`11/11`, 4 x 12 = 48 rows); ngram-12 seq3 (`12/12`, `max-num-seqs: 3`, 3 x 13 = 39
   rows); and the live DSpark-hybrid config (`num-speculative-tokens: 5`, `spec-ngram: 0`,
   `draft-hybrid: on`, `draft-expert-placement: host`, `host-pool-mib: 72000`).
4. On every arm capture `/metrics` deltas per request (draft, lookup, hybrid lookup/head
   counters), usage prompt/completion tokens, timings, startup lines, and save full text;
   compare sha256, char counts and first differing character/token against spec-off.
5. On spec-off and hybrid, also run a verbatim-repeat prompt and compare output byte-for-byte.
6. Stop each arm (wait cards/RAM clear, drop caches), restore the daily on `:8010` from
   `CURRENT`, restart `serve-watchdog.timer`, verify health and `/v1/models`.
7. Finish this report with arm configs, hashes/diffs, startup/acceptance evidence, the
   4-vs-3/1 sequence control, hybrid repeat result and lookup-vs-head counters, and a clear
   verdict: engine bug vs 48-row band/config vs harness artifact. Append one MEMORY.md line
   if there is a durable finding.

Acceptance: `docs/reports/42-1214-ngram-verify.md` contains the arm configs, per-prompt
sha256/char counts/first diff, the 4-vs-3/1 sequence control, hybrid repeat result and
lookup-vs-head counters, and the verdict; `:8010` healthy and answering, `CURRENT` unchanged
(`ds41-1214-uncensored-dspark-20261215`), watchdog active.
