# 108 — decode spec/depth A-B (config-only lever C)

**Status:** ready
**Size:** S–M · **Base:** `mac/metal` @ `317f6c97` · **Branch:** `night/108-decode-spec`
**Mac flag:** host-only until `/home/don/.hermes/cache/scratch/mac_free_106` exists; no ssh before it.

## What

Decode lever #3 from `docs/plans/decode-parity.md` (slice C): **no kernel code**. Today's Mac
daily config (`deploy/mac/mac-daily.yaml`): `num-speculative-tokens: 5`, `spec-ngram: 0`,
`draft-hybrid: on`; the core has same-step adaptive depth (`core/sched/draft_depth.h`,
`--draft-depth adaptive`, `--draft-depth-load`) **not set** on the Mac daily.

Fresh research (107, `docs/research/decode-research-107.md`): A/B `spec-ngram 16` with fixed
depth (OptiQ 1.62× coding turns, adaptive depth −4–17 %); haiku acceptance 6/80 is draft
quality; a spec-off fallback for low-acceptance rows may win there.

## Goal

1. A/B on the six-row battery (same serve, same window; per-row `predicted_per_second`,
   `draft_n`/`accepted`, content hashes):
   - baseline (current config),
   - `spec-ngram: 16` (with fixed depth),
   - `--draft-depth adaptive` (and `--draft-depth-load` as documented),
   - optionally `num-speculative-tokens: 0` for a row whose acceptance is poor (haiku),
   - combine the winners.
2. If a config wins on the battery (doc row not worse, code/haiku better), commit it in
   `deploy/mac/mac-daily.yaml` (plus any doc line) with the A/B table.
3. If existing knobs are a no-op or worse, say so with the table — no config change.

## Acceptance

- A/B table in `docs/reports/108-decode-spec.md` (per row: tok/s, draft/accepted, hash);
  the winner committed or explicitly "no change"; gate PASS if code/config touched (config
  test `tests/config_test.cpp` may pin the deployed options — check); report + Result +
  `MEMORY.md` line; push fork `night/108-decode-spec`; no merge.

## Constraints

- TF `:8000` may be stopped for rows (traffic reroutes to `:8010`; restore after — handle in
  `docs/reports/104-doc-drift.md`), `:8020` only, killed after each batch; AMD `:8010` untouched;
  same window for compared rows; `qpre=qmid=qpost=maxq=0`.
- Build `scripts/mac/mac-build.sh`; battery `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`;
  gate with ccache as 103.
