# 134 — Mac Metal `index_score` run keep shape and binding

**Status:** done
**Branch:** night/134-mac-index-score-runs
**Base:** main (b1969b34)
**Size:** S

## Why

Fixes the Mac daily `:8000` bus-error crash on multi-run prefills where `ds41_index_score_d128_bf16` refused the `block=8` keep operand (`M=235`, `q` 2576 rows vs `keep` 235 rows). Root cause and evidence are in `docs/reports/134-mac-index-score-runs.md`; the Metal host now validates `keep` against `Mv` and reads the caller's run-local keep slice without a second `row_part` offset.

## Acceptance

- Harbor gate `radiance-1214-hip` PASS after the change.
- Mac build `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh` rc 0.
- Restarted Mac daily `:8000` answers `OK` for 2410-token and 33210-token prompts with no `refused op` / bus error.

## Files

- `libr4d/r4d_ds41_attn_metal.mm`
- `docs/reports/134-mac-index-score-runs.md`
- `tasks/134-mac-index-score-runs.md`
