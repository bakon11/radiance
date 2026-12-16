# 47 — CED hardening, tests, and daily promotion decision

**Branch:** `night/47-ced-hardening` (base `night/46-ced-ab`)
**Status:** in progress — kickoff brief

## Kickoff brief

Task: close the remaining CED audit hardening and tests, then decide/promote the daily. In
`arch/deepseek41/deepseek41.cpp`: validate `wskip` (`wb->seqused_h != nullptr`, `used >= T`,
non-negative block-aligned shift, and `wskip + ceil(ced_tail / bs_w) <= block_table_pitch`) before
rebasing the CED band window table, refusing the split cleanly on any failure; inspect the live
DSpark window/tap relationship and make the split safe/tested when tap layers sit above
`ced_cut` (live container taps are 37/38/39, cut is 20); and correct the false 4096-row comment to
the real split engagement threshold. Add focused `tests/arch_test.cpp` coverage for the CED
cut/shape gate and the `rad_arch_pass_key` CED-prefill unkeyed predicate (plus the new validation
helpers and DSpark safe condition). Build, run the tests and the `radiance-1214-hip` gate, run a
spare `:8011` DSpark-hybrid smoke (CED long prompt vs `RADIANCE_DS41_CED=0`, content/logprob
hashes, startup/answer checks), then, if it holds, cut a new freeze from this branch per
`radiance-daily-ops` (copy current DSpark `daily-host.yaml` with all five DSpark keys, update
PROVENANCE/MANIFEST, keep the current DSpark freeze as rollback, repoint `CURRENT`, restore via
`serve-boot.service`, verify new PID/cmdline, DSpark startup line, health, real answers and
restart `serve-watchdog.timer`); otherwise restore the old freeze and report the blocker.

Plan:
1. Commit this kickoff brief.
2. Add pure CED helpers (`ced_shape_gate`, `ced_band_geom`, `ced_wskip`, `ced_taps_safe`,
   `ced_prefill_dispatch`) in `arch/deepseek41/deepseek41.cpp`; use them in `declare()` /
   `step()` / `step_ced()` / `pass_key()`; gate the split on `wskip` validation and the DSpark
   band-window condition; fix the 4096-row comment to the measured ~5141-token threshold.
3. Include `deepseek41.cpp` in `tests/arch_test.cpp` and add pure predicate tests for the
   cut/shape gate, band geometry/threshold, `wskip` validation, DSpark tap-safety condition and
   the unkeyed CED-prefill `pass_key` predicate.
4. Configure/build in a 32 GiB scope, run `arch_test`, record counts/commands, run the
   `radiance-1214-hip` gate.
5. Stop watchdog and daily, boot the branch on spare `:8011` with the daily DSpark config (fresh
   HOME, unique salted long prompt), compare CED-on vs CED-off content/logprob hashes, verify
   DSpark startup line and real answers, then restore.
6. If smoke passes, cut the new freeze, update PROVENANCE/MANIFEST, repoint CURRENT, restore via
   `serve-boot.service`, verify the live PID/cmdline/startup line/health/answers and watchdog.
7. Finish the report with edits, before/after, commands/results, DSpark/4k decisions, promotion
   proof or hold reason; append durable memory; push the branch; run the final gate.

Acceptance: `docs/reports/47-ced-hardening.md` records edits, test commands/results, DSpark/4k
decisions, and promotion verdict (freeze/rollback/proof) or exact hold reason; gate/build passes;
daily healthy; no changes outside `Files` plus freeze artifacts if promoted.

## Changes

(pending)
