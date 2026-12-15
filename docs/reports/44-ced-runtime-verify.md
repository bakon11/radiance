# 44 — CED runtime verify: replay/pinned race + fixes on spare

**Branch:** `night/44-ced-runtime-verify` (base `night/43-ced-audit-fixes`)
**Status:** in progress

## Kickoff brief

Task: verify at runtime on the live AQL backend whether CED prefill recorded-pass replay and the
single pinned `ced_cu_h` bounds block race trigger, and smoke-test the three slice-43 fixes
(rank guard F1, `kvonly` cut-layer guard F3, bounded `ctail` rows F5) on spare `:8011` with the
branch build; no engine/config change, report only.

Plan:
1. Build `build/bin/radiance` from this worktree with the `radiance-1214-hip` configure + build
   while the daily stays on `:8010`; use the existing DSpark freeze read-only as reference.
2. Stop `serve-watchdog.timer`, take the daily off `:8010`, boot the branch binary alone on
   `:8011` (CED on by default, then `RADIANCE_DS41_CED=0` reference), query `/stats` pass counters
   and inspect `ctx.cpp`/`aql.cpp` for tape coverage of CED prefill + `ced_bounds` H2D copies.
3. Run replay probe A, A, B, A above the ~5.1k split threshold with cache 0 against the full-path
   reference; then concurrent/back-to-back different-tail prefills in repeated rounds to probe
   the single pinned bounds block under pipelining; record exact repro or non-reproduction.
4. Smoke output equality and cold/warm prefill tok/s on 6144 and ~4k prompts (CED on vs off);
   attempt a bounded TP3 spare boot for F1 if practical, otherwise record the static dispatch
   evidence and why TP3 was not booted.
5. Restore `ds41-1214-uncensored-dspark-20261215` on `:8010`, restart and verify the watchdog,
   commit the report (and durable memory line only), push the branch, run the gate.

Acceptance: `docs/reports/44-ced-runtime-verify.md` records the replay/pinned verdict with
repro or evidence of non-reproduction, fix smoke results (output equality, prefill speed, TP3 if
run), exact commands/configs, and daily health proof; no code or config changes; only the report
is committed.
