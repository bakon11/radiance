# 45 — CED replay/pinned-bounds fix

**Branch:** `night/45-ced-replay-fix` (base `night/44-ced-runtime-verify`)
**Status:** in progress

## Kickoff brief

Task: fix the deterministic CED replay/pinned-bounds defect reproduced by slice 44. In
`arch/deepseek41/deepseek41.cpp`, add `rad_arch_pass_key` so a prefill pass that `step()` routes
to the CED split returns 0 (issued live every time, never recorded/replayed), while normal
decode tape behavior stays keyed; and remove the shared mutable pinned `ced_cu_h` bounds block by
caching an immutable pinned `{0, rows, rows}` triplet per distinct `rows`, with the step failing
if bounds setup fails after CED is chosen. Then verify the s44 repro on spare `:8011` (same prompt
P before/after a different-tail L pass, and concurrent different-tail prefills) against the
CED-off/full reference, capture pass-counter/debug proof that CED prefill is unkeyed and not
replayed, smoke the three slice-43 fixes (6144-token parity, cold/warm prefill tok/s, no crash),
restore `:8010` on `ds41-1214-uncensored-dspark-20261215` with the watchdog active, write the
report with before/after edits and remaining audit follow-ups, and run the `radiance-1214-hip`
gate.

Plan:
1. Commit this kickoff brief.
2. Add `rad_arch_pass_key` to `arch/deepseek41/deepseek41.cpp` with rank-local model lookup and
   the exact `step()` CED dispatch predicate; keep decode/non-CED passes nonzero.
3. Replace the single mutable pinned bounds block with an immutable per-`rows` pinned cache owned
   by `Model` (freed in model teardown), and fail the step when CED bounds setup fails instead of
   silently falling back to a different schedule.
4. Run the `radiance-1214-hip` configure + build gate.
5. Boot the branch binary alone on spare `:8011` (watchdog stopped, daily down): run s44 prompt
   P/L repro and concurrent different-tail prefills with CED on and CED off; compare content and
   logprob hashes; capture `/stats` pass counters and debug logs; measure 6144-token cold/warm
   prefill tok/s and confirm no crash.
6. Restore the daily on `:8010`, verify health and `serve-watchdog.timer`, finish the report with
   before/after edits, commands, numbers, pass-counter proof and remaining audit follow-ups,
   append durable memory, push the branch, and run the gate.

Acceptance: `docs/reports/45-ced-replay-fix.md` records the edits with before/after, exact repro
commands, byte/logprob parity and speed numbers, pass-counter proof, and remaining audit
follow-ups (DSpark stale taps, 4k gate, wskip validation, CED tests); `harbor gate`
(`radiance-1214-hip` configure + build) passes; branch pushed if credentials allow; `:8010`
healthy on `ds41-1214-uncensored-dspark-20261215` with watchdog active; no code changes outside
`Files`.
