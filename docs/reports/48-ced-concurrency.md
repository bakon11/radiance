# 48 — CED concurrency prefill policy + exact pass_key

**Branch:** `night/48-ced-concurrency` (base `night/47-ced-hardening`)

## Kickoff brief

Task as understood: fix `rad_arch_pass_key` in `arch/deepseek41/deepseek41.cpp` so a pass is
unkeyed (key 0) only when `step()`'s `ced_prefill_dispatch` routes it to `step_ced()` **and**
`step_ced()` actually takes the CED split (one sequence, no decode/spec rows, no draft/encoder
pass, model shape/attention world, band threshold, disjoint staging, validated wskip and DSpark
tap-window conditions). Multi-sequence, mixed prefill+decode, draft/encoder, sub-band
(`n_tok <= ~5141`) and decode/fallback passes must return the normal nonzero key so recorded
replay works. Extract the gate so `step_ced()` and `pass_key()` share one predicate without
changing step behavior. Add focused `tests/arch_test.cpp` coverage for single-seq CED-eligible
(0), `n_seq>1`, `n_seq_decode>0`, `n_spec>0`/draft/encoder, sub-threshold chunk and decode
(nonzero). Then verify the daily candidate config (`busy-prefill-chunk: 3072`,
`checkpoint-interval: 12288`, every other daily key unchanged, especially the five DSpark keys)
on spare `:8011` with the built slice binary: single cold 6153 prompt; two simultaneous cold
6153 prompts (each >= ~1.8k tok/s, aggregate >= ~3.6k, 0–2 capped chunks, cache 0, content hash
matching current daily); mixed 256-token decode + 6153 cold prefill (prefill >= ~2.2k tok/s,
decode >= current ~33 tok/s); single 11,998-token cold prompt (>= ~4.2k tok/s, matching output
hash); CED on/off content/logprob parity on a salted prompt; startup `ced=1 cut=20` and DSpark
5-token line; health ok; answers OK/391. If all pass, cut freeze
`ds41-1214-uncensored-ced-conc-20261216` from the current freeze's home plus the slice binary,
change only the two config keys, update PROVENANCE/MANIFEST, keep
`ds41-1214-uncensored-ced-20261216` as rollback, repoint CURRENT, restore via
`serve-boot.service`, verify live PID/new path/startup/health/answers/watchdog. Write this
report with code diff, gate, pilot + built-binary numbers, promotion proof/rollback, remaining
A5 follow-ups; append durable memory; push the branch.

Plan:
1. Commit this kickoff brief.
2. Add shared exact CED split gate used by `step_ced()` and `pass_key()`; keep step behavior
   identical and rank identically keyed.
3. Add/update focused `pass_key` tests in `tests/arch_test.cpp`.
4. Build, run `arch_test`, run `radiance-1214-hip` gate.
5. Stop watchdog + daily, run spare `:8011` candidate config against the A5 scenarios and
   CED on/off parity; compare hashes with current daily pilot results; restore/verify.
6. If all thresholds/hashes pass, cut and promote the new freeze; verify live state.
7. Finish report, append durable memory, push branch, run final gate.

Acceptance: `arch_test` + `radiance-1214-hip` gate pass and pass_key tests pass; spare numbers
meet thresholds, output parity holds, daily restored/promoted verified; report complete; branch
pushed if credentials allow.
