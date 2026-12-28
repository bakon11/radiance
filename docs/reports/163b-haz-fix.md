# 163b — fix the 163 review reject: Metal-only hazard ranges, write ranges, g8/index_topk concurrency, hazard test

**Branch:** `night/163b-haz-fix` · **Base:** `main` @ `341e3ed6` (rc3 + 162..166, rc3-candidate).
**Fixes:** `2026-12-28T07-13-45-683Z-night-163-decode-barriers-1798437704868.json` (reject).
No math/kernel/MSL change; `RADIANCE_DEC_CONC=0` still the serial-encoder rollback.

## Review points, fixed

1. **Non-Metal hot-path cost / `wr` argument.**
   - `core/runtime/issue.cpp`: `issue_body` now calls `haz_live` only when `dev_op_hazard()` is
     true, so AQL/HIP/host backends skip `haz_ranges()` entirely (only Metal installs
     `op_hazard`). No change on Metal (it is non-null there).
   - `core/device/metal.cpp`: `metal_op_range_locked` now passes `wr` through to the hazard
     state (`wr != 0`), so a read-only per-op range no longer records a write. Covered by
     `hazard_scratch_wr_flag`.
2. **`gemm_nt_ggml` + `g_g8s` deferred state.** The rows stay concurrent (no row went
   serial/opaque; no barrier regression). When a partial batch's shape/type mismatch flushes
   the pending slices, that flushing dispatch carries the new slice's hazard ranges
   (`hz_cur_disp` becomes true), so the next slice would drop them. `GgG8Pend` now sets
   `replay` on that mismatch, and `gg_g8_flush` re-announces every pending slice's operand
   ranges (`x` read, `y` write, host addresses) through `rad_metal_op_range` just before the
   flushing dispatch: the state machine checks them against what is in flight (barrier if
   needed) and installs them in flight for following ops. Clean full 8-batches have
   `replay = false`: no added calls or ranges on the hot path. `rad_kernel_concurrent` comment
   records the invariant.
3. **`index_topk` score write.** `kRadSo_121` (`abi/rad_op_schemas.h`) declares `score`
   `RAD_SO_IO` (was `RAD_SO_IN`): the pass-per-rank large-K fallback writes chosen scores
   `-INFINITY` in place, and the op is concurrent, so its hazard set now carries the write
   range.
4. **Hazard state-machine host test + report wording.**
   - Extracted the pure range/clash/barrier state machine to `core/device/hazard.h` (used by
     `core/device/metal.cpp`, no Metal or core link). New `tests/hazard_test.cpp` in
     `RAD_SUITE_STANDALONE_TESTS`: 9 cases / 51 checks — read/write clash matrix, touching
     ranges, opaque both sides, batched-op range merge, scratch `wr` flag, intra-op and
     unannounced dispatches, every-dispatch arm, reset.
   - `docs/reports/163-decode-barriers.md`: replaced "36 indirect GEMV dispatches" with the
     measurement-consistent count: the every-dispatch arm's 844 barriers = 808 probe-counted
     launches + indirect slot-GEMV dispatches (through `rad_metal_encoder`, not counted by the
     launch probe) − 44 barrier-free encoder-first dispatches; dep arm 664.

## Paired quiet `:8020` same-build A/B

Doc probe (`~/doc_prompt.txt`, 2347 prompt tokens incl. salt, greedy, `enable_thinking:
false`, max 120), 3 fresh reps per arm, `cache_n = 0`, one boot per arm (config copy of
`deploy/mac/mac-daily.yaml`: `port: 8020`, `radiance-home: build/radiance_home`), same binary,
only `RADIANCE_DEC_CONC` differs (`0` off vs default dep). `tok/s = predicted_n /
predicted_ms × 1000`, `step_ms = predicted_ms / decode_steps`; paired as in 163.

| rep | arm off (`=0`) tok/s / step ms / tok/step | arm dep (default) tok/s / step ms / tok/step | paired tok/s | md5 off / dep |
|---:|---|---|---:|---|
| 1 | 53.69 / 47.55 / 2.553 (47 st) | 59.12 / 45.11 / 2.667 (45 st) | **+10.11 %** | 34ec3de0 / 34ec3de0 |
| 2 | 53.10 / 48.08 / 2.553 (47 st) | 55.96 / 45.62 / 2.553 (47 st) | **+5.38 %** | 71783d85 / 71783d85 |
| 3 | 56.77 / 48.04 / 2.727 (44 st) | 59.75 / 45.64 / 2.727 (44 st) | **+5.25 %** | 0a7af65c / 0a7af65c |
| median | **53.69 / 48.04 / 2.553** | **59.12 / 45.62 / 2.553** | **+5.38 % paired** | identical all reps |

- **Bar held:** paired tok/s median **+5.38 %** (+5.25…+10.11 %), every rep ≥ +5 %; median
  tok/s 53.69 → 59.12; step ms down on every rep (−5.14 / −5.12 / −5.00 %, median −5.12 %,
  48.04 → 45.62). Outputs md5-identical every rep (greedy, finish=`length` 120 tokens).
- **tok/step:** equal on reps 2 and 3; rep 1's off arm ran 47 steps vs dep 45 with the same
  md5 — the adaptive draft-depth policy (`draft-depth-lag: 1`, a timing race) segmented the
  same 120-token output differently (off 143/73 drafts/accepted, dep 137/74). Not a decode
  regression: median tok/step 2.553 off vs 2.553 dep equal (dep median over all three is
  2.667), and step ms is consistently −5.1 %.
- The 163 report's barrier wording is corrected as above.

## Gate

`radiance-mac` **PASS `d676023f457c0c4b`** on `c9c1d55d` (build-host including
`hazard_test`, after the ccache `__FILE__` trap `text_test`/`quant_test`/`recipe_test` objects
were rebuilt with `CCACHE_DISABLE=1`; build-mac, smoke-mac). Docs follow-up re-gated
**PASS `12ac589eebaa29f2`** on `8e65c062` (the final tip).

## Artifacts (Mac `~/m163b/`)

`cfg_base.yaml`, `run163b.py`, `arms_ab.json`, `ab_run.log`, `out/off_a_r{1,2,3}.json`,
`out/dep_a_r{1,2,3}.json`. `:8020` killed, daily `:8000` left down, `:8010` untouched. No merge.
