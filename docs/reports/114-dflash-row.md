# 114 — Metal device rows for the coupled draft (`dflash_couple_propose`)

**Result:** `--draft-depth adaptive` (+ `--draft-depth-load on`) **starts and runs on Metal**. The
Mac `spechub.so` now carries the four device rows (4 device + 4 host oracle rows,
`RAD_SPECHUB_BUILD_TARGET="metal"`); the new `dflash_couple_row_test` holds the device row
bit-exact against its host oracle (**bitdiff 0** on tokens and state; 4 shapes: sampled with row 1's
card mismatched → `status -1`, greedy → `status 0`, request-temp + no hp,
NaN/-inf/repeated/out-of-vocab/anchor-out-of-vocab; **44 checks on the Mac** at `9e3787bb` after
the two review fixes — the first Mac run at `83541423` was 39 checks with every row card-bound).
Adaptive depth is
still a **no-win on the six-row battery**: the battery is temperature 0 (greedy) and a coupled block
drafter's greedy rows keep the full depth (`--draft-depth-lawless N` is the knob for those), so
draft counts (5/1, 80/6, 10/6, 20/6, 160/96, 205/86), hashes (m90) and tok/s (28.30 / 19.5–19.7 /
48.4–48.5 / 23.9–24.0 / 53.5–53.6 / 39.1–39.3) are identical to baseline within ±0.3 %. On a
**sampled** request the rule does cut: temperature 0.7, 24 tokens → base 45 drafts / 14 accepted /
33.6 s, adaptive **32 / 17 / 24.0 s**. No config change (`deploy/mac/mac-daily.yaml` untouched, its
`api-key-env` still commented); no merge; fork `night/114-dflash-row`.

## Why 108 refused

`dsp_declare` gates on `Builder::op_declared("dflash_couple_propose")`, which on a card counts only
a `RAD_DOMAIN_DEVICE` row; the Mac `spechub.so` was host-only (4 reference rows). `--draft-depth
adaptive` also sets `draft_coupling` and (without `--draft-verify`) `draft_verify_traversal`, so
the sampler declares `mtp_trav_verify` as well — the coupled path needs device rows for all four
spechub ops (`mtp_couple_propose`, `mtp_couple_verify`, `dflash_couple_propose`,
`mtp_trav_verify`), otherwise the op is refused (`op_declared`) or falls to a reference-only band.

## The Metal rows

Apple's GPU has **no `double`** (MSL: "Metal does not support the double, long long, unsigned long
long, and long double data types") and every law in `abi/rad_spechub.h` is an FP64 softmax
(`exp((double)kv - top)`, a double sum and divide, a 53-bit uniform from a 64-bit splitmix). A
pure-MSL walk would need a soft-double `exp` matching the host libm bit for bit, and the
bit-exactness acceptance would rest on it. So the Metal rows are the **reference arithmetic over
the card's own buffers**: on Metal a device pointer is its host pointer (unified memory,
`core/device/metal.cpp`), and the launcher calls `rad_stream_sync(stream)` to finish the writes its
operands come from, then runs the same `rad_ref_*` function the oracle row runs
(`plugin/spechub/spechub_metal.cpp`). Bit-exact by construction (same inline helpers, same
`-ffp-contract=off`); the price is one stream sync per launch plus a CPU-side walk.
`rope_table_f32` is the existing precedent for a device row written from its launcher.

- `plugin/spechub/spechub_metal.cpp` (new): the 4 device launches = `rad_stream_sync` +
  `rad_ref_*`.
- `plugin/spechub/CMakeLists.txt`: `APPLE AND RAD_WITH_METAL` branch (no HIP) builds the plugin
  with `spechub_metal.cpp`, `RAD_SPECHUB_WITH_DEVICE=1`, `RAD_SPECHUB_METAL=1`,
  `RAD_SPECHUB_BUILD_TARGET="metal"`.
- `plugin/spechub/exports.cpp`: the `r4d_emit.h` include and the `rad_kernel_chain` claim are
  HIP-only (`!RAD_SPECHUB_METAL`; no r4d chain to wait on, and `r4d_emit.h` needs
  `<hip/hip_runtime.h>`).
- `tests/dflash_couple_row_test.cpp` (new): device row vs host oracle row, bit for bit, on ds41
  shapes (steps 5, top_k 32, rank 256, anchor_stride 5): sampled rows with row 1's card
  mismatched, greedy rows, a request temp in the draw's high bits with hp absent, and a nasty
  shape (NaN / -inf unary, repeated and out-of-vocab ids, anchor outside the vocabulary). Skips
  (77) where no device row is loaded or the backend is the host.
- `tests/CMakeLists.txt`: `ENABLE_EXPORTS ON` for `dflash_couple_row_test` and (on Apple) for
  `rad_suite_core` / `rad_suite_gbnf` — the Metal rows call `rad_stream_sync`, a device-API symbol
  of the host binary, and a Mac `dlopen` fails on an unexported symbol (`mem_test` sets the same
  flag for the same reason).
- `docs/KERNELS.md`: the spechub Target cell names Apple Metal.

## Bit-exact (Mac, `build/tests/dflash_couple_row_test`)

```
I device: Metal backend, 1 device(s) [0:metal]
  ok   dflash_couple_propose_device_row_matches_the_host_reference_bit_for_bit
44 check(s) over 1 case(s) in 0.02 s, 0.02 s of CPU
```

Mac run of `9e3787bb` (`ctest -R '^(dflash_couple_row_test|spechub_wiring_test)$'`: both pass;
`spechub_wiring_test` checks the 4 device rows non-reference / 4 host rows reference). `bitdiff 0`
on `tokens` (M×steps i32) and the whole `state` plane (steps×M×42 u32 incl. the q[] doubles) for
every case; the sampled case also asserts a row with `status 1 && count > 0` (not vacuous), the
card-mismatch row asserts the fallback (`status == -1`, `count == 0`, `x == tokens[r*steps]`) and
the greedy row asserts `status == 0`.

**Review fix 1 (`review.json` 20:15 UTC):** the first case's comment said "row 1's card
mismatched" but every case passed `card_ok = true`. `Case` now carries a per-row `card_bad` mask,
case 1 sets bit 1 (`card_bad = 2`: row 1's draw names card 4 while `card[1] = 1`), and the
assertion block checks the fallback and the greedy `status 0` (5 asserts, 39 → 44).

**Review fix 2 (`review2.json` 20:40 UTC):** the fixed test failed its first case — random
candidate ids collided in a top-8 (id 23 twice in case 0 row 0), `rad_mtp_couple_build_q` refused
the row, `status` fell to -1 and `CHECK(drafted >= 1)` failed. The candidate ids are now
`(col + row*5) % V` (K distinct a row, K < V; `rnd()` is still drawn so the rest of the stream is
unchanged). Host replay of the test's exact Bufs data through `rad_dflash_couple_walk`
(`~/.hermes/cache/scratch/m114/probe_114d.cpp`): case 0 row 0 `status 1, count 8, x 29`, row 1
`status -1, count 0, x 37 == tokens[0]`; case 1 greedy `status 0`; case 2 `status 1, count 8`;
case 3 both rows `status 1, count 8`. (The "row 0 status 1 x 3; row 1 x 16" note in the first
review fix was a probe on synthetic data, not the test's stream — replaced by this replay.)

## Adaptive starts on Metal (`~/m114/smoke.log`)

```
I DFlash coupled LIVE: 5 position(s), x~Q along the candidate walk, maximal coupling at the verify; fixed-seed tokens are NOT preserved
I draft depth adaptive: 1..5 draft(s) a step, the chain goes on while the product of the head's top probabilities is >= 0.850 (decided 1 round(s) behind, 1 round(s) always run); a row with no law drafts 3
I draft depth load-aware: a step drafting for 5 sequence(s) or more runs a round for the rows whose expected accepted drafts pay their verify rows, ... (2 round(s) always run; late choice of the verify's rows on); tables calibrated online ...
```

No `dsp_declare refused`; `up=1`. Config `~/m114/adaptive.yaml` = `mac-daily.yaml` with
`kernels: libr4d,libref,spechub`, `draft-depth: adaptive`, `draft-depth-load: on` (same keys as
108's refused config). The reference-kernel line reads the same 19 declared / 17 distinct ops as
baseline — `dflash_couple_propose` and `mtp_trav_verify` are **not** in it, i.e. they resolve to
the new device rows.

## Battery A/B (six rows, `~/m114/warm/{b1,b2,a1,a2}.json`)

Same window 19:33–19:35 UTC, paired base/adaptive twice, `:8020` only and killed per row, `:8000`
(the Radiance daily) untouched: `vllm:num_requests_running` sampled every 1 s → max 0, 28/28 zeros
per row. `bat104.sh`'s own `tensorfold:requests_running` grep is vacuous now (:8000 serves
Radiance), reads 0. Held **172.56–173.07 GiB**, elastic **311.78–312.29 GiB** (daily also resident).
Cells: **tok/s · draft_n/accepted · md5[:8]**; all four rows carry the same cells except tok/s.

| row | baseline b1 | baseline b2 | adaptive a1 | adaptive a2 | draft/acc | md5 |
|---|---:|---:|---:|---:|---|---|
| 29x37 | 28.30 | 28.30 | 28.30 | 28.40 | 5/1 | `390e9825` |
| haiku | 19.45 | 19.69 | 19.68 | 19.70 | 80/6 | `b9744b10` |
| 17x23 | 48.50 | 48.46 | 48.52 | 48.44 | 10/6 | `78fde286` |
| hello | 23.89 | 23.98 | 24.00 | 24.04 | 20/6 | `a771e398` |
| code | 53.52 | 53.61 | 53.61 | 53.63 | 160/96 | `c2f6cbc4` |
| doc | 39.14 | 39.31 | 39.31 | 39.33 | 205/86 | `1ac81e4f` |

**Why the wash is the rule, not a bug:** the battery is `temperature: 0` (greedy). The coupled
state of a greedy row has `status 0`, so a block drafter's adaptive cut keeps the full depth
(`engine_draft.cpp`: `k_greedy = df2_lawless_ > 0 ? ... : mx`, `df2_lawless_ = 0` unless
`--draft-depth-lawless N`). The 128-row `--draft-depth-load on` rule needs `>= 5` drafting
sequences (`draft-depth-load-from`), the battery is single-sequence. Hashes stay m90 (the coupled
walk is exact on greedy rows: `x = greedy_x`, law stored for the verify).

## Sampled probe (adaptive does cut coupled rows)

One request, `temperature: 0.7`, `max_tokens: 24`, `~/m114/sampled2.log`:

| config | drafts / accepted | predicted_ms | tok/s |
|---|---:|---:|---:|
| base | 45 / 14 | 33646 | 0.7 |
| adaptive | **32 / 17** | **24025** | **1.0** |

So the rule truncates on rows that carry a law. (The absolute tok/s is low because with
`temperature > 0` the sampler chain — `sample_pick`, `sample_topk`, `sample_temp`, ... — is on
libref host rows on the Mac, a pre-existing Mac gap, same in both configs.)

## kbench (Mac `~/m114f/snap`, `--kernels libr4d,libref`)

`~/m114/kb114.sh`, same fixtures as 100/102 — `rows_ggml` **22/22** (worst 1.824e-06), `rec78`
**40/40** (4.418e-05), `rec91c_attn_m3` **56/56** (3.261e-09, 4 vacuous), `rec91c_attn` **144/144**
(1.161e-04, 4 vacuous), `rec74` **29/30** (1 failed, the pre-existing `mhc_mix` hc=8, worst
2.793e-03), `rec74 --op index` **10/10** (0.000e+00), `rec93b` **16/16** (7.390e-03), `rec97_nax_i8`
**4/4** (7.390e-03). No `dflash_couple_propose` kbench fixture exists (the op is spechub's and no
fixture declares it): its exactness rests on `dflash_couple_row_test`.

## Files changed

- `plugin/spechub/spechub_metal.cpp`, `plugin/spechub/CMakeLists.txt`,
  `plugin/spechub/exports.cpp`
- `tests/dflash_couple_row_test.cpp`, `tests/CMakeLists.txt`
- `docs/KERNELS.md`
- `docs/reports/114-dflash-row.md`, `tasks/114-dflash-row.md`, `MEMORY.md`

## Gate

Gate on `83541423` (report + Result + MEMORY): **`2ac2be9f44ff5b66` PASS** — 34.4 s, 3 steps:
build-host 28.6 s (`./build.sh --no-hip -b build-host`: fast suite incl. `dflash_couple_row_test`,
skipped on the host build, and `spechub_wiring_test`), build-mac 5.7 s (`scripts/mac/mac-build.sh`),
smoke-mac `radiance-on-mac-ok`. An earlier gate on `3d319945` also passed (`4c0c65d14d07f36e`) but
hit the known ccache `__FILE__` quirk (text/quant/recipe — 4 test objects rebuilt with
`CCACHE_DISABLE=1`, no repo change). No merge.

**Review fix (`eec18afc`)**: branched on the `mac/metal` 52049b15 merge `0c07ecf4` (no rebase — the
house pattern for a no-force push); host side only — `./build.sh --no-hip -b build-host` (gate step 1)
**202 fast tests, 100 % pass** (`declare_matrix_test` and `dflash_couple_row_test` host-skipped);
build-mac / smoke-mac not re-run (Mac busy with slice 119), so the Mac re-run of the edited
`dflash_couple_row_test` is still pending the next Mac window.

**Review fix 2 (`9e3787bb`) and the Mac run:** `gate radiance-mac` on `9e3787bb` →
**`5db3b28d2dce5a8d` PASS** (45.5 s, 3 steps: build-host, build-mac 20.9 s, smoke-mac
`radiance-on-mac-ok`); then on the Mac `ctest -R '^(dflash_couple_row_test|spechub_wiring_test)$'`
passed both, `dflash_couple_row_test` **44 checks** (output above). This report's commit carries
the final gate (digest in the reply); no merge.

## Risks / open items

- **The row is host arithmetic, not an MSL kernel.** Correct and bit-exact, but it pays one
  `rad_stream_sync` a proposal and the walk on the CPU; a pure-MSL walk needs a soft-double `exp`
  that matches Apple libm bit for bit (open). Same for the sampler's `mtp_trav_verify` (host row).
- **`--draft-depth adaptive` buys nothing on greedy traffic** (the Mac battery): `--draft-depth-lawless N`
  (e.g. 3) is the knob that would cut greedy rows' verify rows; untested here, and 108 showed the
  haiku/doc trade-off of cutting too much.
- **`--draft-depth-load on` never engages on a single-sequence step** (`draft-depth-load-from: 5`).
- **Adaptive is only usable with `spechub` in `kernels:`** (`libr4d,libref,spechub`);
  `deploy/mac/mac-daily.yaml` is unchanged (`libr4d,libref`) since adaptive is a no-win on the
  battery; promoting it would also load 4 more rows in every daily run.
- Sampled (temperature > 0) requests on the Mac are dominated by the libref host sampler chain
  (~1.2 s/token) — pre-existing, untouched here.
- `bat104.sh`'s quiet check greps `tensorfold:*` on `:8000`, which now serves Radiance: it always
  reads 0; this slice sampled `vllm:num_requests_running` instead.
