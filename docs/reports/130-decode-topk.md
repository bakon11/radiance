# 130 — decode long ctx: `index_topk` multi-part radix

**Result:** `index_topk` is split over `parts` threadgroups (`grid.y`) — each part runs the same
radix threshold select on its slice of the row's reach and writes its local top-K positions to
scratch, then `ds_index_topk_merge` selects the global K by (key desc, position asc) and sorts the
selected positions ascending (tail `-1`): the selected set and list order are **bit-identical** to
the old single-threadgroup kernel. Row bench at 130k (M=1/4/6/16, K=512, ties-heavy cases, keep
mask, few-valid, ctx 100..245k): old 0.661 ms/call (M=1) / 0.629 (M=4) → **0.189 / 0.186 ms/call at
parts 8 (3.5×)**, 245k 1.155 → **0.235 (4.9×)**, 22k flat (0.131 → 0.130), 64k 0.330 → 0.158
(2.1×); **0 differing ints over 2,024,384 comparisons** (136 part sweeps × 20 cases; tie cases,
`has_keep`, take-all, short C, K 64/512/2048, M 1..256). Quiet `:8020` engine A/B (same binary,
`RADIANCE_INDEX_TOPK_SPLIT` 0 → 8, daily config, prompts 22 081 / 64 081 / 130 099 tok,
`max_tokens 8`): profiled spec ON `index_topk` **0.62 / 1.86 / 3.69 → 0.59 / 0.86 / 1.05 ms/step**
(0.461 → 0.131 ms/call × 8 at 130k, 3.5×), spec OFF **0.63 / 1.83 / 3.85 → 0.59 / 0.71 / 1.03
ms/step**; unprofiled same-binary step **spec ON 43.8 / 49.2 / 54.8 → 43.8 / 48.5 / 52.3 ms**
(**−2.5 ms, −4.6 % at 130k**), **spec OFF 38.0 / 44.9 / 42.9 → 37.4 / 43.9 / 39.9 ms**
(**−3.0 ms, −7.0 % at 130k**); profiled step 130k spec ON 61.6 → 59.9, spec OFF 48.7 → 45.9
(−5.8 %). kbench: `rows_ggml` 22/22, `rec78` 40/40, `rec91c_attn_m3` 56/56, `rec91c_attn` 144/144,
`rec74` 29/30 (pre-existing `mhc_mix hc=8`), **`rec74 --op index` 10/10 exact 0.000e+00 on both
default (split 8) and `RADIANCE_INDEX_TOPK_SPLIT=0`**, `rec93b` 16/16, `rec97` 4/4, `rec113` 8/8,
`rec116` 8/8. Rollback knob **`RADIANCE_INDEX_TOPK_SPLIT=0`** runs the old kernel. Report
`docs/reports/130-decode-topk.md`; branch `night/130-decode-topk`; no merge.

## 1. Method

- **Row bench** (`~/m130/bench130`, `bench130.mm`, log `bench130.log`): loads
  `libr4d/r4d_ds41_attn.metal` verbatim, 15-rep median; each rep dispatches the kernel(s) 8×
  back-to-back in one encoder/command buffer (one commit+wait per 8, the engine stream's shape) and
  divides by 8. Cases cover ctx 100 / 2 337 / 4 096 / 22 147 / 64 150 / 130 099 / 245 000, M
  1/4/6/16/256, K 64/512/2048, score patterns rand / heavy-tie (4096 levels) / all-tie (all valid
  scores equal: threshold is one huge tie group) / few-valid (take-all path) / float-rand, and a
  `has_keep` block mask. Every new part+merge output is compared int-for-int against the old
  kernel's `sel` (`M*K` entries, `-1` tail included); `!diff` is printed on any mismatch.
- **Same-binary engine A/B**: shared tree `~/ai/src/radiance-mac` built from this branch
  (`scripts/mac/mac-build.sh`), fresh `:8020` serve per arm from `deploy/mac/mac-daily.yaml`
  (`port 8020`), `max_tokens 8`, `temperature 0`, `enable_thinking: false`, shared-prefix prompts
  `~/m129/prompts/p22147|p64150|p130150.txt` (cache 0 / 22048 / 64048 as in 129). Arms differ only
  in env `RADIANCE_INDEX_TOPK_SPLIT=0` (old) vs unset/8 (new). Profiled arms add `profile-ops: true`
  + `RADIANCE_PROFILE_EVERY=1`; unprofiled arms are the `probe130.sh` pair. Step ms is
  `engine_step_seconds_decode_total / engine_steps_decode_total` from `/metrics`; families are
  averaged over each request's full verify steps (spec ON: `index_score` 8, `moe_gemm_q` 6,
  `logits` 2; spec OFF: `gated` 40, `logits` 1); positive-row ms are summed (negative rows are
  `GPUEndTime` artifacts, 91c §e). Artifacts host `~/.hermes/cache/scratch/m130/`, Mac `~/m130/`.
- **Card state / :8000 daily**: the first profiled spec-ON pair (18:15–18:19 UTC) ran with the
  `:8000` daily (pid 95237) idle and resident (196–202 GiB held; qwatch max
  `vllm:num_requests_running` 0, `engine_steps_total` 66→66). At ~18:21 UTC external traffic
  (`.215`: repeated 2.6k-token requests + one 226k-token tools stream) resumed on `:8000`; at
  ~18:30 UTC **the daily stopped serving on an unrelated `ref_ngram_ids (libref)` refusal**
  (`ngram_ids` at M=3, log `~/ai/logs/radiance-mac.log` line ~50216), leaving pid 95237 alive but
  its model unloaded (31 GiB held). Every clean A/B table below (profiled spec OFF, profiled spec
  ON pair 2, both unprofiled pairs) was taken 18:33–18:48 UTC with the card free of `:8000` work;
  `:8000` was never killed or restarted and its metrics no longer expose `requests_running` while
  unloaded. The first profiled spec-ON pair is also reported (same `index_topk` rows).

## 2. Row bench (Apple M5 Ultra, 80 cores, Metal 4; `bench130.log`)

old = `ds_index_topk` (one TG a row, 256 threads); new = `ds_index_topk_part` grid
`(M, parts)` + `ds_index_topk_merge` grid `(M, 1)`, ms/call, median of 15 × 8-dispatch batches.
Parts sweep at 130k M=1 (rand): p2 0.376, p4 0.213, **p8 0.189**, p12 0.200, p16 0.219, p24 0.258,
p32 0.299 — p8 is the knee; host picks `min(cap=8, 8192/K, 2048/M)`.

| case | old ms/call | new p8 | speedup | other parts |
|---|---:|---:|---:|---|
| M=1 22 147 | 0.131 | **0.130** | 1.0× | p4 0.120 |
| M=1 64 150 | 0.330 | **0.158** | 2.1× | p4 0.160 |
| M=1 130 099 rand | 0.661 | **0.189** | 3.5× | p4 0.213 |
| M=1 130 099 all-tie | 0.729 | **0.192** | 3.8× | p12 0.188 |
| M=1 130 099 few-valid | 0.380 | **0.089** | 4.3× | p16 0.083 |
| M=1 130 099 K=64 | 0.655 | **0.144** | 4.5× | p32 0.117 |
| M=1 130 099 K=2048 | 0.688 | 0.362 (p8) | 1.9× | p4 0.324 (host picks p4) |
| M=4 130 099 rand | 0.629 | **0.186** | 3.4× | p4 0.208 |
| M=4 130 099 all-tie | 0.725 | **0.188** | 3.9× | p12 0.191 |
| M=4 130 099 `keep` mask | 0.927 | **0.224** | 4.1× | p12 0.222 |
| M=6 130 099 | 0.625 | **0.186** | 3.4× | p4 0.208 |
| M=16 130 099 | 0.633 | **0.189** | 3.3× | p4 0.232 |
| M=1 245 000 | 1.155 | **0.235** | 4.9× | p12 0.234 |
| M=4 245 000 | 1.120 | **0.236** | 4.7× | p12 0.234 |
| M=1 ctx 2 337 | 0.114 | **0.110** | 1.0× | p2 0.106 |
| M=4 ctx 4 096 all-tie | 0.115 | **0.116** | 1.0× | p2 0.108 |
| M=1 ctx 100 | 0.032 | 0.054 | 0.6× | +0.02 ms on a 32 µs call |
| M=256 130 099 (prefill, old path kept) | 1.329 | (p8 0.940) | — | p4 0.845 |
| M=256 22 147 (prefill, old path kept) | 0.200 | (p8 0.325) | — | p2 0.221 |

- **Exactness**: 0 differing ints over 2,024,384 selected-entry comparisons (20 cases × 136
  part-count runs; `!diff` never fired), including the all-tie case (threshold is one huge tie
  group: the lowest positions must be chosen), 4096-level quantized ties, `has_keep` bits, the
  few-valid take-all path, short-C (`C <= 4096`, old bitonic path vs new radix+merge), `sel` tail
  `-1`, K 64/512/2048 and M 1..256. `rec74 --op index` is exact 10/10 against libref on both arms.
- Bench absolute ms are ~1.4× the engine's GPU-event row (same-basis old/new; 129's score bench
  showed the same offset: 1.431 vs engine 0.902). The **ratio agrees with the engine**: bench
  0.661 → 0.189 (3.5×) vs engine profile 0.461 → 0.131 ms/call (3.5×).

## 3. Kernel design (`libr4d/r4d_ds41_attn.metal` + `_metal.mm`)

- `ds_index_topk_part` (grid `(M, parts)`, 256 threads): row m's reach `C` is split into equal
  contiguous slices `[jb, je)` (empty slices write all `-1`); the part runs the same four byte
  radix passes (`hist[256]`, `ds_key`, `keep` mask, `-INFINITY` filter) and the same two-pass
  contiguous-chunk select with target `need = K`, writing its local top-K positions (above-threshold
  entries then the lowest-position ties, unsorted, `-1` padded) into `cand[m*parts*K + part*K]`.
  Local top-K by (key desc, position asc) is a sufficient summary: every globally selected entry
  (all keys > global threshold, plus the lowest-position ties needed) is in its part's local top-K.
- `ds_index_topk_merge` (grid `(M, 1)`, 256 threads): reads the `parts*K` candidate positions,
  re-loads each key from the untouched score plane (the radix path leaves it unmodified), finds
  the global K-th key with the same 4-pass radix, then (when ties are needed) selects the
  lowest `need` positions among threshold ties with a 4-pass MSB radix over the positions (all
  candidate positions are distinct), writes the selected positions into threadgroup `selpos`,
  bitonic-sorts them ascending and stores K entries with `-1` tail — the old kernel's exact list.
- Host (`index_topk_m`): `index_topk_parts(M, K)`: `cap = RADIANCE_INDEX_TOPK_SPLIT` (default 8,
  clamped 0..32; 0/1 = old kernel), `parts = min(cap, 8192/K, 2048/M)`; only `M <= 32` (decode /
  verify rows; prefill M=256 stays the old kernel bit-for-bit) and `K <= 2048`. Scratch is
  `M*parts*K*4` bytes of int32 candidates from the existing `r4d_rad_ds41_index_topk_scratch` hook
  (now returns `M*parts*K*4` for band `M` clamped to 32; the hook's old chunked-path formula was
  unused); if scratch is absent/short or `mspan` fails the launcher falls back to the old kernel.
  Two new pipes `ds_index_topk_part`, `ds_index_topk_merge`; old `ds_index_topk` untouched.
- Engine trace (`RAD_R4D_TRACE=1`, short serve on :8020) shows `ds_index_topk_part grid=4 x 8
  tg=256` + `ds_index_topk_merge grid=4 x 1 tg=256` × 8 calls per spec-ON verify step (and
  grid=5 on the draft/M=5 step) — the new path is what the engine runs.

## 4. Engine A/B (same binary, `RADIANCE_INDEX_TOPK_SPLIT` 0 → 8)

### Profiled (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`), clean pairs (card free 18:41–18:48 UTC)

Spec ON (`prof_on_old.log` / `prof_on_new.log`; requests 22 081 / 64 081 / 130 099 tok):

| point | `index_topk` ms/step old → new | ms/call × 8 old → new | positive sum ms/step old → new | measured step old → new |
|---|---:|---:|---:|---:|
| 22 081 | 0.62 → 0.59 | 0.078 → 0.073 | 29.00 → 29.22 | 54.9 → 54.2 |
| 64 081 | 1.86 → 0.86 (2.2×) | 0.232 → 0.107 | 31.36 → 28.70 | 55.8 → 55.9 |
| 130 099 | **3.69 → 1.05 (3.5×)** | **0.461 → 0.131** | 34.55 → 33.02 | 61.6 → **59.9 (−1.7 ms)** |

Spec OFF (`prof_off_old.log` / `prof_off_new.log`):

| point | `index_topk` ms/step old → new | ms/call × 8 old → new | positive sum ms/step old → new | measured step old → new |
|---|---:|---:|---:|---:|
| 22 081 | 0.63 → 0.59 | 0.079 → 0.073 | 11.32 → 11.33 | 44.6 → 45.6 |
| 64 081 | 1.83 → 0.71 (2.6×) | 0.228 → 0.089 | 12.49 → 12.11 | 46.3 → 45.7 |
| 130 099 | **3.85 → 1.03 (3.7×)** | **0.481 → 0.129** | 16.27 → 14.03 | 48.7 → **45.9 (−2.8 ms, −5.8 %)** |

First profiled spec-ON pair (18:15–18:19 UTC, `:8000` idle resident 196–202 GiB):
`index_topk` 0.62 / 1.87 / 3.70 → 0.57 / 0.85 / 1.06 ms/step (0.462 → 0.132 at 130k); positive sum
29.30 / 31.18 / 34.36 → 28.83 / 30.14 / 33.22; measured step 54.7 / 55.8 / 59.2 → 54.4 / 55.7 /
59.4 (profiled step noise). The spec-ON p130k step saving is partly masked by per-run row noise
(`embed_lookup_planes` host row +0.7 ms, `gemm_nt_ggml` +0.5 ms in that arm); the family row drops
exactly as the row bench predicts.

### Unprofiled (`probe130.sh`, no profile-ops; step from `/metrics`), clean pairs 18:33–18:41 UTC

`tok/step` identical old/new (`2.0, 1.17, 1.17` spec ON; `1.0, 1.0, 1.0` spec OFF), so the step
delta is same-shape work:

| point | spec ON old → new | Δ | spec OFF old → new | Δ |
|---|---:|---:|---:|---:|
| 22 081 | 43.8 → 43.8 | 0.0 ms (0.0 %) | 38.0 → 37.4 | −0.6 ms (−1.6 %) |
| 64 081 | 49.2 → 48.5 | −0.7 ms (−1.4 %) | 44.9 → 43.9 | −1.0 ms (−2.2 %) |
| 130 099 | 54.8 → **52.3** | **−2.5 ms (−4.6 %)** | 42.9 → **39.9** | **−3.0 ms (−7.0 %)** |

`predicted_ms` (8 tokens) old → new: spec ON 173.7→173.9 / 292.7→287.9 / 323.7→308.4; spec OFF
264.6→261.0 / 311.1→303.8 / 294.5→274.0. (Absolute steps are lower than 129's 55.4/59.6/67.4 and
46.9/48.9/55.0 because `:8000`'s model was unloaded after it stopped at 18:30 UTC; the paired A/B
was taken back-to-back on the same card state. Spec-OFF p130k old 42.9 reading under p64k old 44.9
is run-to-run serve state — both arms reproduce the same ordering and the same −3 ms delta as the
profiled pair.) Content strings differ between arms where the stochastic DSpark drafter accepts
differently (as in 129); the kernel's selected set is bit-exact (§2).

## 5. kbench (Mac build of this branch, `~/m130/kb130.log`)

- Main five: `rows_ggml` **22/22** (worst 1.824e-06), `rec78` **40/40** (4.418e-05),
  `rec91c_attn_m3` **56/56** (1.635e-04, 4 vacuous), `rec91c_attn` **144/144** (4.236e-04, 4
  vacuous), `rec74` **30 checked / 29 passed / 1 failed** (pre-existing `mhc_mix hc=8` libref exact
  mismatch, worst 2.843e-03).
- `rec74 --op index`: **10/10 exact, 0.000e+00** on default (split 8) **and**
  `RADIANCE_INDEX_TOPK_SPLIT=0` (rollback); trace shows `ds_index_topk_part grid=16 x 8` /
  `grid=4 x 8` + merge for the fixture cases.
- `rec93b_prefill` 16/16 (7.390e-03), `rec97_nax_i8` 4/4 (7.390e-03), `rec113_dec256` 8/8
  (1.652e-05), `rec116_slots` 8/8 (7.785e-05).

## 6. Rollback / gate / notes

- **Rollback knob:** `RADIANCE_INDEX_TOPK_SPLIT=0` (env, read once in `index_topk_parts_cap()`)
  restores the old `ds_index_topk` single-group launch; default 8 caps the parts. No config change,
  no kernel name change, no ABI change, no new fixture.
- `deploy/mac/mac-daily.yaml` untouched; `:8000` daily pid 95237 never killed/restarted (it stopped
  serving on its own at ~18:30 UTC on the external 226k-token `.215` request's `ref_ngram_ids`
  refusal — `~/ai/logs/radiance-mac.log`; unrelated to this slice's index_topk Metal path); `:8020`
  killed after every arm (`8020_dead`); no broad pkill; no TF start/stop.
- Gate: code gate **`aa36bf341c17cde6` PASS** on the branch working tree (build-host 202 tests
  green after the known ccache `__FILE__` rebuild of `text_test`/`quant_test`/`recipe_test` with
  `CCACHE_DISABLE=1`; build-mac, smoke-mac ok). Final gate **`9a6f4e2f0e7d2b44` PASS** on
  `8f366bee` (build-host 24.1 s, build-mac 5.0 s, smoke-mac ok). Artifacts host
  `~/.hermes/cache/scratch/m130/` (`bench130.mm`, `bench130.log`, `kb130.sh`, `kb130.log`,
  `prof130.sh`, `probe130.sh`, `run130.py`, `qwatch.py`, `analyze130.py`, `prof_*.log`,
  `probe_*.log`, `prof_*.json`), Mac `~/m130/`.
