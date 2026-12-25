# 123 — spec acceptance: adaptive depth on Metal (the tok/step lever)

**Result: config change — `deploy/mac/mac-daily.yaml` adds `kernels: libr4d,libref,spechub`,
`draft-depth: adaptive`, `draft-depth-lawless: 3`.** On the six-row Mac battery at `cafdb79e`,
fixed depth 5 delivers **3.05 tok/step on doc, 3.56 on code, 2.78 mean across the four chat
rows** (doc 42 decode steps / 128 tokens / 210 drafts / 88 accepted; code 36 / 128 / 180 / 95).
Cutting greedy rows' verified drafts to 3 (`adaptive + draft-depth-lawless: 3`, the coupled
block drafter's no-law knob; the block itself stays 5) won **every battery row** against the fixed
depth-5 baseline: **doc 44.67 → 49.69 tok/s (2.91 tok/step, −14 % ms/step), code 53.23 → 58.90
(3.20 tok/step, −19 % ms/step), chat-row mean 44.11 → 53.44 tok/s** (+21 %), with all six
contents byte-identical to the baseline (`390e9825 b9744b10 78fde286 a771e398 c2f6cbc4
45578d2c`) — no re-pin. `--num-speculative-tokens 2/3/4` is refused at startup (DSpark's
`dspark.block_size` is 5), so fixed lower depths are reachable only through the adaptive knobs;
`draft-depth-max: 3` is equivalent on greedy rows (49.67 / 58.82, same drafts and contents) but
also caps sampled rows, so `draft-depth-lawless: 3` is the config landed. `draft-min-accept: 1.8`
wins haiku (30.20) but collapses doc (23.17, 119 steps) and re-pins doc's content (`6aa2c7bc`,
447 chars); not landed. `draft-depth-load` never engages on a single-sequence step (and daily
`max-num-seqs: 4 < load-from 5`); `draft-max-lanes` is a multi-sequence gate and a no-op on the
battery. `api-key-env` stays commented.

## Fixed depth 5 acceptance (base `cafdb79e`, `~/m123/snap`)

`tok/step = predicted_n / decode steps`; decode steps are the engine's own
`radiance:engine_steps_decode_total` delta per request (exact; equals `draft_n / 5` on the
fixed-depth rows). `draft/acc` are the response timings' `draft_n` / `draft_n_accepted`.

| row | tok/s | tok/step | ms/step | steps | drafts | accepted | acc ratio | md5 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 29x37 | 50.25 | 3.00 | 59.70 | 1 | 5 | 1 | 0.200 | `390e9825` |
| haiku | 22.91 | 1.44 | 62.75 | 16 | 80 | 6 | 0.075 | `b9744b10` |
| 17x23 | 62.28 | 4.00 | 64.23 | 2 | 10 | 6 | 0.600 | `78fde286` |
| hello | 41.01 | 2.67 | 65.02 | 3 | 15 | 7 | 0.467 | `a771e398` |
| code | 53.23 | 3.56 | 66.80 | 36 | 180 | 95 | 0.528 | `c2f6cbc4` |
| doc | 44.67 | 3.05 | 68.23 | 42 | 210 | 88 | 0.419 | `45578d2c` |

A second baseline run (`base5b`) in the same window: doc 44.74 / 3.05, code 55.54 / 3.56, chat
mean 45.43 / 2.78, identical contents. (The short chat rows hit `max_tokens` mid-step, so
delivered tok/step there is capped; `draft/acc` is the raw acceptance.)

## A/B — six-row battery, same window (00:15:23–00:19:36Z)

Cell = **tok/s · tok/step**. `:8020` per row, killed after; `:8000` daily untouched; TF parked;
held 173.80–176.06 GiB / elastic 308.79–311.04 GiB on all nine rows; `qpre=qmid=qpost=maxq=0`
and the `:8000` `vllm:num_requests_running` sample max 0 for every row.

| candidate | 29x37 | haiku | 17x23 | hello | code | doc |
|---|---|---|---|---|---|---|
| base5 (fixed 5) | 50.25 · 3.00 | 22.91 · 1.44 | 62.28 · 4.00 | 41.01 · 2.67 | 53.23 · 3.56 | 44.67 · 3.05 |
| adaptive5 (1..5, lawless off) | 50.22 · 3.00 | 24.15 · 1.44 | 64.52 · 4.00 | 42.84 · 2.67 | 55.61 · 3.56 | 44.77 · 3.05 |
| adapt-lawless2 | 64.16 · 3.00 | 31.15 · 1.44 | 55.78 · 2.67 | 55.83 · 2.67 | 52.40 · 2.61 | 45.47 · 2.46 |
| **adapt-lawless3** | **57.78 · 3.00** | **28.40 · 1.44** | **76.72 · 4.00** | **50.87 · 2.67** | **58.90 · 3.20** | **49.69 · 2.91** |
| adapt-lawless4 | 54.78 · 3.00 | 26.42 · 1.44 | 70.99 · 4.00 | 47.18 · 2.67 | 54.89 · 3.20 | 48.49 · 3.05 |
| adapt-max3 (`--draft-depth-max 3`) | 57.65 · 3.00 | 28.42 · 1.44 | 76.74 · 4.00 | 50.84 · 2.67 | 58.82 · 3.20 | 49.67 · 2.91 |
| minacc18 (`draft-min-accept: 1.8`) | 50.34 · 3.00 | 30.20 · 1.28 | 64.46 · 2.67 | 42.74 · 2.67 | 55.58 · 3.56 | 23.17 · 1.08 |
| adapt-lawless3-minacc18 | 57.59 · 3.00 | 31.04 · 1.28 | 76.45 · 2.67 | 50.83 · 2.67 | 58.84 · 3.20 | 23.30 · 1.08 |
| base5b (repeat) | 50.26 · 3.00 | 24.14 · 1.44 | 64.48 · 4.00 | 42.82 · 2.67 | 55.54 · 3.56 | 44.74 · 3.05 |

Summary (doc / code / chat mean of the four chat rows):

| candidate | doc tok/s | doc tok/step | code tok/s | code tok/step | chat tok/s | chat tok/step |
|---|---:|---:|---:|---:|---:|---:|
| base5 | 44.67 | 3.05 | 53.23 | 3.56 | 44.11 | 2.78 |
| adaptive5 | 44.77 | 3.05 | 55.61 | 3.56 | 45.43 | 2.78 |
| adapt-lawless2 | 45.47 | 2.46 | 52.40 | 2.61 | 51.73 | 2.44 |
| **adapt-lawless3** | **49.69** | **2.91** | **58.90** | **3.20** | **53.44** | **2.78** |
| adapt-lawless4 | 48.49 | 3.05 | 54.89 | 3.20 | 49.84 | 2.78 |
| adapt-max3 | 49.67 | 2.91 | 58.82 | 3.20 | 53.41 | 2.78 |
| minacc18 | 23.17 | 1.08 | 55.58 | 3.56 | 46.94 | 2.40 |
| adapt-lawless3-minacc18 | 23.30 | 1.08 | 58.84 | 3.20 | 53.98 | 2.40 |
| base5b | 44.74 | 3.05 | 55.54 | 3.56 | 45.43 | 2.78 |

### Winner detail (adapt-lawless3)

| row | tok/s | tok/step | ms/step | steps | drafts | accepted | acc ratio | md5 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 29x37 | 57.78 | 3.00 | 51.92 | 1 | 3 | 1 | 0.333 | `390e9825` |
| haiku | 28.40 | 1.44 | 50.62 | 16 | 48 | 6 | 0.125 | `b9744b10` |
| 17x23 | 76.72 | 4.00 | 52.14 | 2 | 6 | 6 | 1.000 | `78fde286` |
| hello | 50.87 | 2.67 | 52.43 | 3 | 9 | 5 | 0.556 | `a771e398` |
| code | 58.90 | 3.20 | 54.33 | 40 | 124 | 89 | 0.718 | `c2f6cbc4` |
| doc | 49.69 | 2.91 | 58.55 | 44 | 136 | 83 | 0.610 | `45578d2c` |

Acceptance rises from 41.9 % to 61.0 % on doc and 52.8 % to 71.8 % on code because the 4th/5th
drafts are the low-probability ones; the smaller verify (4 rows instead of 6) cuts ms/step
14–19 % while losing fewer tokens, and every content stays identical.

## Findings

- **Fixed depth 2/3/4 is not a `num-speculative-tokens` setting on this drafter.** Startup with
  `num-speculative-tokens: 4` (or 2/3) stops:
  `deepseek41: the DSpark drafter proposes a whole block of 5 tokens (dspark.block_size, the length
  it was trained at) and this serve asks for 4; run --num-speculative-tokens 5 (or auto)`.
  `deploy/mac/mac-daily.yaml` stays at `num-speculative-tokens: 5`.
- **`draft-depth adaptive` alone is a no-op on the greedy battery** (as 114 found): with
  `--draft-depth-lawless` off, a greedy block-drafter row has no law and keeps the full 5 drafts
  (same 210/88 doc, 180/95 code, same tok/s within noise of base5b). Adaptive does start on Metal
  with `kernels: libr4d,libref,spechub` (`DFlash coupled LIVE: 5 position(s)`, `draft depth
  adaptive: 1..5`, no `dsp_declare` refusal).
- **`draft-depth-lawless: N`** is the block drafter's greedy/uncoupled knob: it cuts the verified
  drafts to N while the block query stays 5. N=3 wins every row; N=2 is best on haiku/hello/29x37
  but loses 17x23 and code (`2.61 tok/step`); N=4 is between N=3 and base.
- **`draft-depth-max: 3`** produces the same greedy numbers as lawless 3 (same draft counts and
  contents) because the greedy path takes `mx`; on sampled rows it would cap the adaptive chain at
  3, whereas `lawless` leaves law-carrying rows on 1..5 — `lawless: 3` is the narrower knob.
- **`draft-min-accept: 1.8`** repeats 108's trade-off: haiku 30.20 tok/s (gates after 2 verifies),
  doc collapses to 23.17 (119 steps; gate turns off, 128-token probe falls past the reply) and doc
  content re-pins to `6aa2c7bc` (447 chars) because the gated-off plain steps are a different
  numeric path. Combined with lawless 3 the haiku gain stays but doc is still 23.30.
- **`draft-max-lanes`** gates drafting when more than K sequences decode (`0` = never), so it is a
  no-op on the single-sequence battery; **`draft-depth-load`** decides only from
  `draft-depth-load-from: 5` sequences and daily `max-num-seqs` is 4, so it never engages; not set.
- **`draft-depth-stop` 0.85 / `stat` top / `min` 1 / `lag` 1** govern law-carrying (sampled) rows
  only. 114's sampled probe already showed the rule cutting them (temp 0.7, 24 tokens: 45/14
  drafts, 33.6 s → 32/17, 24.0 s). The 107 research names no TF adaptive-depth scheme (its TF refs
  are kernel/invariance issues); OptiQ's "adaptive depth loses 4–17 % on Metal" is consistent with
  the greedy rows here unless the no-law depth is cut.

## Config diff

```diff
--- a/deploy/mac/mac-daily.yaml
+++ b/deploy/mac/mac-daily.yaml
@@ -7,7 +7,7 @@
-  kernels: libr4d,libref   # Mac: libr4d carries the Metal DS41 rows, libref the rest
+  kernels: libr4d,libref,spechub   # Mac: spechub's Metal rows let draft-depth adaptive start (114/123)
@@ -31,6 +31,8 @@
     num-speculative-tokens: 5
     spec-ngram: 0
     draft-hybrid: on
+    draft-depth: adaptive
+    draft-depth-lawless: 3   # greedy/uncoupled rows verify 3 drafts: 123 A/B +11–21 % battery, same output law
```

## Reproduce / artifacts

- Snapshot: `~/m123/snap` (binary + `radiance_home` built from this branch's base `cafdb79e`
  via `MAC_SRC=m123/src scripts/mac/mac-build.sh`), configs `~/m123/cfgs/*.yaml` (from
  `deploy/mac/mac-daily.yaml` with `radiance-home` pointed at the snapshot).
- Battery: `python3 ~/mac_battery.py` copy (`~/m123/bat123.py`) adds the engine metrics deltas
  (`radiance:engine_steps_decode_total`, `draft_tokens_total`, `draft_accepted_total`) per prompt;
  runner `~/m123/bat123.sh` (`bat104.sh` with the battery script swapped) and `~/m123/run_ab2.sh`.
  Artifacts copied host-side to `~/.hermes/cache/scratch/m123/warm2/`.
- Rows: `bat123.sh <tag> ~/m123/warm2 0`, each start/kill on `:8020`; all nine rows quiet
  (`already held` 173.8–176.1 GiB, elastic 308.8–311.0 GiB, `rc=0`).

## Files changed

- `deploy/mac/mac-daily.yaml` (config-only; no kernel/code)
- `docs/reports/123-spec-acceptance.md`, `tasks/123-spec-acceptance.md` (Result), `MEMORY.md`

## Gate

**`bb8d021b3368c840` PASS** on `314e9856` (rebased tip on `mac/metal` `9a034c2f`; 3 steps:
build-host 40.6 s / 202 fast tests 100 %, build-mac 53.5 s, smoke-mac `radiance-on-mac-ok`).
The earlier base-tree gate `fffe3f29499ca866` PASS on `759721d0`/`bbbd114b` hit the known ccache
`__FILE__` quirk first (text/quant/recipe test objects rebuilt `CCACHE_DISABLE=1`; 202/202 then).
