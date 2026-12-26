# 139 — decode spec acceptance: depth/ngram A/B + the 29×37 slow-path probe

**Result:** **no config change** — `deploy/mac/mac-daily.yaml` stays `draft-depth: adaptive` +
`draft-depth-lawless: 3` (123). On the six-row battery at this tip (`f6eef252` + the
`RADIANCE_STEP_TIMING` probe) the baseline reads **doc 49.67 tok/s [46.77–52.95] / 2.68 tok/step
[2.51–2.91] (4 boots; content varies per boot), haiku 28.32 [27.71–28.82] ≥ spec-off 16.9**, code
59.13, 17x23 78.83, hello 39.39. No existing depth/hybrid/ngram knob adds +0.5 tok/step on doc:
`draft-depth-lawless: 4` is the only doc/code winner (doc **51.19 / 3.03 tok/step**, +0.35
tok/step mean, +0.46 on one boot; code 62.51 / 3.56) but loses haiku (25.22), 17x23 (71.47) and
hello (34.68) and does not win the battery; lawless 2/5, `draft-hybrid: off`, `draft-window:
adaptive`, `draft-suffix: on`, `draft-min-accept` and lookup-only `spec-ngram: 5` all lose doc
or the battery; `dspark-walk: on` is refused on this Mac build (no `dflash_markov_greedy_f32`
row). The spec-off fallback `draft-min-accept: 1.6` **wins haiku** (32.50 tok/s, +15 %) but
**collapses doc** (24.49, 1.03 tok/step) because doc's first two verifies read ewma 1.25 < 1.6;
a 4-verify warm (`kAccWarm` 2→4) still gated doc at ewma 1.50 (doc 36.02, haiku 30.80) and was
reverted — not landed. **29×37 root cause: there is no second step and no slow kernel.** The row
is 1 prefill step + **1** decode step (`engine_steps_total=2` = prefill 1 + decode 1;
`engine_steps_ahead_total=1` counts that same decode step as issued ahead). The one decode verify
costs **~48 ms** (M=4 lawless-3 verify), and its host sync is charged either to the prefill step
(`issue_ahead`, before the first token commits) or to the decode step, so `predicted_ms`
(first→last token) reads **9.0–9.4 ms** or **48.2–53.4 ms** while `prompt_ms` moves inversely
(294 vs 231–253 ms); prompt+predicted is unchanged (~280–307 ms). 92b's 30.5 ms/step was
`(73.35−12.36)/2`, dividing the one decode step's gap by `steps_total=2`.

## Battery convention

Column A: `tok/s = predicted_n / predicted_ms × 1000` (92b/123 convention); `tok/step =
predicted_n / engine_steps_total` (total = prefill + decode; decode-only `engine_steps_decode_total`
is one less on every row); `ms/step = predicted_ms / engine_steps_total`; `draft/accepted` are
the response timings' `draft_n`/`draft_n_accepted`. `:8020` only, killed after every arm;
`:8000` daily (pid 91791) never killed; `:8020` dead after the last arm. **Not quiet rows:** the
live daily decoded a 162k-token request from `.133` throughout (`vllm:num_requests_running=1` at
every sample: `maxq=1`, `zeros=0` in all 20 runs; `already held` 185–279 GiB, elastic 206–299 GiB).
Arms were run in the same window; treat ±5–10 % as run/content noise.

## Baseline (daily config: adaptive + lawless 3) — 4 boots

| row | tok/s (col A) | tok/step | ms/step | draft/acc | content md5 | notes |
|---|---:|---:|---:|---|---|---|
| 29x37 | (335 fast) | 1.50 | 4.5 | 3/1 | `390e9825` (4) | 1 prefill + 1 decode, pred_ms 8.94–9.01; fast-path overlap |
| haiku | **28.32** [27.71–28.82] | 1.31 | 46.4 | 45/5 | `a80f36de` (90) | stable across 4 boots |
| 17x23 | 78.83 [71.52–81.62] | 2.67 | 33.9 | 6/6 | `78fde286` (28) | 1 boot low (71.5) |
| hello | 39.39 [36.44–40.63] | 1.60 | 40.7 | 12/6 | `a771e398` (26) | 1 boot low (36.4) |
| code | 59.13 [58.29–60.20] | 3.05 | 51.6 | 127/86 | `d9d415f9` (478) | stable |
| doc | **49.67** [46.77–52.95] | **2.68** [2.51–2.91] | 53.9 | 137/86 … 152/78 | `abc8eae9`×2, `c1befef7`, `fff3a392` | content varies per boot (440–485 chars) |

Doc boot-to-boot content varies (3 md5s in 4 boots); code/haiku/hello/17x23/29x37 are stable
per config in this window. Single-arm baselines therefore carry ±7 % doc noise; the per-row
acceptance counts and ms/step are the stabler comparators.

## A/B — candidate configs on the same six-row battery

Each arm is a full battery on a fresh `:8020` with the daily yaml edited only as named (configs
`~/m139/cfgs/*.yaml`, raw JSON `~/m139/warm/<tag>.json`). Multi-boot means in brackets; a
single row is one boot. Column A tok/s · tok/step.

| candidate | 29x37 | haiku | 17x23 | hello | code | doc | verdict |
|---|---|---|---|---|---|---|---|
| **baseline** (lawless 3) | 335 · 1.50 | **28.32 · 1.31** | 78.83 · 2.67 | 39.39 · 1.60 | 59.13 · 3.05 | 49.67 · 2.68 | — |
| lawless 4 (×4 boots) | 327 · 1.50 | 25.22 · 1.31 | 71.47 · 2.67 | 34.68 · 1.60 | **62.51 · 3.56** | **51.19 · 3.03** | +doc/code, loses haiku/17x23/hello; not landed |
| lawless 2 (×1) | 345 · 1.50 | 32.34 · 1.35 | 58.89 · 2.00 | 59.07 · 2.00 | 53.57 · 2.56 | 48.06 · 2.33 | haiku/hello win, code/doc/17x23 lose |
| lawless 5 (×2) | 321 · 1.50 | 33.22 · 1.75 | 66.85 · 2.67 | 43.88 · 2.00 | 59.19 · 3.66 | 42.73 · 2.72 | doc −14 %, haiku/hello win |
| `draft-hybrid: off` (×1) | 336 · 1.50 | 28.48 · 1.31 | 79.74 · 2.67 | 39.49 · 1.60 | 62.42 · 3.20 | 48.84 · 2.61 | doc loses (hybrid lookup is 4 doc steps at baseline) |
| `draft-window: adaptive`, depth fixed (×1) | 322 · 1.50 | 31.97 · 1.62 | 81.74 · 2.67 | 36.49 · 1.60 | 59.74 · 3.66 | 43.53 · 2.61 | doc −12 %, content drift `d11e5773`/`efd1b386` |
| `draft-suffix: on` (×1) | 336 · 1.50 | 29.02 · 1.31 | 80.06 · 2.67 | 40.00 · 1.60 | 58.94 · 3.05 | 47.35 · 2.51 | no-op: identical md5/drafts to baseline boot |
| `draft-min-accept: 1.6`, warm 2 | 336 · 1.50 | **32.50 · 1.21** | 81.78 · 2.00 | 40.35 · 1.60 | 59.29 · 3.05 | **24.49 · 1.03** | haiku wins, doc gates at verify 2 (ewma 1.25) |
| `draft-min-accept: 1.6`, warm 4 (×2) | 335 · 1.50 | 30.80 · 1.21 | 81.13 · 2.00 | 38.83 · 1.60 | 58.48 · 3.05 | **36.02 · 1.66** | still gates doc (ewma 1.50 at verify 4); reverted |
| `spec-ngram: 5` lookup only (×1) | 34 · 1.00 | 26.92 · 1.00 | 29.71 · 1.00 | 29.82 · 1.00 | 29.51 · 1.22 | 28.50 · 1.31 | prompt-lookup alone, no DSpark; doc −43 % |

- **lawless 4 detail** (4 boots): doc 128 tokens / 38–46 total steps / drafts 151–180, accepted
  82–91 → 2.78–3.37 tok/step, ms/step 58.6–59.7; code 36 steps / 142/92 drafts → 3.56 tok/step
  (re-pinned `c2f6cbc4`, 480); doc contents `de5435e7`, `94d593e0`, `4427e368`, `efd1b386`
  (438–482 chars; verify width 5 rows vs 4). 123's earlier window had lawless 4 losing every row
  to lawless 3 (doc 48.49 vs 49.69); the current-tip doc/code gain is +0.35 tok/step mean, below
  the +0.5 target and not a battery win.
- **`--draft-depth-load on`** never engages on a single-sequence battery row (needs `draft-depth-
  load-from: 5` sequences; daily `max-num-seqs: 4`), per 123; not re-run.
- **`--dspark-walk on` refused at startup** on this Mac build: `E --draft-coupling on requires a
  linear draft chain ... this model declares drafter '' kind 0 depth 0` (no Metal
  `dflash_markov_greedy_f32` row at world 1; the op is declared but unresolved → planner drops the
  head). No config landed.
- **`spec-ngram: 5` beside the adaptive profile refused** (`--draft-depth adaptive` needs a
  coupled drafter); the lookup-only arm removes `draft-depth`/`draft-hybrid` and sets
  `draft-depth: fixed`. Matches 108's `spec-ngram: 16` conclusion (lookup alone drafts poorly).
- **`draft-min-accept` misfire**: haiku reads ewma 1.50 at verify 2 and gates (18 steps, 9/4
  drafts, md5 `b9744b10`/`73be7ed9`); doc reads ewma **1.25** at verify 2 and gates too (123
  steps, 24/4 drafts). Raising `kAccWarm` to 4 moves both to ewma 1.50 at verify 4, still below
  1.6 → doc 36.02 (76 dec steps), haiku 30.80; `core/sched/scheduler.h` was reverted to warm 2
  (the gate's own tests pin the second-verify decision). Follow-up: a warm window/acceptance
  estimate that separates doc (steady ~2.7 tok/step) from haiku (steady ~1.4) before gating.

## 29×37: the 30.5 ms/step extra is a sync-attribution split, not an extra step

Probe (`~/m139/run_srv.sh`, fresh `:8020`, daily config, `RADIANCE_STEP_TIMING=1
RADIANCE_LOG_STEPS=1`) sent 29x37 ten times; `~/m139/p29_timing.log` holds the phase lines. The
request is 19 prompt tokens, 3 emitted tokens, **1 prefill + 1 decode step**, draft 3 / accepted
1; the step log shows `step 0 prefill q=19` then `step 1 decode q=4` in every run. Five timed
runs:

| run | modes | predicted_ms | prompt_ms | step0 ms (ranks / draft / ahead) | step1 ms (draft / ahead) | draft/acc |
|---|---|---:|---:|---|---|---|
| 0 | fast | 9.02 | 2460.33 | 2460.45 (2392.9 / 16.7 / 50.4) | 9.06 (8.5 / 0) | 3/1 |
| 1 | fast | 9.36 | 294.37 | 294.54 (229.7 / 16.2 / 48.1) | 9.44 (9.2 / 0) | 3/1 |
| 2 | slow | 48.16 | 231.13 | 231.20 (10.8 / 217.0 / 3.2) | 48.19 (47.9 / 0) | 3/1 |
| 3 | slow | 53.38 | 253.24 | 253.32 (15.9 / 233.7 / 3.4) | 53.41 (53.1 / 0) | 3/1 |
| 4 | slow | 48.43 | 238.49 | 238.57 (16.2 / 218.8 / 3.2) | 48.47 (48.2 / 0) | 3/1 |

(The same split repeats across probes: 2 fast requests after each fresh serve, then all slow
— 4/4 fast, 14/14 slow across three servers; 92b saw 1 fast/8.) Every phase other than `ranks`,
`draft`, `ahead`, `finish` is < 0.5 ms.

**What happens:** the decode step is issued ahead behind the prefill (`issue_ahead`, step 0's
`ahead` phase). On Metal the host steps are synchronous (`core/sched/advance.cpp`: `step_advance`
does `rad_stream_sync` before running `adv_row` because device memory is host memory; host-domain
libref/spechub rows join through `Ctx::host_join`). `issue_ahead` calls `advance_all(ADV_TRUNK)`
*before* the prefill commits its first token, and `issue_block_drafter` calls `advance_all(ADV_ACCEPT)`
at its head. Whichever of those first blocks on the queued command buffer absorbs the GPU time:
in the fast runs `step0 ahead` = 48–50 ms (the decode verify ran before the first token was
committed) and step1's own time is only 9 ms; in the slow runs `step0 draft` = 217–234 ms (the
prefill GPU) and step1 `draft` = 48–53 ms (the decode verify). `predicted_ms` (first→last token)
is server-measured (`core/server/oai.h`), so it reports the decode cost only in the slow case;
`prompt_ms` moves the other way (294 vs 231–253 ms). Step0+step1 is 304 ms (fast) vs 279–307 ms
(slow) — the same work, no bimodal speed. `engine_steps_ahead_total` is a flag on the decode
step, not an extra step; 92b's `steps_total=2` was prefill 1 + decode 1, so its
`(73.35−12.36)/2 = 30.5 ms/step` was the single decode step's attribution gap divided by two.
At current tip the slow decode step is 48.2–53.4 ms vs 9.0–9.4 ms fast (gap ~39 ms, pre-138 cost
was ~61 ms at 92b). **Fix filed (not landed):** the host sync in `step_advance`/host rows should
wait on the last host-touching event instead of draining the stream, so the ahead step's GPU
work cannot be serialized into `issue_ahead`; until then any 29x37-style tiny request's
`predicted_ms` is bimodal while its wall time is not.

## What changed

- `core/engine.cpp` + `core/engine.h`: `RADIANCE_STEP_TIMING=1` (env-gated, off by default) logs
  one per-step phase line: `plan begin build pre ranks save draft ahead collect commit finish
  tail`, and splits `issue_block_drafter` / `issue_ahead` / `finish_*_drafter` out of the old
  `collect`/`draft` buckets (the 128-step `-v` mean line gains the same fields). No arithmetic,
  schedule, or default-path change.
- No config change (`deploy/mac/mac-daily.yaml` unchanged); no kernel change.
- Docs: `docs/reports/139-decode-spec.md`, `tasks/139-decode-spec.md` (Result), `MEMORY.md`.
- Rollback: unset `RADIANCE_STEP_TIMING` (or drop the commit) — behavior is unchanged by default.

## Gate

- Code commit `c88e56b9`: Harbor gate **`1db01d61a6fbd620` PASS** — build-host 23.0 s (202 fast
  tests; first run hit the known ccache `__FILE__` trap text/quant/recipe, their `.o` removed and
  rebuilt with `CCACHE_DISABLE=1`), build-mac 32.2 s (`bin/radiance` relinked 02:57Z,
  `libr4d.so` 02:57Z), smoke-mac 0.45 s `radiance-on-mac-ok`. Report/task/MEMORY commit gate runs
  after this file (digest in the session summary). Branch `night/139-decode-spec`; no merge.

## Artifacts

- Mac `~/m139/`: `cfgs/*.yaml`, `warm/*.json` + `*.quiet.json` + `serve139_*.log`,
  `p29_timing.log`, `p29_steps.log`, `probe29.py`, `summ.py`, `run_srv.sh`, `bat139.sh/py`.
  Host copy `~/.hermes/cache/scratch/m139/` (warm JSONs + scripts).
