# 102 — prefill chunk 12288/24576 via config (Metal 177/178 transfer to the AMD daily)

**Status:** complete — config-only A/B on `:8011` with the CURRENT freeze binary:
`max-num-batched-tokens: 6144 → 12288` (with `prefill-span: 2`, `checkpoint-interval: 12288`
kept) cuts the fixed spec-OFF 130k cold prompt **30649.0 → 26861.5 ms (−12.36 %, −3.79 s)**
and 22k **4099.1 → 3775.6 ms (−7.89 %)**, both bit-exact; 48-token decode drops
57.727 → 46.012 tok/s (−20.29 %) because the larger per-step arena squeezes the VRAM expert
pool. Arm B meets the promotion rule (exact, smoke clean, ≥5 % on 130k, 22k no regression)
and is **promoted** to freeze `ds41-1214-v2130-prefill-chunk-20261228` (config only, same
binary; old freeze kept as rollback).

**Branch:** `night/102-prefill-span` · **Base:** `night/100-indexer-block-skip`
@ `7cf46f12` · **Date:** 2026-12-28.

## Kickoff brief

Task as understood: no engine change — test whether the Metal 177/178 chunk win transfers to
the AMD daily by config only. Three arms on `:8011` with the CURRENT freeze binary
`ds41-1214-v2130-indexer-block-20261228` (`sha256 b06288a274bdc2d3…`), same `daily-host.yaml`
otherwise: **A** base `max-num-batched-tokens 6144` (no span); **B** `12288` +
`prefill-span: 2`; **C** `24576` + `prefill-span: 2` (only if B OOMs or is flat). Measure
22k and 130k cold prompt ms on the fixed spec-OFF prompts of 101 (`text_sha256
ff4bad565851cbeb…`, 19 213 / 130 013 prompt tokens), 48-token decode, arena/VRAM, `:8011`
health, spec-OFF exactness against the 101 window. Promote to
`ds41-1214-v2130-prefill-chunk-20261228` only if the best arm is exact, smoke clean,
≥5 % e2e on the 130k prompt and 22k no regression; else leave the daily untouched.
Deliver report, task Result, one `MEMORY.md` line, gate PASS on the final tip, push fork
branch (no merge), restore `:8010` + watchdog.

## Arm configs (only the keys below differ from the parent freeze `daily-host.yaml`)

| arm | max-num-batched-tokens | prefill-span | checkpoint-interval | prefill-staging | max-num-seqs |
|---|---:|---:|---:|---|---:|
| A base | 6144 | (off) | 12288 | off | 4 |
| B | 12288 | 2 | 12288 | off | 4 |
| C | 24576 | 2 | 12288 | off | 4 |

Artifacts: `/home/don/llms/models/research/radiance/a-b-102/` (`arm-{A,B,C}[-exact].yaml`,
`run_all102.sh`, `run_window2.sh`, `exact_probe.py`, `decode.py`, `*-exact.json`,
`*-decode.json`, `arm-*.log`, `*-arena.txt`, `window.log`, `window2.log`).

## Per-arm results

Timing = 16-token greedy request on the same fixed spec-OFF prompt as 101/100
(`exact_probe.py`, no timestamp salt, `cached_tokens: 0`), `max_tokens=16` spec-OFF
(`num-speculative-tokens: 0`); decode = 3× 48-token greedy reps on the normal daily-like
config (`num-speculative-tokens: 5`, same prompt as 89b/98: "Write a clear 48-word paragraph
about how a bicycle derailleur shifts gears.").

| arm | config | 22k prompt (19 213 tok) | 130k prompt (130 013 tok) | 48-token decode (median) | text_sha256 22k/130k | `:8011` health |
|---|---|---:|---:|---:|---|---|
| A base | 6144, no span | 4099.1 ms | 30649.0 ms | 57.727 tok/s | `ff4bad565851cbeb…` / same | ok, resident |
| **B** | **12288 + span 2** | **3775.6 ms** | **26861.5 ms** | **46.012 tok/s** | `ff4bad565851cbeb…` / same | ok, resident |
| C | 24576 + span 2 | 7739.4 ms | 45419.6 ms | 34.843 tok/s | `ff4bad565851cbeb…` / same | ok, resident |

Deltas vs A (paired same-window baseline `eA2`; B and C each paired with it):

| metric | A → B | A → C |
|---|---:|---:|
| 22k cold prompt | 4099.1 → 3775.6 ms (**−7.89 %**) | 4099.1 → 7739.4 ms (+88.81 %) |
| 130k cold prompt | 30649.0 → 26861.5 ms (**−12.36 %**, −3787.5 ms) | 30649.0 → 45419.6 ms (+48.19 %) |
| 48-token decode | 57.727 → 46.012 tok/s (−20.29 %) | 57.727 → 34.843 tok/s (−39.64 %) |

B was measured twice (window 1 and window 2): 22k `3775.8 / 3775.6 ms`,
130k `26861.5 / 26882.1 ms`, decode median `45.863 / 46.012 tok/s` — repeatable. A was
measured in window 2 (`4099.1 / 30649.0 ms`, decode `57.727`; window 1 decode `57.547`);
101's x101base-exact on the same prompt was `4092.5 / 30582.9 ms`.

### Exactness (spec-OFF, fixed prompts, `cached_tokens: 0`)

| arm | 22k `req_sha256` | 130k `req_sha256` | 22k/130k `text_sha256` |
|---|---|---|---|
| A | `df50bee4064659e3…` | `0abe58c8d915ea25…` | `ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6` |
| B | identical | identical | identical |
| C | identical | identical | identical |

Both request hashes and both output hashes match the 99/100/101 windows exactly; no arm
changes a single output token.

### Arena / VRAM / boot lines

| arm | activation arena (per card) | weights pool /rank | host experts /rank | weights-from-disk /rank | prefill ring | held /card |
|---|---:|---:|---:|---:|---|---:|
| A | 4.18 GiB (plan 3.20) | 25034 MiB | 15.40 GiB | none | two ~0.49 GiB buffers | 30.65 GiB |
| **B** | **5.80 GiB (plan 5.80)** | **21533 MiB** | **16.67 GiB** | **690 MiB–1.31 GiB** | none (host pool full) | 30.13 GiB |
| C | 11.00 GiB (plan 11.00) | 14530 MiB | 16.65 GiB | 8.11–8.75 GiB | none | 29.09 GiB |

No arm OOMs at startup or during the 130k prompt; all boot to `resident` on `:8011` with
`/health` `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`. The larger chunk
enlarges the per-step activation arena linearly (4.18 → 5.80 → 11.00 GiB/card), which shrinks
the VRAM expert pool and pushes experts/weights to host (and for C, 8+ GiB/rank to disk) —
that is why B's decode is ~20 % slower and C is much slower than A on every metric.

Engine geometry notes (from the arm logs):
- B logs `--prefill-span 2 does nothing: --max-num-batched-tokens 12288 holds one checkpoint
  interval of 12288 tokens, and a span of 2 needs 24576`, i.e. at `max_tok == interval == 12288`
  the span flag is a no-op and **B's win is the chunk doubling itself** (12 288-row chunks vs
  6 144-row chunks: 2 vs 4 chunks for 22k, 11 vs 22 for 130k).
- C is the only arm where `prefill-span` actually spans (`a prefill alone in its step spans up
  to 2 intervals from its second interval on; every other step is planned at 12288 tokens`),
  and it is slower: the 11 GiB arena costs ~8.1 GiB/rank of on-demand weight reads.

## Verdict

**Promote B** (`max-num-batched-tokens: 12288`, `prefill-span: 2`, `checkpoint-interval: 12288`).
It is exact (hashes identical), smoke clean (boots, resident, generation completes, no OOM)
and passes the e2e bar with room: **−12.36 %** on the 130k cold prompt and **−7.89 %** on 22k.
C is rejected (both prompts slower, decode −39.6 %). The 48-token decode cost of B (−20.3 %,
57.7 → 46.0 tok/s) is recorded as the tradeoff of the 5.80 GiB arena / smaller VRAM expert
pool; on a daily dominated by cold long prompts it is within the promotion rule (which guards
22k prompt regression only), and it is cheaply reversible via the old freeze.

### Promotion — 2026-12-28 21:18

- Freeze: `ds41-1214-v2130-prefill-chunk-20261228` = `cp -a` of
  `ds41-1214-v2130-indexer-block-20261228` (same `radiance` sha256
  `b06288a274bdc2d39d3d330719038cc7f1f1e26028e565766c905374fa37e57c`, 26,398,456 B, same
  `home/`); only `daily-host.yaml` changed (`max-num-batched-tokens: 12288`,
  `prefill-span: 2` added, comment updated). `PROVENANCE.json` (`parentFreeze`/`rollback`
  plus `promotion102` block) and `MANIFEST` (PROMOTED 2026-12-28 section) updated.
- `CURRENT` → `ds41-1214-v2130-prefill-chunk-20261228`; old freeze untouched as rollback.
- Daily restarted via `serve-ds41.sh` (watchdog timer paused for the restart, then started):
  `READY 21:18:32 … :8010 in 25s`; `/health` ok resident; keyless `/v1/models` resident;
  `answer_check.py` `OK` / `391` PASS; pid exe under the new freeze dir; `oom_score_adj -900`;
  `serve-watchdog.timer` active/enabled; serve log shows
  `chunk geometry: quantum 16 …, checkpoint interval 12288, max_tok 12288 -> prefill chunks of
  at most 12288` and `W --prefill-span 2 does nothing …` (expected for B).
- No GPU reset in the window (dmesg last reset Dec 19).

## Window notes

- Window order: `window-down.sh` (stop `serve-watchdog.timer`, drain `:8010`, wait no
  `radiance` process, VRAM < 8 GiB, MemAvailable ≥ 70 GiB) → arms on `:8011` → `stop-arm.sh`
  between arms → `restore-daily.sh` (restore `:8010`, answer check, timer back).
- Arm A's first exact boot failed because the spec-OFF yaml kept `draft-expert-placement: host`
  with `num-speculative-tokens: 0` (`E --draft-expert-placement host: this model declares no
  draft head with routed experts`); the exact yamls drop that line like 101's `arm-exact.yaml`.
  Because the baseline exact was then missing, the automatic rule ran C in window 1 as well;
  window 2 re-ran paired A exact + A decode + B exact + B decode (numbers above).
- `prefill` timings are wall time of the 16-token exact probe (prompt time dominates; the same
  request shape as 101's `exact_probe.py`), decode tps is `completion_tokens / wall_s` over 3
  reps (same as 89b/98). No profiler was used; no gauntlet quality run was requested for this
  config-only window.
- Daily `:8010` was down only inside the windows; Mac daily `:8000` untouched.

## Gate

`radiance-1214-hip` recipe, `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate
radiance-1214-hip --repo "$PWD" --json`, run on the final tip (no engine/code changes; the
only diff is this report, `MEMORY.md` and the task `Result`):

```text
Result (`rc=0`): `verdict: pass`, `status: passed`, `recipe: radiance-1214-hip`,
configure 467 ms exit 0, build 381,495 ms exit 0 (fresh out-of-tree-ish build of the
gfx1201 target), total 381,962 ms.

**Gate digest: `e044b656d1c6143c` — passed.**
```

## Files touched

- `docs/reports/102-prefill-span.md`
- `MEMORY.md`
- `tasks/102-prefill-span.md`
