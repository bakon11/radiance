# 118 — prefix cache: why `cache 0` on long prompts (priority)

**Result:** the morning log's `cache 0` on grown prompts has two causes and a third Mac-only
one; the first two are fixed here, the third is a follow-up note. (1) `checkpoint-interval:
12288` is coarser than the turns being sent: `prefix-resume: nearest` can only resume at a
committed checkpoint, so a conversation under 12,288 tokens — or any prefill a client
abort killed before the first 12,288-token boundary — has no snapshot at all. The replay on
`:8020` shows it in the engine's own words: `admit 3: prefix hit of 8388 tokens reuses nothing
-- no snapshot at or below it`, and after an aborted 15,482-token prompt `admit 5: prefix hit
of 6144 tokens reuses nothing -- no snapshot at or below it`; the triggering sentence is
`plan_chunk`'s `checkpoint_pos` sitting only on `checkpoint-interval` boundaries (and a chat's
history end when it lies past a quarter of an interval from one) plus `deepest_ckpt` refusing
anything without a valid snapshot. Setting `checkpoint-interval: 6144` (= one
`max-num-batched-tokens` chunk) makes the first committed prefill chunk of every request leave
a checkpoint: the same grown prompt A2 went `cache 0 → 8368` and the resend of the aborted B
went `cache 0 → 6144` (tables below). (2) The closing log line reported `cache 0` for any request that never produced a token: `Server::timings_of`
skipped `t.cache_n += s.n_cached()` when `t_first_token_ns() < 0` and `Sink::n_cached()` is
only set when a prompt is fully placed (`set_prompt_stats`), so every client-aborted request —
all seven `(cache 0)` lines in the 08:35–09:36 log end `finish=abort gen=0 ttft=-` — printed 0
even when the admission had already served it a prefix hit (`sink_prompt_progress` carried it
only in `progress_cached()`). `Sink::cached_tokens()` now falls back to that admission count
and `timings_of` counts it before the first-token gate: the replay's 3 s abort of a grown
prompt logs `prompt=23431 (cache 8384) gen=0 ttft=- finish=abort` where the old line format
would print `(cache 0)`. (`usage_of` and the timing JSON are untouched: usage still reads
`n_cached()`, and the timings are emitted only when a choice produced a token.) (3) Mac-only, observed once in the replay: while the expert slab's
KV loan is being filled, `engine.cpp` calls `prefix.drop_clean(ceiling)` and
`PrefixCache::drop_stragglers` gives up resident cache entries above the loan mark
(`radiance:kv_dropped_tokens_total{from="vram",why="reserve"} 10602` = 5301 two-token entries;
`prefix cache: 0 entries and 3 snapshot(s) nothing could hit given up`), which is why the
third grown prompt in the same run (A3) found only the shared 10-token head — the next one
(A4) hit `cache 8384` again, so the loan costs at most one chain per server start. Replay
outputs are unchanged (`ok`, `done`, `ok`, `again` in both runs; 5 of 6 battery rows
byte-identical to the Dec 22 golden, `doc` drifts in wording as in 117/112's sessions while
usage/finish match). Gate PASS; branch `night/118-prefix-cache`; no merge.

## The morning log lines

`~/ai/logs/radiance-mac.log`, 08:35–09:36: `prompt=22610 (cache 0)` ×4, `prompt=275289 (cache 0)`
×2, `prompt=275297 (cache 0)`; one hit `prompt=27720 (cache 24272)` at `ttft=7.45s`. Every
`cache 0` line in that window is `finish=abort ... gen=0 ... ttft=-` (client aborts:
29.99–30.02 s, 232.44 s, 300.11 s, 599.64 s and 599.90 s);
the hit is the only line with a `ttft`. The log line is `core/server/server.cpp:1285`
(`req %s done ... prompt=%lld (cache %lld) ...`), fed by `Server::timings_of`:

```
        t.cache_n += s.n_cached() > 0 ? s.n_cached() : s.progress_cached();
```

was, before this slice, `if (tf < 0) continue; ... t.cache_n += s.n_cached();` — cache
counted only after the first token, and `Sink::set_prompt_stats` (the only setter of
`n_cached_`) runs only once the whole prompt is placed. Both are fixed: `sink.h:117`
`cached_tokens()` returns `n_cached() > 0 ? n_cached() : progress_cached()` and
`timings_of` (server.cpp:1183) counts it before the gate.

## Replay on the Mac `:8020` (build of this branch, then of `002a3b3b` for the base)

Config: `prefix-resume: nearest`, no api-key (`#  api-key-env`), `checkpoint-interval: 12288`
(base) vs `6144` (fix), same 140-token `-v` serve, `temperature 0`, `max_tokens 4`; the
abort steps close a raw socket after 12 s / 3 s. Script: `m118/replay118.py`.
`ADMIT` lines are the engine's `scheduler.cpp:2410/2419` debug lines; `done` lines from the
server log. The serve ran at "already held 180.52 GiB" (vs the daily's 142), so walls are
only comparable within this table.

| step | prompt | base cache | fix cache | base wall → fix wall | what the engine said |
|---|---:|---:|---:|---:|---|
| A (cold) | 8387 | 0 | 0 | 17.13 → 17.04 s | `admit 2: prefix hit of 8 tokens reuses nothing` |
| A2 grown | 8400 | **0** | **8368** | 17.13 → 2.26 s | base `admit 3: prefix hit of 8388 tokens reuses nothing -- no snapshot at or below it` / fix `resumes at the snapshot at 8368` |
| B (aborted 12 s) | 15482 | 0 | 0 | — | log `finish=abort … (cache 0) gen=0 ttft=-` |
| B2 = B resend | 15482 | **0** | **6144** | 42.02 → 32.52 s | base `admit 5: prefix hit of 6144 tokens reuses nothing -- no snapshot at or below it` / fix cache 6144 |
| A3 grown | 8413 | 0 | 0 (10-token match) | 17.27 → 17.56 s | fix run only: the loan drop (3) above; `admit 6: prefix hit of 10 tokens reuses nothing` |
| A4 grown from A3 | 8426 | — | **8384** | — | fix run: `cache 8384`, after the loan drop |
| C = grown (A2 + 15k) aborted 3 s | 23431 | log `(cache 0)` | log **`(cache 8384)`** | — | fix run: `finish=abort prompt=23431 (cache 8384) gen=0 ttft=-`, `admit 7: prefix hit of 8402 tokens resumes at the snapshot at 8384` |

Content equality: A `ok`, A2 `done`, B2 `ok`, A3 `again` in both runs (`base.json` / `fix.json`).

## Fix (diff, `a78ae7e3`)

- `core/server/sink.h` — `cached_tokens()`: placed prompt's count, else the admission's
  progress count. "Placed" is `n_prompt() > 0`, not `n_cached() > 0`: a prompt that placed
  with a legitimate zero hit keeps 0 even if a recompute after preemption reports a progress
  hit.
- `core/server/server.cpp` — `timings_of` accumulates `cache_n` before the first-token gate;
  the `done` line prints `t.cache_n` (not `t.valid ? t.cache_n : 0`).
- `core/server/oai.h` — `TimingsOut::valid` comment updated.
- `tests/server_test.cpp` — `a_sink_reports_the_admissions_hit_before_the_prompt_places`
  (6 checks, including the placed-zero-hit + nonzero-progress case; `rad_suite_server` 591516 checks / 472 cases, `rad_suite_sched` 568993 / 443).
- `deploy/mac/mac-daily.yaml:35` — `checkpoint-interval: 6144` (one chunk; api-key-env stays
  commented, `prefix-resume: nearest` unchanged).

## Battery / no regression

`~/mac_battery.py http://127.0.0.1:8020` on the fixed server: 29x37, haiku, 17x23, hello,
code are byte-identical to `~/mac_battery.json` (Dec 22); `doc` (2337 + 128) differs only in
wording from the start of its second bullet — the per-server-session `doc` drift 117 and 112
recorded — same `finish=length`, same usage, `cached_tokens: 0`. No timing claim is made
from that battery (the serve was at held-180 state, and the 29x37 row was still re-warming
the slab after the loan).

## Caveats / follow-ups

- `checkpoint-interval: 6144` doubles checkpoint writes for long prefills (one 6.33 MiB
  linear/window snapshot per chunk). The auto slot count follows the interval: 36 slots /
  227.96 MiB pinned host at 12288 → **40 slots / 253.28 MiB** at 6144 (geometric-backoff keeps
  9 per 409600-token session instead of 8, plus one for a running turn).
- The loan drop (3) is not a bug of this slice's claim; on a restarted server the first
  conversation's chain can be handed to the slab once and the next grown turn will miss.
  Worth a look if early-turn misses persist on the daily: `engine.cpp:3917` `drop_clean`
  drops "clean" entries without waiting for their host writeback; a host copy would make the
  later turn restore instead of recompute.

## Gate

Review fixes gated: `2358a5a656126b23` **PASS** on `1fb05939` (build-host 90.1 s,
build-mac 36.8 s, smoke-mac `radiance-on-mac-ok`).

`a95d591c31b346f4` **PASS** on `473f6669`: build-host 21.7 s (201 + 196 ctest cases, one
skipped `declare_matrix_test`), build-mac 5.5 s, smoke-mac `radiance-on-mac-ok`. (The first
run was cut mid-gate by the repo move to `/home/don/llms/models/research/radiance-mac`; the
build-host CMake cache path was rewritten, then PASS. `CCACHE_DISABLE=1` used as in 117 to
avoid the text/quant/recipe `__FILE__` failures.) Gate env: `CCACHE_BASEDIR=$PWD
CCACHE_NOHASHDIR=1`.

## Artifacts

`~/.hermes/cache/scratch/m118/`: `replay118.py`, `base.json`, `fix.json`, `a4.json`,
`base.log`, `fix.log`, `fix.metrics.txt`, `battery_fix.json`, `base_mac_battery.json`,
`build_base.log`, `build_fix.log`.
