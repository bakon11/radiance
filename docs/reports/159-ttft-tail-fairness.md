# 159 — L8 TTFT p99 tail: attribution and the admission wait bound

**Base** `mac/metal` @ `eba007ce` · **Branch** `night/159-ttft-tail-fairness` · **Verdict: starvation fixed, bar corrected**
(L8 TTFT p99/max 126.2 → 49.3 s = **2.6×**; the 10× / max < 10 s bar is
arithmetically unreachable at `max-num-seqs: 4`, proof below. No kernel change, `kbench`
untouched.)

## What was measured

- **Traffic:** `tools/probe_l8_ttft.py` replicates BetterBench's `concurrency_sweep` exactly:
  the 29-prompt v1 corpus in its own order, each prompt salted `[bb:<nonce>] `, its own
  `max_tokens`, T=0.7/top_p 0.95/top_k 20, 48 requests, N clients, the next request starts when
  one finishes. It adds the engine's per-request sink timings from the response's final chunk:
  `timings.ttft_ms` (request received → first token), `timings.prompt_ms` (scheduler admitted →
  first token), so `queue_ms = ttft_ms - prompt_ms`. These are the same `Sink` timestamps
  (`t_start_ns`, `t_admitted_ns`, `t_first_token_ns`) that `--diagnose`'s `RequestTiming` copies
  (`core/diag/diagnose.h` §`RequestTiming`) — the `--diagnose` concurrency point itself skips
  N > `max-num-seqs`, and the daily's `max-num-seqs` is **4** (`deploy/mac/mac-daily.yaml`), so 8
  streams cannot be a diagnose point on the daily config. The HTTP probe is BB's actual traffic.
- **Serve:** quiet `:8020` copy of `deploy/mac/mac-daily.yaml` on the Mac (daily `:8000` stopped
  for the whole window), `max-num-seqs: 4`. Artifacts `~/m159/` (probe JSON/logs, server logs).
- **Base reproduction:** base build L8: TTFT p50 **2.58 s**, p99/max **124.2 s**, aggregate
  **57.2 tok/s**, per-req decode p50 **19.5 tok/s** — BB's 158 run: 2.73 / 125.9 / 59.3 / 20.2.
  Same traffic, same shape.

## Attribution (base, before the fix)

Per-request sink timings over the 48 requests:

| Measure | p50 | p90 | p99 | max | mean |
|---|---:|---:|---:|---:|---:|
| queue (start → admitted) ms | 2206.4 | 95952.3 | 123651.7 | 123651.7 | 17602.2 |
| prefill (admitted → first token) ms | 440.0 | 572.5 | 1964.9 | 1964.9 | 484.7 |
| TTFT (start → first token) ms | 2582.6 | 96441.0 | 124219.5 | 124219.5 | 18086.8 |

**The 100 s waits are queue wait, not prefill.** Prefill is 0.44 s median and 1.96 s at most
(the first request's cold prefill); every slow request spent 0.46–0.57 s in prefill. The five
requests over 50 s:

| # | prompt | prompt tok | max tok | queue s | prefill ms | TTFT s | out tok | decode tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 9 | edit-bigfile-long | 151 | 600 | 123.7 | 567.8 | 124.2 | 155 | 25.8 |
| 0 | chat-followup | 94 | 200 | 121.9 | 472.2 | 122.3 | 200 | 9.7 |
| 7 | edit-refactor-medium | 93 | 500 | 116.1 | 471.4 | 116.5 | 129 | 25.2 |
| 28 | summ-keypoints-medium | 163 | 400 | 99.4 | 572.5 | 100.0 | 135 | 27.9 |
| 26 | summ-short-out | 100 | 180 | 96.0 | 488.7 | 96.4 | 74 | 23.7 |

What they were doing: at t=0 the 8 first requests are waiting; throughput admission
(`SchedPolicy::Throughput`, serving default) ranks them by **prefill left** (`cost`, prompt
tokens minus prefix-cache hit). Every prompt here is short (33–163 tokens), so differences of
10–90 tokens = 0.05–0.15 s of prefill decided order: #3–#6 (57–72 tok) were admitted, while
#0/#7 (93–94 tok) waited. Each freed slot went to whatever **new** arrival had a cheaper prompt
(53–79 tok); #0/#7/#9 (93–163 tok) were overtaken repeatedly until the `sched_max_wait_ms`
aging bound (default **120000 ms**) promoted them at 120 s (queue 110.8–125.7 s in the paired A
arm; 121.9 / 116.1 / 123.7 s in the base arm). #26/#28 arrived mid-run (109.6 / 115.8 s) and
were served when the backlog drained (queue 96.0 / 99.4 s).

<details>
<summary>Full 48-request attribution table (base arm, server sink timings)</summary>

| # | prompt | prompt tok | max tok | queue ms | prefill ms | TTFT ms | out tok | decode tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | chat-followup | 94 | 200 | 121873.5 | 472.2 | 122345.6 | 200 | 9.7 |
| 1 | chat-clarify | 79 | 160 | 13700.7 | 465.7 | 14166.3 | 160 | 10.9 |
| 2 | chat-medium | 85 | 400 | 27744.9 | 498.8 | 28243.7 | 400 | 16.7 |
| 3 | code-gen-medium | 61 | 600 | 3.9 | 1964.9 | 1968.8 | 282 | 24.3 |
| 4 | code-debug-medium | 57 | 600 | 1969.0 | 600.1 | 2569.0 | 361 | 17.9 |
| 5 | code-sql-short | 59 | 300 | 1969.1 | 599.9 | 2569.1 | 259 | 15.6 |
| 6 | code-rust-long | 72 | 800 | 1969.3 | 599.8 | 2569.1 | 800 | 21.1 |
| 7 | edit-refactor-medium | 93 | 500 | 116074.8 | 471.4 | 116546.2 | 129 | 25.2 |
| 8 | edit-searchreplace-short | 62 | 250 | 5852.3 | 438.2 | 6290.5 | 33 | 33.1 |
| 9 | edit-bigfile-long | 151 | 600 | 123651.7 | 567.8 | 124219.5 | 155 | 25.8 |
| 10 | json-extract-short | 68 | 300 | 220.2 | 452.6 | 672.8 | 33 | 30.2 |
| 11 | json-schema-medium | 67 | 450 | 248.1 | 528.3 | 776.4 | 248 | 18.4 |
| 12 | json-transform-medium | 69 | 400 | 247.7 | 528.2 | 775.9 | 55 | 31.5 |
| 13 | json-toolcall-short | 79 | 200 | 270.4 | 478.3 | 748.6 | 39 | 23.0 |
| 14 | math-word-medium | 60 | 500 | 1029.3 | 432.8 | 1462.1 | 443 | 20.0 |
| 15 | math-proof-medium | 33 | 500 | 8450.4 | 346.5 | 8796.9 | 297 | 19.2 |
| 16 | math-arith-short | 39 | 120 | 3598.1 | 403.6 | 4001.7 | 114 | 21.6 |
| 17 | math-multistep-long | 91 | 800 | 5641.4 | 481.7 | 6123.1 | 787 | 20.7 |
| 18 | prose-story-long | 45 | 900 | 5168.4 | 444.3 | 5612.6 | 900 | 9.6 |
| 19 | prose-continue-medium | 67 | 500 | 767.7 | 442.0 | 1209.8 | 500 | 9.7 |
| 20 | prose-style-edit | 75 | 400 | 16635.5 | 418.7 | 17054.3 | 32 | 12.7 |
| 21 | prose-poem-short | 33 | 180 | 194.0 | 327.5 | 521.5 | 142 | 9.4 |
| 22 | reason-plan-medium | 84 | 600 | 35577.9 | 457.9 | 36035.7 | 600 | 15.0 |
| 23 | reason-causal-medium | 56 | 500 | 293.3 | 427.7 | 720.9 | 500 | 13.4 |
| 24 | reason-longform | 61 | 900 | 198.6 | 417.0 | 615.6 | 695 | 9.8 |
| 25 | reason-quick | 50 | 150 | 5565.1 | 399.9 | 5965.0 | 37 | 13.3 |
| 26 | summ-short-out | 100 | 180 | 95952.3 | 488.7 | 96441.0 | 74 | 23.7 |
| 27 | summ-tldr | 69 | 120 | 252.4 | 422.8 | 675.2 | 39 | 16.7 |
| 28 | summ-keypoints-medium | 163 | 400 | 99424.4 | 572.5 | 99996.9 | 135 | 27.9 |
| 29 | chat-followup | 93 | 200 | 47901.8 | 467.2 | 48369.0 | 200 | 8.3 |
| 30 | chat-clarify | 81 | 160 | 1460.5 | 440.0 | 1900.5 | 160 | 16.9 |
| 31 | chat-medium | 84 | 400 | 785.3 | 452.7 | 1238.0 | 400 | 16.7 |
| 32 | code-gen-medium | 61 | 600 | 9075.7 | 395.5 | 9471.2 | 380 | 20.2 |
| 33 | code-debug-medium | 56 | 600 | 334.6 | 412.1 | 746.7 | 334 | 16.6 |
| 34 | code-sql-short | 59 | 300 | 2503.3 | 401.3 | 2904.6 | 222 | 19.8 |
| 35 | code-rust-long | 70 | 800 | 12142.7 | 401.7 | 12544.4 | 800 | 23.6 |
| 36 | edit-refactor-medium | 93 | 500 | 5319.0 | 522.2 | 5841.2 | 91 | 23.8 |
| 37 | edit-searchreplace-short | 64 | 250 | 1083.4 | 413.6 | 1497.1 | 33 | 31.2 |
| 38 | edit-bigfile-long | 151 | 600 | 38823.9 | 515.0 | 39339.0 | 159 | 28.3 |
| 39 | json-extract-short | 68 | 300 | 227.1 | 401.6 | 628.7 | 33 | 31.9 |
| 40 | json-schema-medium | 66 | 450 | 274.5 | 522.3 | 796.7 | 248 | 19.8 |
| 41 | json-transform-medium | 68 | 400 | 4595.2 | 402.3 | 4997.5 | 55 | 33.8 |
| 42 | json-toolcall-short | 78 | 200 | 15851.0 | 432.4 | 16283.4 | 29 | 18.5 |
| 43 | math-word-medium | 60 | 500 | 318.8 | 400.3 | 719.1 | 470 | 19.5 |
| 44 | math-proof-medium | 33 | 500 | 293.1 | 328.1 | 621.2 | 500 | 17.9 |
| 45 | math-arith-short | 36 | 120 | 2206.4 | 376.2 | 2582.6 | 120 | 22.4 |
| 46 | math-multistep-long | 88 | 800 | 5958.1 | 439.2 | 6397.2 | 730 | 24.9 |
| 47 | prose-story-long | 44 | 900 | 1205.8 | 390.3 | 1596.0 | 900 | 19.2 |

</details>

## Root cause and fix

Under the serving default Throughput admission, the only fairness bound is
`--sched-max-wait-ms`, default **120 s**: a request with a slightly longer prompt can be
overtaken by every newly-arriving cheaper prompt for two minutes. Fix (one policy default plus a
rollback env, general to any model):

- `core/rad_core.h`: `sched_max_wait_ms` default `120000` → **`5000`** (5 s). This also drops
  throughput's overdue-preempted wait from 120 s to `max(preempt_wait_ms, 5000)` = 5 s, the same
  as `--preempt-wait-ms`'s documented default.
- `core/config.cpp`: `RADIANCE_SCHED_MAX_WAIT_MS` sets the default when no option/yaml key was
  given (`--sched-max-wait-ms` and the model key `sched-max-wait-ms` still win), reported as
  its source in the startup table. `RADIANCE_SCHED_MAX_WAIT_MS=120000` is the rollback; the
  name joins `diag::env_allowlist` (`core/diag/diagnose.cpp`).
- `core/config.cpp` help text, `docs/GUIDE.md`, `spec.md` §7.1 and a `tests/config_test.cpp`
  case for the env default/override/refusal.
- No kernel change: `kbench` unchanged, no rec159 fixture. Probe script committed under `tools/`.

## Paired quiet `:8020` A/B (same final build, same probe)

Final tip build, one boot per arm, daily `:8000` down. Arm A: `RADIANCE_SCHED_MAX_WAIT_MS=120000`
(old behaviour, startup table shows `--sched-max-wait-ms 120000 [environment
(RADIANCE_SCHED_MAX_WAIT_MS)]`); arm B: default (5000 ms).

| Metric | A: rollback (120000 ms) | B: default (5000 ms) | B vs A |
|---|---:|---:|---:|
| L8 TTFT p50 (ms) | 3706.1 | 15423.6 | +316.2% |
| L8 TTFT p90 (ms) | 99654.3 | 31194.1 | -68.7% |
| L8 TTFT p99 / max (ms) | 126197.3 | 49254.4 | -61.0% |
| L8 queue p50 (ms) | 3307.4 | 15090.5 | +356.3% |
| L8 queue p90 (ms) | 99112.5 | 30748.9 | -69.0% |
| L8 queue p99 / max (ms) | 125688.1 | 48864.6 | -61.1% |
| L8 prefill p50 (ms) | 418.8 | 419.1 | +0.1% |
| L8 prefill p99 (ms) | 1880.0 | 519.0 | -72.4% |
| L8 aggregate tok/s | 57.7 | 58.3 | +0.9% |
| L8 per-req decode p50 / mean (tok/s) | 19.4 / 20.0 | 19.9 / 19.6 | +2.3% / -1.9% |
| L8 ok / wall s | 48/48 / 250.2 | 48/48 / 239.2 | |

- **L8 TTFT p99 cut:** 126.2 s → 49.3 s =
  **2.56×** (base build 124.2 → 49.3 s;
  BB 158 arm 125.9 → same). max < 10 s **missed** — see the floor proof below; the starvation
  tail (120 s cliff) is gone and the remaining tail is the 4-slot backlog (a same-config run
  earlier measured max 41.3 s; the tail moves ±19% with arrival phase).
- **Tradeoff:** at L8 the fixed total queue time is redistributed: median TTFT rises
  3.7 → 15.4 s while p90
  99.7 → 31.2 s and p99
  126.2 → 49.3 s. Average queue wait is unchanged
  (17.3 → 16.4 s); aggregate is within 1%.
- **Controls (before = base build, after = fixed build default; the policy never engages at
  N ≤ 4 because 4 slots fit 4 clients, queue ≈ 0; the probe samples with `seed: null`, so
  per-request decode p50 drifts ±5% run to run — an L2 rerun of the same fixed binary measured
  33.0 then 34.8 tok/s — while aggregate is stable):**

| Point | Measure | Before (base build) | After (default 5000) | Change |
|---|---|---:|---:|---:|
| L1 | TTFT p50 (ms) | 363.9 | 367.4 | +0.9% |
| L1 | TTFT p99 (ms) | 1958.3 | 1960.2 | +0.1% |
| L1 | queue p99 (ms) | 48.5 | 47.2 | -2.7% |
| L1 | prefill p50 (ms) | 358.7 | 363.3 | +1.3% |
| L1 | aggregate tok/s | 45.6 | 45.5 | -0.2% |
| L1 | decode p50 / mean tok/s | 62.2 / 60.7 | 61.7 / 59.9 | -0.8% / -1.4% |
| L2 | TTFT p50 (ms) | 462.4 | 451.7 | -2.3% |
| L2 | TTFT p99 (ms) | 575.9 | 750.9 | +30.4% |
| L2 | queue p99 (ms) | 102.9 | 380.4 | +269.5% |
| L2 | prefill p50 (ms) | 380.5 | 376.2 | -1.1% |
| L2 | aggregate tok/s | 51.1 | 51.1 | +0.1% |
| L2 | decode p50 / mean tok/s | 34.2 / 33.4 | 33.0 / 32.7 | -3.3% / -2.3% |
| L4 | TTFT p50 (ms) | 687.0 | 679.5 | -1.1% |
| L4 | TTFT p99 (ms) | 982.8 | 988.3 | +0.6% |
| L4 | queue p99 (ms) | 411.2 | 400.1 | -2.7% |
| L4 | prefill p50 (ms) | 425.6 | 417.2 | -2.0% |
| L4 | aggregate tok/s | 59.4 | 59.4 | +0.0% |
| L4 | decode p50 / mean tok/s | 19.2 / 20.0 | 20.2 / 20.0 | +5.5% / -0.0% |

- **N=1 single stream** (flat[0] prompt, max_tokens 256, 3 reps): decode p50 30.0 →
  30.1 tok/s (+0.3%), mean 29.9 → 30.1
  (+0.9%); TTFT ~0.38 s both.
- **Outputs coherent, no crash/retry:** 48/48 ok in both arms; 48/48 and
  48/48 finished `stop`/`length` with non-empty text; no errors, no preemptions, one
  engine at a time, `:8020` killed by PID between arms. The L2 TTFT p99 outlier (750.9 vs
  575.9 ms) is the second client arriving after the first's prefill step began (queue 380 ms);
  an L2 rerun of the same binary measured p50 458 ms and a 2.0 s first-step cold prefill after
  idle — step-arrival races, not the admission policy (queue is ≤4 slots at N=2).

## Why `max < 10 s` (≥10× cut) cannot be met at `max-num-seqs: 4`

The brief's "max-num-seqs: 8" is not the daily's value: `deploy/mac/mac-daily.yaml` has
`max-num-seqs: 4` (checked at the base commit; the daily process's config copy also said 4),
and the base probe at 4 slots reproduces BB's L8 numbers exactly. In a closed loop of 8
clients on 4 non-preemptive slots, steady-state utilisation ≤ 1 gives
`wait ≥ service · (8/4 − 1) = service`. Measured: 14 313 output tokens across 48 requests at
~63 tok/s of 4-slot aggregate = **906.0 slot-s (base arm) / 895.9 slot-s (paired A arm),
18.9 / 18.7 s mean service**; therefore **mean queue wait ≥ ~18.7 s** and **max TTFT ≥ mean
TTFT ≥ ~19 s for any admission policy**. Even an oracle scheduler cannot bring max below the
mean. The bar's two halves (≥10× and max < 10 s) both require ≥8 slots.

Raising the daily to `max-num-seqs: 8` is not free either, and would break two acceptance bars:
an L8 probe with `max-num-seqs: 8` on the same build measured per-req decode p50 **12.0 tok/s**
vs 20.2 at 4 slots (**−40%**, outside ±2%) and then died at step 525:
`libref ref_ngram_ids refused op 'ngram_ids' at M=32 [band M<=6144]` (8 streams × 4 verify
rows; `shape this kernel does not serve`), so the daily stays at 4 and this slice leaves that
kernel-shape gap as a note (no kernel change).

## Verdict

- Attribution: **queue wait**, not prefill. Root cause: Throughput admission's prefill-cost
  order with a 120 s aging default — starvation of the few requests whose prompt was 10–90
  tokens longer.
- Fix: default aging bound 120 s → **5 s** + `RADIANCE_SCHED_MAX_WAIT_MS` rollback. General,
  one policy default, no kernel change.
- L8 p99/max: **126.2 → 49.3 s (2.56×)** (base 124.2 s, BB 125.9 s); the 10×/<10 s bar is
  provably unreachable at `max-num-seqs: 4` (mean wait floor ≈ 19 s), the rest of the tail is
  inherent 4-slot backlog. L1/L2/L4 TTFT p50 +0.9 / −2.3 / −1.1 % and aggregate within 0.3 %,
  N=1 decode +0.3 %; per-req decode p50 at L2 −3.3 % and L4 +5.5 % is `seed: null` sampling
  noise (same-binary L2 rerun 33.0 vs 34.8 tok/s), L8 decode p50 +2.3 %; outputs coherent;
  no crash.
