# 166 — 8-stream TTFT tail: the 50 s is the 4-slot queue, not prefill (NO-CHANGE)

**Base** `main` @ `176d77b7` · **Branch** `night/166-ttft-tail` · **Verdict: NO-CHANGE with map + A/B**
(the 50 s tail is slot admission at `max-num-seqs: 4`, 97 % of TTFT is queue wait, prefill is
0.42 s; chunked prefill is already on and is irrelevant to BB's short-prompt concurrency corpus;
no engine/config change, no kernel change, kbench untouched.)

## What was measured

- **Traffic.** `tools/probe_l8_ttft.py` replays BetterBench's exact `concurrency_sweep` (the
  29-prompt `v1` corpus in its own order, `[bb:<nonce>] ` salt, per-prompt `max_tokens`,
  T=0.7/top_p 0.95/top_k 20, 48 requests, N=8 closed-loop clients, next request starts when one
  finishes). That corpus has **33–163 prompt tokens** and `max_tokens` **120–900** — the brief's
  "~4k-token prompts, 128 tokens each" is not BB's concurrency traffic (the rc3-cand L8 p50
  14.48 s / p99 50.40 s reproduces only on the `v1` corpus; this build: 15.21 / 47.74 and
  15.14 / 53.96 in two reps). A second tiny probe, `tools/probe_4k.py`, covers the brief's
  shape (8 parallel closed-loop, ~3989-token prompts, max_tokens 128, greedy) as an extended
  arm below.
- **Serve.** Mac `hlabs@192.168.1.165`, quiet `:8020` built from this worktree (`scripts/mac/
  mac-build.sh`, binary == daily `main 176d77b7`), config a copy of `deploy/mac/mac-daily.yaml`
  (port 8020, `max-num-seqs: 4`, `max-num-batched-tokens: 6144`, `busy-prefill-chunk: 3072`,
  `prefill-interleave auto:0.25`). Daily `:8000` was stopped for the whole window and left down;
  `:8010` untouched. One fresh boot per arm, one engine at a time, killed by PID between arms.
- **Timings.** Response final-chunk `timings` (engine Sink stamps `t_start_ns`, `t_admitted_ns`,
  `t_first_token_ns`): `ttft_ms` = request received → first token, `prompt_ms` = scheduler
  admitted → first token (prefill), `predicted_ms` = first token → last (decode phase);
  `queue_ms = ttft_ms − prompt_ms`. `tools/probe_l8_ttft.py` records these per request; server
  logs in `~/m166/out/*.log` are kept for the `/req ... done ... ttft=...` lines. Artifacts
  `~/m166/` on the Mac (`out/*.json`, `out/*.log`, `mac-8020*.yaml`, `probe_*.py`).

## Map: where the 50 s sits (BB L8, default arm, 2 reps)

| Measure (ms) | r1 p50 | r1 p90 | r1 p99/max | r2 p50 | r2 p90 | r2 p99/max |
|---|---:|---:|---:|---:|---:|---:|
| TTFT | 15 206 | 33 719 | 47 736 | 15 140 | 32 297 | 53 961 |
| **queue wait** (start → admitted) | 14 717 | 33 306 | **47 322** | 14 818 | 31 839 | **53 542** |
| prefill (admitted → first token) | 427 | 511 | 1 891 | 417 | 488 | 1 907 |
| decode phase (first → last token) | 12 384 | 42 445 | 87 953 | 11 778 | 41 654 | 92 670 |
| per-req decode tok/s | 20.3 | 27.0 | 33.4 | 21.3 | 27.9 | 34.5 |
| aggregate tok/s (wall s) | 59.4 (239.2) | | | 58.6 (250.8) | | |

- **Queue is 97 % of mean TTFT** (16.1 s of 16.6 s) and 99 % of the max (47.3 s of 47.7 s);
  prefill is 0.42 s median and 1.9 s once (the first request's cold prefill). The worst
  requests are all queue; prefill never exceeds 1.9 s:

| idx | prompt | ptok | max_tok | out | queue s | prefill ms | TTFT s | dec tok/s | wall s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | reason-quick | 50 | 150 | 32 | 47.3 | 414 | 47.7 | 16.9 | 49.6 |
| 24 | reason-longform | 62 | 900 | 668 | 42.0 | 411 | 42.4 | 9.1 | 115.9 |
| 27 | summ-tldr | 68 | 120 | 39 | 37.8 | 409 | 38.2 | 16.7 | 40.6 |
| 26 | summ-short-out | 101 | 180 | 73 | 36.2 | 449 | 36.7 | 25.0 | 39.6 |
| 22 | reason-plan-medium | 83 | 600 | 467 | 33.3 | 413 | 33.7 | 19.0 | 58.3 |
| 19 | prose-continue-medium | 67 | 500 | 500 | 25.6 | 463 | 26.1 | 10.1 | 75.7 |
| 36 | edit-refactor-medium | 95 | 500 | 126 | 24.2 | 443 | 24.6 | 25.3 | 29.6 |
| 0 | chat-followup | 94 | 200 | 200 | 23.5 | 443 | 23.9 | 8.3 | 48.0 |

- **Mechanism (per-request timeline).** At t=0 eight requests arrive; four slots admit the
  shortest-prompt four (Throughput); each freed slot admits the oldest aged waiter (FIFO after
  the 5 s aging bound). Service time = prefill + decode phase is highly heterogeneous:
  p50 13.0 s, p90 42.7 s, max 88.2 s, mean 18.0 s — the long-slow families (`prose`/`chat`/
  `reason-longform` decode at 8.3–10.1 tok/s vs p90 27 tok/s; 900 tokens at 9.1 tok/s holds a
  slot for ~93 s). Request #25 arrives at 70.3 s while #18 (843 tokens at 9.6 tok/s, 88 s
  decode) and #19 (500 tokens at 10.1 tok/s, 50 s decode) hold slots; it is admitted at 117.6 s
  after four intervening slot frees → 47.3 s queue; its prefill is 0.41 s. Sum of measured
  service / 4 = 215.8 s (r1) / 223.8 s (r2) vs 239.2 / 250.8 s wall = 89–90 % slot occupancy.
  Closed loop of 8 clients on 4 non-preemptive slots gives the
  Little's-law floor: mean wait ≥ mean service ≈ 18 s, so max TTFT ≥ mean TTFT ≥ ~19 s for any
  admission order (159's proof, re-confirmed on the same traffic).
- **Decode phase / first decode.** First token → last token (`predicted_ms`) is p50 12.4 s,
  p90 42.4 s, max 88.0 s; average stream update interval = `predicted_ms/(n_chunks−1)` is
  169.7 ms p50 / 200.1 ms max (~3.4 tokens per update, `n_chunks` 71.5 p50) — normal batched
  speculative decode, no first-decode stall in this traffic. On the 4k/128 probe (prefill
  sharing is active) first-token→second-chunk is p50 129–143 ms, p90 1.8–2.2 s.

## How much each lever moves p99

| Candidate lever | Evidence | Effect on BB L8 p99 (47.7–54.0 s) |
|---|---|---|
| **Chunked prefill** | Already the daily default (`max-num-batched-tokens` 6144, `busy-prefill-chunk` 3072, `prefill-interleave auto:0.25`). BB prompts are 33–163 tok and fit one step chunk; even zero prefill leaves ≥47 s of queue. A/B default vs `busy-prefill-chunk: off` (below): p99 50.9 vs 48.8 s avg of 2 reps (noise), prefill p50 417–427 ms both. | **≈0 s** (within arrival-phase noise, ±3 s) |
| **Slot policy (aging/priority)** | Replay of the measured 48 service times through a closed-loop 8-client/4-slot simulator: FIFO/5 s aging p99 48.8 s; cost=`max_tokens` + 5 s aging 46.9 s; aging 30 s + `max_tokens` 43.4 s; oracle output-length order + 20 s aging 38.9 s. The mean-wait floor (~18 s) plus service p90 42.7 s makes p99 ≤25 s unreachable without preemption (which pauses running decodes and lowers per-request decode) or more slots. | **~2–9 s best**, not enough for the 25 s bar |
| **8 slots (M=32)** | 159 measured L8 at `max-num-seqs: 8`: TTFT p50 0.98 s / max 2.80 s, but per-req decode p50 12.0 vs 20.2 tok/s (**−40 %**) and then `libref ref_ngram_ids` refuses `M=32` (shape not served). Raising slots without fixing the M=32 band crashes and misses the decode bar. | TTFT would hit 10 s, but **decode −40 %** |

**Verdict:** NO-CHANGE. The 50 s tail is inherent 4-slot backlog at ~59 tok/s aggregate decode
with slow-decode families holding slots 60–116 s. The only lever that reaches L8 p99 ≤25 s is
8 slots (plus fixing `ref_ngram_ids` M=32 and recovering the per-req decode loss) — out of this
slice; chunked prefill is already on and moves the BB tail by ~0.

## A/B quiet `:8020`, same build/test, 2 reps each (daily `:8000` down)

Arm D (default): `deploy/mac/mac-daily.yaml` copy, `busy-prefill-chunk: 3072`,
`prefill-interleave auto:0.25`. Arm F (flag off / rollback knob): same copy with
`busy-prefill-chunk: off` (a prefill chunk takes every token the step has left; BB prompts fit
one chunk, so chunk sharing is off). One fresh boot per arm, `:8020` killed by PID between arms.

### BB L8 exact traffic (48 req, 8 clients, T=0.7) — primary

| Metric | D r1 | D r2 | F r1 | F r2 |
|---|---:|---:|---:|---:|
| TTFT p50 ms | 15 206 | 15 140 | 14 228 | 14 932 |
| TTFT p90 ms | 33 719 | 32 297 | 28 709 | 31 165 |
| TTFT p99 / max ms | 47 736 | 53 961 | 47 761 | 49 789 |
| queue p50 / p99 ms | 14 717 / 47 322 | 14 818 / 53 542 | 13 774 / 47 345 | 14 530 / 49 394 |
| prefill p50 / p99 ms | 427 / 1 891 | 417 / 1 907 | 416 / 1 980 | 417 / 513 |
| decode tok/s p50 / mean | 20.26 / 20.11 | 21.28 / 20.32 | 20.58 / 20.60 | 20.94 / 20.75 |
| aggregate tok/s | 59.4 | 58.6 | 59.9 | 60.2 |
| ok / wall s | 48/48 / 239.2 | 48/48 / 250.8 | 48/48 / 236.3 | 48/48 / 246.2 |

- Paired 2-rep averages: TTFT p50 **15.17 → 14.58 s**, p99 **50.85 → 48.78 s** (both inside
  the 41–54 s arrival/draft noise seen in 159 and here), prefill 417–427 ms → 416–417 ms,
  per-req decode p50 **20.77 → 20.76 tok/s** (identical), aggregate 59.0 → 60.05 tok/s.
  Chunked prefill on/off does not move the BB L8 tail. Outputs coherent 48/48 in both arms
  (all `stop`/`length`, non-empty), no errors, no crash.

### Brief-shape arm: 16 req, 8 clients, 3988-token prompts, max_tokens 128, greedy seed 0

| Metric | D r1 | D r2 | F r1 | F r2 |
|---|---:|---:|---:|---:|
| TTFT p50 ms | 17 130 | 16 136 | 13 785 | 13 433 |
| TTFT p99 / max ms | 21 249 | 24 403 | 19 628 | 19 399 |
| prefill p50 / p99 ms | 5 285 / 8 788 | 4 175 / 9 305 | 1 920 / 5 844 | 1 922 / 6 001 |
| queue p50 / p99 ms | 12 371 / 15 171 | 12 968 / 20 196 | 11 870 / 17 706 | 11 511 / 17 471 |
| decode tok/s p50 / mean | 10.3 / 11.6 | 9.1 / 10.4 | 7.6 / 9.4 | 7.6 / 9.5 |
| aggregate tok/s | 22.2 | 21.9 | 24.9 | 24.3 |
| ok / wall s | 16/16 / 49.4 | 16/16 / 52.6 | 16/16 / 46.5 | 16/16 / 45.3 |

- On long prompts the existing chunked-prefill default is **the better decode tradeoff**: 3989-token
  prompts share mixed steps in 3072-token chunks, giving prefill p50 4.2–5.3 s but per-req decode
  p50 9.1–10.3 tok/s; with sharing off a whole prompt takes the step (prefill p50 1.92 s,
  TTFT p99 19.4–19.6 s vs 21.2–24.4 s) but decode stalls behind each chunk (decode p50 7.6 tok/s,
  −20–26 %). Outputs stopped early (`max_tokens` 128; completion p50 71–74 tokens, both arms).
  This arm's TTFT p99 is already ≤25 s at 4 slots; the BB L8 bar is the short-prompt corpus above.

### Single-stream controls and md5

| Check (single stream, greedy) | Default | Off | Δ |
|---|---:|---:|---:|
| 3989-tok prompt prefill p50 (warm) ms | 1 657.1 | 1 661.3 | +0.25 % |
| 8255-tok prompt (spans 6144 chunks) prefill ms | 2 983.3 | 2 986.2 | +0.10 % |
| 3989-tok / 256-tok decode tok/s | 54.18 / 54.66 | 54.67 / 54.65 | +0.9 % / −0.0 % |
| 8255-tok cold greedy md5 (16 tok) | `571b0ff96577abc8a342ac22b5fc405c` | `571b0ff96577abc8a342ac22b5fc405c` | **identical** |
| 3989-tok cold greedy md5 (8 tok) | `413716e7119b1191324785bfa29a6d7b` | `413716e7119b1191324785bfa29a6d7b` | **identical** |
| 3989-tok cold greedy md5 (256 tok) | `aa98e819c1ecfc9172c6d352f0ec7ed8` | `aa98e819c1ecfc9172c6d352f0ec7ed8` | **identical** |

- Single-stream prefill and decode are within ±1 % (bar ±2 %). The 8255-token prompt crosses the
  6144-token prefill chunk boundary (chunks 6144 + 2111) and its cold greedy output is
  md5-identical with chunk sharing off vs default — chunked prefill preserves the math.
  (Repeated identical prompts that hit the prefix cache can drift on greedy output in this build,
  pre-existing prefix-resume/spec near-tie behaviour; the md5 proof uses cold prompts on fresh
  boots. Concurrent greedy outputs are batch-shape dependent as noted in 149/151/158.)
- First-rep cold 3989 prefill was 3 143.7 ms in D vs 1 665.7 ms in F: first-touch/variance on the
  first request of that prompt shape (warm reps agree 1 657.1 vs 1 661.3; the 8255 cold reps agree
  2 983 vs 2 986).

## Verdict / files

- **Attribution:** the L8 50 s tail is **queue wait** for 4 slots (`max-num-seqs: 4`), not prefill
  blocking and not the verify band; queue p50 14.7 s / p99 47.3 s vs prefill p50 0.42 s / max
  1.9 s. Service-time heterogeneity (p50 13.0 s, max 88.2 s; slow prose/reason families at
  8.3–10.1 tok/s) sets the 4-slot backlog; 8 slots would hit TTFT but costs −40 % per-req decode
  and crashes on `ref_ngram_ids` M=32.
- **Lever:** none needed/landed — chunked prefill is already the daily default and A/B-off vs
  default moves BB L8 p99 by ~2 s noise; the 4k/128 extended arm confirms chunk sharing trades
  prefill latency for per-req decode (default is the safer decode setting). **NO-CHANGE**.
- **Files:** `docs/reports/166-ttft-tail.md` (this), `tools/probe_4k.py` (the brief-shape probe;
  `tools/probe_l8_ttft.py` already committed by 159), task Result and one MEMORY line. No engine,
  kernel, config or yaml change; kbench untouched (no kernel change). Artifacts `~/m166/` on Mac;
  `:8020` killed by PID, `:8000` daily left down (parent restarts), `:8010` untouched; no merge.
- **Gate / push:** `radiance-mac` **PASS `9b6486702b8aa730`** on `6dbd0802` (build-host after the
  ccache `__FILE__` trap rebuilt `text_test`/`quant_test`/`recipe_test` `.o` with
  `CCACHE_DISABLE=1`; build-mac 5.3 s, smoke-mac `radiance-on-mac-ok`); docs-only follow-up
  re-gated **`580864b05aa57ebe` PASS** on `f7ae7227` (the final tip); fork `night/166-ttft-tail`
  pushed (no `-f`), no merge.
