# 166 — 8-stream TTFT tail: map the 50 s, then the smallest safe cut (chunked prefill / slot policy)

**Status:** merged · **Size:** M/L · **Base:** `main` @ `176d77b7` · **Branch:** `night/166-ttft-tail` (NO-CHANGE map+A/B; tip `dc8b71a9`, review merge `2026-12-28T07-…-night-166-ttft-tail`, merged `341e3ed6`, gate `d6e3e8fa0d829195`)

## What

RC4 item 2: with 8 concurrent streams the daily answers the first token in p50 14.5 s / p99
50.3 s / max 50.4 s (BB rc3-cand). 159 set `sched_max_wait_ms` 5 s; its floor proof says ~19 s
at max-num-seqs 4 (slot queue). 8 slots (M=32 verify band) crashes (`ref_ngram_ids`) and drops
per-request decode ~40 % (156/157 notes). Target: **L8 p99 ≤ 10 s, median ≤ 5 s, no per-request
decode loss** (RC3's 21.2 tok/s must not regress > 5 %).

1) **Map first (30 min max):** with a tiny 8-stream client (8 parallel `/v1/chat/completions`,
   ~4k-token prompts, 128 tokens each, against quiet `:8020`), get each request's
   queue-wait / prefill / first-decode time from the server log and say where the 50 s sits:
   is it slot admission (4 slots × waves), prefill blocking decode on a slot, or the verify
   band? Say which of chunked prefill / slot policy / M=32 fix actually moves p99 and by how
   much — one paragraph with numbers.
2) **One lever** if the map shows a safe one, in this order of preference:
   - chunked prefill: split a long prompt's prefill into chunks (e.g. 2048 tok) and interleave
     chunks with decode / other requests' chunks so a new request's first token does not wait
     behind a whole prompt; must not change single-stream prefill throughput (±2 %) or
     greedy outputs (same math, just chunked — verify md5 on a prompt that spans chunks).
   - slot policy: if admission is the wall, a cheap aging/priority tweak (do not raise
     max-num-seqs past 4 unless the M=32 crash is fixed).
   Rollback env flag.
3) **A/B** on quiet `:8020` same build: your 8-stream client arm (flag off vs default, 2 reps),
   reporting p50/p99/max TTFT, aggregate + per-request decode, and single-stream prefill check.

## Bar / acceptance

- Map (must have). Lever only if safe: **L8 p99 ≤ 25 s (stretch ≤ 10 s)**, per-request decode
  within −5 % of 21, single-stream decode & prefill ±2 %, coherent + md5 proof for chunked.
- Report `docs/reports/166-ttft-tail.md`, Result in task, one MEMORY line, gate PASS on final
  tip, push fork `night/166-ttft-tail` (own call, askpass, no -f). **No merge.** NO-CHANGE with
  the map is a fine outcome — RC4 cuts at 05:00 CST.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (main `176d77b7`,
  restored 01:03) — stop before serving `:8020`, leave it DOWN at the end (parent restores).
  Never touch `:8010`. Build `scripts/mac/mac-build.sh` from the worktree. `:8020` from a copy of
  `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to `build/radiance_home`),
  script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m166/`. BB's concurrency suite
  (`~/.betterbench` on the lab box / `llms/research/betterbench`) shows the request shape it
  uses — mirror its prompt length and token count in the tiny client.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if `trigger_test` / `text` /
  `quant` / `recipe` test fails, delete its `.o` under `build-host/tests/CMakeFiles/` and
  rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate
  (`tokenizer_perf_test` is load-flaky — re-run once).
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/166-ttft-tail` == `rev-parse HEAD`. **Hard stop 80 min (02:25 CST)** —
  land the map early rather than a risky lever; RC4 freezes 04:00.

## Result (166) — NO-CHANGE with map + A/B (bar missed: p99 47.7–54.0 s > 25 s)

- **Map (BB exact L8 traffic, quiet `:8020`, default arm, 2 reps):** TTFT p50 15.21/15.14 s,
  p99=max 47.74/53.96 s; **queue wait p50 14.72/14.82 s, p99 47.32/53.54 s**; prefill p50
  0.427/0.417 s (p99 1.89/1.91 s); decode phase (first→last) p50 12.38/11.78 s, p90 42.4/41.7 s,
  p99 88.0/92.7 s; per-req decode p50 20.26/21.28 tok/s; aggregate 59.4/58.6 tok/s.
  **Queue is 97 % of mean TTFT and 99 % of max; prefill never exceeds 1.9 s.** Service time
  = prefill + decode is the tail: p50 13.0 s / p90 42.7 s / max 88.2 s / mean 18.0 s (slow
  prose/chat/reason families decode 8.3–10.1 tok/s vs p90 27; 900 tok at 9.1 tok/s holds a
  slot ~93 s); 4-slot occupancy 89–90 % (sum service/4 215.8/223.8 s of 239.2/250.8 s wall).
  Worst request #25 queues 47.3 s behind #18 (843 tok, 9.6 tok/s) and #19 (500 tok, 10.1 tok/s).
  BB's concurrency corpus is 33–163 prompt tokens / max_tokens 120–900, not the brief's
  "~4k-token prompts, 128 tokens" — rc3-cand L8 14.48/50.40 reproduces on the v1 corpus only.
- **Levers:** chunked prefill is already the daily default (`max-num-batched-tokens` 6144,
  `busy-prefill-chunk` 3072, `prefill-interleave auto:0.25`) and BB prompts fit one chunk;
  A/B default vs `busy-prefill-chunk: off` (2 reps each, one boot/arm, same build) moves p99
  from 50.85 → 48.78 s (noise; prefill 417–427 ms both, per-req decode p50 20.77 vs 20.76,
  agg 59.0 vs 60.05 tok/s) — **≈0 s**. Replay of the measured 48 service times: FIFO/5 s aging
  p99 48.8 s, cost=max_tokens+5 s aging 46.9, age 30 s + max_tokens 43.4, oracle output-length
  order 38.9 s; mean-wait floor ~18 s ⇒ **p99 ≤25 s needs 8 slots or preemption**; 159's
  8-slot run gives TTFT p50 0.98 s but per-req decode 12.0 vs 20.2 (−40 %) and dies on
  `ref_ngram_ids` M=32. **No safe lever lands the bar; NO-CHANGE.**
- **Extended brief-shape arm** (16 req, 8 clients, 3988-token prompts, max 128, greedy seed 0,
  `tools/probe_4k.py`): default TTFT p50 17.13/16.14 s, p99 21.25/24.40 s, prefill p50
  5.28/4.17 s, decode p50 10.3/9.1 tok/s; off p99 19.63/19.40 s, prefill p50 1.92 s, decode
  p50 7.6 tok/s (chunk sharing trades prefill latency for per-req decode; default safer).
- **Single-stream control:** 3989-tok prefill 1 657.1 vs 1 661.3 ms (+0.25 %), 8255-tok
  (spans 6144 chunks) 2 983.3 vs 2 986.2 ms (+0.10 %), decode 54.2–54.7 both (within ±2 %);
  cold greedy md5 identical default vs off: 8255-tok `571b0ff96577abc8a342ac22b5fc405c`,
  3989-tok 8/256-tok `413716e7…` / `aa98e819…` — chunked prefill preserves the math. Outputs
  coherent 48/48 and 16/16 both arms; no errors/crash.
- **Files:** `docs/reports/166-ttft-tail.md`, `tools/probe_4k.py` (new probe; `probe_l8_ttft.py`
  from 159). No engine/kernel/config/yaml change; kbench untouched. Artifacts `~/m166/` on Mac
  and locally (`/home/don/m166/out`); `:8020` killed by PID, `:8000` daily left down (parent
  restarts), `:8010` untouched; **no merge**; fork `night/166-ttft-tail`.
- **Gate:** `radiance-mac` **PASS `9b6486702b8aa730`** on `6dbd0802` (build-host after ccache
  `__FILE__` trap rebuilt text/quant/recipe `.o` with `CCACHE_DISABLE=1`, build-mac, smoke-mac
  ok); docs follow-up re-gated **`580864b05aa57ebe` PASS** on `f7ae7227` (final tip).
