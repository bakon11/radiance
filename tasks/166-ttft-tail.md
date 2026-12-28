# 166 — 8-stream TTFT tail: map the 50 s, then the smallest safe cut (chunked prefill / slot policy)

**Status:** ready · **Size:** M/L · **Base:** `main` @ `176d77b7` · **Branch:** `night/166-ttft-tail`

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
