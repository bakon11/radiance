# 168 — 8 slots: fix the M=32 verify band (`ref_ngram_ids`), recover the M=32 decode loss, L8 TTFT ≤ 10 s

**Status:** ready · **Size:** M/L · **Base:** `main` @ `f85491f3` (v2.13.0-rc4 + 167 map) · **Branch:** `night/168-8slots`

## What

RC5 item 2 / RC4's TTFT tail. RC4 daily L8: TTFT p50 16.1 s / p99 49.1 s; 166 map: **97–99 % of
it is queue wait at `max-num-seqs: 4`** (4 slots, 89–90 % occupancy; prefill only 0.43 s p50).
159 measured `max-num-seqs: 8` on the same traffic: **TTFT p50 0.98 s / max 2.80 s**, but
per-req decode p50 12.0 vs 20.2 tok/s (**−40 %**) and then `ref_ngram_ids` (libref host fallback,
`ref_registry.cpp:484`) refuses M=32 ("shape not served"; see 133 for the same op's prior
refusal class). Target: 8 slots with per-req decode ≥ 21 and agg ≥ 58 → L8 TTFT p99 ≤ 10 s.

1. **Fix `ref_ngram_ids` at M=32** first (the hard blocker): find the refusal/shape assumption
   and fix it or the caller; a 1-KB host op must not crash serving.
2. **Map the M=32 decode loss (~30 min):** quiet `:8020`, `max-num-seqs: 8`, the 166 probe traffic
   (L8 × 4k/128 or BB-corpus); with `RADIANCE_LAUNCH_PROBE=1` / `RADIANCE_METAL_CBTIME=1` compare
   the M=32 verify band against M=16: where does the 20 µs/launch / per-layer time jump (bigger
   grids? MoE batch band? attention? barrier count? per-stream slot state)? Say what costs the
   40 % before touching it.
3. **One lever** from the map — candidates: the MoE verify band at T=32 (the old "T>6 shared-weight
   MoE batch" idea), the attention decode tile at M=32, or a shape dispatch that keeps the
   M≤16 fast path and handles M=32 in a second pass. Land only what is safe and measured.

## Bar / acceptance

- `ref_ngram_ids` M=32 fixed (test or repro asserting it), 8 slots stable for a 48-request L8 run
  (no crash/refusal), coherent outputs.
- A/B quiet `:8020` same build, `max-num-seqs: 4` vs `8` (lever on/off): **L8 TTFT p50 ≤ 5 s,
  p99 ≤ 10 s (stretch 25 s if decode still lands at 8), per-req decode ≥ 21 tok/s, agg ≥ 58**
  (if the bar misses, report the honest numbers — a TTFT win with decode −10 % is still a
  candidate, parent decides).
- Single-stream decode/prefill ±2 % vs today (flag off), rollback env flag, rec168 fixtures if
  a kernel changed.
- Report `docs/reports/168-8slots.md`, Result in task, one MEMORY line, gate PASS on final tip,
  push fork `night/168-8slots` (own call, askpass, no -f). **No merge.** NO-CHANGE with the map
  is valid at 80 min. **Careful with MEMORY.md: append ONE line, do not rewrite the file** (167
  truncated it with a rewrite).

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (rc4, main
  `f85491f3`) — stop before serving `:8020`, leave it DOWN at the end (parent restores).
  Never touch `:8010`. Build `scripts/mac/mac-build.sh` from the worktree. `:8020` from a copy of
  `deploy/mac/mac-daily.yaml` (sed port 8020, `max-num-seqs: 8`, radiance-home to
  `build/radiance_home`), script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m168/`.
  The 166 client `tools/probe_4k.py` (in main) is a ready 8-stream probe; BB's concurrency corpus
  shape is 33–163-token prompts with 120–900-token answers (`166-ttft-tail.md` has both).
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if trigger_test/text/quant/recipe
  fails, delete its `.o` under `build-host/tests/CMakeFiles/` and rebuild with
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate (`tokenizer_perf_test` load-flaky).
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/168-8slots` == `rev-parse HEAD`. **Hard stop 110 min.**
