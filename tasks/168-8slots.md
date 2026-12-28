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

## Result

Done (bar partially met). Quiet `:8020` on the Mac, same build, BB L8 corpus 48 req, `max-num-seqs`
4 vs 8, lever on/off. **TTFT bar MET, decode bar MISS, stability partial.**

- **Map** (`--profile-ops`, 64-step deltas, ms/step device): L4 M≈16 **109.5** vs L8 M≈32 **220.2**
  (2.0x). Dense `gemm_nt_ggml` 33.8→83.4 (2.47x; `gg_batch` splits M 7..63 into `ceil(M/6)` chunk
  launches at row offsets — 3/call at M=16, 6/call at M=32, each re-reads the whole dense weight);
  MoE `moe_gemm_ggml` gate_up 22.4→42.7 + down 11.4→22.3 (slots ∝ rows, 34→65 ms/step, at the
  expert-weight-bandwidth floor); logits 6.7→13.1; attention 2.5→6.3; drafter MoE 5.6→11.1. Rows per
  seq are fixed (1+n_spec), so per-req decode halves while aggregate stays flat.
- **Lever**: `libr4d/r4d_ds41_ggml_metal.mm` — M 17..63 dense GGML GEMV with N≥16384 and the logits
  head take the tiled prefill kernels (one weight pass a 128-col tile instead of ceil(M/6) chunk
  launches). M≤16 fast path untouched. Rollback `RADIANCE_GG_TILED_M=0`. Dispatch only, no MSL math
  change (no rec168).
- **`ref_ngram_ids` M=32**: fixed-shape geometry passes on this tip (test
  `op_ngram_ids_ds41_verify_m32` added: 7 seqs, M=32, W=8, formula asserted). Added invariant:
  `Scheduler::init` caps `verify_rows_` at `conv_window_entries(d, n_spec) - (conv_width - 2)`.
  The 8-slot refusal is intermittent and still open: at M=18/16 (3 seqs) or M=34 (8 seqs), one
  failure showed a garbled `cu` (engine staging), another refused with a sane `cu` (data-dependent
  check). 4 of 5 48-request L8 runs complete 48/48; one died at step 524.
- **A/B 48 req**: 4 slots (lever inactive): TTFT p50 14.70 / p99 47.59 s, agg 63.0, decode p50 22.71.
  8 slots lever ON: **48/48, TTFT p50 0.926 / p99 2.78 s, agg 74.4, decode p50 13.72** (p90 18.5).
  8 slots lever OFF: TTFT 0.91/2.83, agg 67.9, decode p50 11.69 (2 more reps 12.2/12.2).
  Lever at 8 slots: agg +9.6 %, decode p50 +17 %, TTFT unchanged. Decode −40 % vs 4 slots → per-req
  ≥21 MISS; closing it needs a multi-row shared-weight dense GEMV *and* MoE slot-sharing kernel.
- Report `docs/reports/168-8slots.md`; artifacts `~/m168/`; `:8020` killed, `:8000` left down,
  `:8010` untouched; gate PASS `6bac9a1ee4ba9b79` (code tip) and `ce56f0b8469cf556` (committed tip); no merge.
