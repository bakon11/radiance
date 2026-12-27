# 153 — concurrency: batch-shared decode step + chunked-prefill fairness

**Status:** open · **Size:** XL · **Base:** `mac/metal` @ `21e556af` (rebase before Mac turn) · **Branch:** `night/153-concurrency`

## What

RC1 BetterBench quick on the Mac daily (`:8000`, `DeepSeek-V4.1-Flash`, spec ON) — concurrency
sweep, aggregate tok/s by stream count:

| level | aggregate t/s | TTFT p50 | per-req decode t/s (med) |
|--:|--:|--:|--:|
| 1 | 44.3 | 388 ms | 60.8 |
| 2 | 39.4 | 494 ms | 25.1 |
| 4 | 39.8 | 856 ms | 12.9 |
| 8 | 39.7 | 9 821 ms | 12.8 |

**Aggregate is flat: adding a stream costs ~a full step** (per-req halves per doubling). Level-8
TTFT p50 9.8 s is queueing behind whole prompts (no prefill chunk inside a decode step batch).
Single-stream RC1 is fine (55.5 tok/s); batching buys nothing today.

Research (rc2-roadmap): llama.cpp issue **#29335** — Metal batched long-seq decode collapses
(ms/pass 39 → ~1500 at N=8 @16k; 2×`-np 1` processes 4.6× faster; per-slot KV only −20 %) →
the batched attention path is the suspect, not KV quant. **mlx-serve #1553** — "run a whole
decode batch on the fused mxfp4 MoE" (one weight read for all batch rows), and its "Four chats
at once, much faster — four MTP streams" note. `mlx-serve` #1605: chunked prefill (prefill-chunk
32768) + collectives overlapping.

**Goal: raise aggregate throughput and per-request fairness at N=2/4/8 — target aggregate ≥45
tok/s at 4 streams (stretch ≥60), per-req ≥30 at 4 (from 12.9), TTFT p50 at 8 streams ≤3 s
(from 9.8 s). Profile first: name where the step time goes at batch 2/4/8 (per-seq pass, MoE
rows, attn). Then ONE structural lever — batch-shared decode step (all sequences' rows share one
dense/MoE weight read, like the single-seq verify band) and/or prefill-chunk interleaving so
decode steps are not blocked behind 100k prefills.**

## How

1. Quiet `:8020` profile of a **batch decode step**: reproduce the sweep at small scale (2/4/8
   concurrent short requests with `ignore_eos`/`max_tokens` small; reuse the unique-prompt trick
   from llama.cpp #29335 so prefix cache cannot hit): per-op family table per step at each N,
   and `profile-ops` at N=4 + N=8. Read the scheduler code (`arch/deepseek41` step loop / server
   batch builder): does a step run all sequences' rows in one op, or N loops?
2. Name the root cause with numbers (e.g. MoE re-reads weights per seq; attention per seq;
   prefill chunks hog the loop and stall decode TTFT).
3. Implement the smallest version of the fix (env rollback knob, default on): batch-shared row
   ops for the decode batch and/or chunked prefill fairness (cap prefill chunk per loop, let
   decode run between). Bit-identical per-sequence outputs (batching should not change a
   sequence's arithmetic — exactness owed per seq at N=2/4).
4. Bench with BetterBench concurrency sweep **on :8020** (the tool: `~/llms/vendor/betterbench`,
   `.venv/bin/python -m betterbench.cli run --no-update-check --endpoint http://<mac>:8020/v1
   --model DeepSeek-V4.1-Flash --quick ...`; background; results at the end) or an equivalent
   sized probe with the same table, base build vs slice build in the same window.
5. kbench floors (`rows_ggml`, `rec78`, `rec91c_attn` 144/144, `m3` 56/56, `rec74 --op index`
   10/10, `rec93b`, `rec97`, `rec113`, `rec116`, `rec121`, `rec140`, `rec141`); report
   `docs/reports/153-concurrency.md`, Result in this file, one MEMORY.md line, gate PASS on
   pushed tip, push `fork night/153-concurrency`, **no merge**.

## Acceptance

- Root cause named with the per-N step profile (family table N=1/2/4/8).
- Aggregate ≥45 tok/s at 4 streams and per-request ≥30 tok/s at 4 (same-window base vs slice);
  8-stream TTFT p50 ≤3 s; single-stream (N=1) not worse than base >2 %; per-sequence outputs
  exact vs base at N=2/4.
- kbench floors; gate PASS on pushed tip; report honest about any level that misses.

## Stretch (not acceptance)

- Aggregate ≥60 at 4 streams; 8-stream aggregate ≥45; N=1 unchanged.

## Harness

- **fact 2035: `:8000` daily DOWN while any `:8020` serves** (stop listener, down whole window,
  restart once at end from `~/ai/src/radiance-mac-daily`:
  `RADIANCE_BIN=$HOME/ai/src/radiance-mac-daily/build/bin/radiance bash scripts/mac/serve-mac-daily.sh 8000`,
  ~50 s, /v1/models + smoke `Reply with exactly: back online.`).
- Serve `:8020`: temp copy of `deploy/mac/mac-daily.yaml`, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\1port: 8020/'`, `~/ai/src/radiance-mac/build/bin/radiance --config <tmp>`
  background, poll /v1/models ≤360 s, kill by PID. Profile: `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`.
- Shared tree `~/ai/src/radiance-mac`; `MAC_SRC=ai/src/radiance-mac bash scripts/mac/mac-build.sh`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows [--report]`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo <worktree>`
  (`__FILE__` trap → `CCACHE_DISABLE=1` text/quant/recipe `.o`).
- **LEASE: poll `/home/don/.hermes/cache/scratch/mac_free_151` (60 s) before ANY Mac work; host
  work first; touch `mac_free_153` when completely done.** Rebase onto mac/metal if the tip moved
  before your Mac turn; abort on conflict, note it. `git push` alone, no `-f`.
- **DEADLINE 06:00 CST 2026-12-27 (hard): report + gate + push by 05:30 CST. If your Mac turn
  starts after 03:30, do the smallest complete lever (batch-shared step or chunked prefill —
  pick ONE) and report; if the flag hasn't arrived by 04:30, note blocked, touch your flag,
  report.**
- Do NOT cite TensorFold. Commit early.

## Result (153) — PARTIAL: one lever landed, targets missed

- **Status:** lever landed, acceptance **missed** on the throughput bars.
- **Root cause:** at N=4 (`T=24` rows in one op) the dense GEMM `gg_gemm_m` has no shared-weight
  band for M 7..63 (only M≤6 `gg_warr_m{2..6}`/`gg_mv_rows`; M≥64 tiles) → `gg_dense` decodes
  the weight per row: `gemm_nt_ggml` 1.19→42.35 ms/step (11×), `logits_gemm_ggml` 1.61→9.92 (6×);
  wave ops gated M 2..6 de-batch (252 calls `N=1024 K=4096` = 8 `attn_output_a` groups);
  `moe_gemm_ggml` 10.8→49.5 (4.6× linear, per-expert reads already slot-grouped by 149).
  Profile: `/tmp/prof153.log` (base tip, `profile-ops: true`, N=1 M=1 27.0 ms/step; N=4 127.1 ms/step).
- **Lever:** `gg_gemm_m` M 7..63 (K≤8192) row-chunked onto the M≤6 shared-band kernels at row
  offsets; rollback `RADIANCE_GG_BATCH=0`; default on; one file `libr4d/r4d_ds41_ggml_metal.mm`.
- **A/B quiet `:8020` (greedy 128-tok unique prompts, `:8000` down, same binary env rollback):**
  N=1 base med 43.55 → 42.7 tok/s (−1.95 %, noise); N=4 per-req med 8.8 → **10.75** (+22 %);
  N=4 aggregate med 32.1 → **39.1** (+21.8 %). (RC1's 12.9/39.8 were temp-0.7 noisy.)
- **Misses:** aggregate ≥45 (39.1), per-req ≥30 (10.75); 8-stream TTFT ≤3 s not re-measured; kbench
  floors not run; outputs not shown bit-identical (gg_warr tree vs gg_dense scalar at M>6).
- **kbench:** rec78 40/40, rec93b 16/16, rec97 4/4, rec113 8/8, rec116 8/8, rec121 8/8,
  rec122 64/64, rec138_fuse 14/14, rec138_pcn_hc3 4/4, rec140 12/12, rec141 14/14,
  rec145_index_gather 80/80; `data/kernels.rkb` 821/824 (same 3 pre-existing); rows_ggml /
  rec91c / m3 / rec74 fixtures not in this tree.
- **Gate/push:** gate **`0bd00228dcc29793` PASS** on `f6873a46` (build-host, build-mac 5.05 s,
  smoke-mac ok); fork `night/153-concurrency` `ls-remote` == `rev-parse` = `f6873a46`; report
  `docs/reports/153-concurrency.md`; `:8020` killed, `:8000` daily restored + smoke `back online.`;
  lease `mac_free_153` touched; **no merge**.
