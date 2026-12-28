# 163 — decode: cut the ~19 ms serial-encoder dispatch drain (true concurrency or fuse small kernels)

**Status:** ready · **Size:** M/L · **Base:** `main` @ `70433cb2` · **Branch:** `night/163-decode-barriers`

## What (from 162's map)

Unprofiled M=4 verify step ≈ 44 ms GPU span = **~25 ms kernels + ~19 ms serial-encoder dispatch
drain (~20 µs/launch on big grids; ~808 launches)**. 162 tried `MTLDispatchTypeConcurrent` +
a `memoryBarrier` after every dispatch: 48.07 → 46.70 ms (**−2.8 %**) — coherent but below the
+5 % bar; barrierless concurrent hangs (Metal does not hazard-track buffers; `mix_cnt_buf`,
attn SGMM counters race). Dropping the route-count blits: −0.7 %. Daily decode today 61.6 tok/s;
70 needs step 48 → 42 ms.

## Pick one lever (the 162 report has the details)

1. **Dependency-aware concurrency:** `haz_note` + `rad_kernel_concurrent` already track per-op
   buffer read/write ranges — use them to emit `memoryBarrier` only between conflicting ops
   instead of after every dispatch, and keep independent ops concurrent
   (`MTLDispatchTypeConcurrent`). Plugin per-stream scratch (e.g. `mix_cnt_buf`) must be opaque
   to the hazard tracker or treated as write-conflict. A −2.8 % result WITH a barrier per op
   suggests the barriers, not the concurrency, ate the win: measure a barrier count and try
   grouping (e.g. concurrent within a layer, serial across layers) to see the ceiling first.
2. **Fuse small kernels** to cut launch count: rope+attn, logits+sample, or the other 1–2 ms
   leaves (logits 1.7, rope 1.7, gemm_nt_ggml 1.6, drafter moe_q 1.6) — each fused pair removes
   56 × 1 launches. Check whether the existing op-schema/fusion path (see the 148/160 dense NAX
   levers and mlp fusion) makes this cheap.

## Acceptance

- Short attribution first: barrier count / grouping ceiling (one quick arm), then ONE lever.
- Paired quiet `:8020` same build (flag off vs default, doc probe 120 tokens × 3 fresh reps):
  **≥ +5 % decode tok/s** (stretch +10 % ≈ 68), tok/step ±2 %, step ms down, greedy coherent,
  quick quality smoke (4 doc prompts + 1 image) — report what you verified (a different
  schedule is not bit-identical; a fused kernel must pass rec163 kbench + floors).
- Rollback env flag. Report `docs/reports/163-decode-barriers.md`, Result in task, one MEMORY
  line, gate PASS on final tip, push fork `night/163-decode-barriers` (own call, askpass, no -f).
  **No merge.** NO-CHANGE with the measured ceiling is valid at 80 min.

**Result (bar met — paired +5.14 % median; +5.07/+5.14/+5.15 % per rep):**

- **Attribution (same build, quiet `:8020`, `RADIANCE_LAUNCH_PROBE=1`):** `MTLDispatchTypeConcurrent`
  + barrier per dispatch (`RADIANCE_DEC_CONC=2`) is **−0.80 % tok/s** vs the serial encoder
  (step 48.16 → 48.56 ms) — an explicit `memoryBarrier` costs more than serial dispatch type, so
  162's test-only −2.8 % arm did not reproduce; the win is only in dispatches that need no
  barrier. Range-aware barriers cut verify-pass barriers **844 → 664** (808 launched + 36
  indirect GEMV dispatches; pass1 117 → 98, pass−1 10 → 8), ~13 µs per avoided barrier.
  `RADIANCE_HAZ_DUMP=1`: 806 ops/pass, 614 op_hazard barriers + 50 intra/scratch, 121 opaque
  (`mhc_post_collapse_rmsnorm_fold` 77, `ds41_attn_sparse_sink_fold` 40, `mhc_mix` 3, fold 1).
  Every scheduled barrier is a real operand clash (rmsnorm←gemm_nt_ggml2, rope←rmsnorm,
  ggml8←attn_fold, gemm_nt_f32←fold, router←f32, scatter←router, gated←scatter, down←gated,
  gather←down); unbarred dispatches are only the true branches (kv_f∥q_b+rope, shared∥routed
  gate_up, shared∥routed down, post/cast/gemv). Un-opaquing the 3 stateful rows after noting
  `mix_cnt_buf` cut only 3 barriers (664 → 661), so their barriers were true clashes: **ceiling =
  this op graph/issue order (~5 % step)**. Step timing: draft 45.43 → 43.15 ms (−2.28 ms GPU),
  ahead 2.36 → 2.47 ms (+0.11 ms host), total 48.24 → 45.91 ms.
- **Lever (landed, default on, rollback `RADIANCE_DEC_CONC=0`):** core `haz_ranges()` shared by
  tape `haz_note` and new `haz_live` (schema-role operand ranges + scratch; rank-2 fast path)
  → `DeviceBackend::op_hazard` → Metal `MStream` in-flight read/write ranges, concurrent encoder
  `computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent`, `memoryBarrierWithScope:
  MTLBarrierScopeBuffers` only before conflicting dispatches (opaque rows barrier both sides;
  later dispatches of one op barrier; state resets at blit/event/sync so the 41 per-layer route
  blits are the layer group boundary). Plugin per-stream scratch noted exactly via
  `rad_metal_op_range` (moe slot-list/indirect args, dense i8 scratch, dense NAX f32 scratch);
  Metal row table exports `rad_kernel_concurrent` (all stateless rows; `mhc_mix`,
  `mhc_post_collapse`, `attn_sparse_sink*` opaque). Rulers: launch-probe `barriers` counter,
  `RADIANCE_HAZ_DUMP=1`.
- **Paired quiet `:8020` same-build A/B (final build `6333f849`, doc probe 2346 tok greedy 120 ×
  3 fresh reps, cache 0):** off 48.16 / 56.62 tok/s / 2.727 tok/step (medians; step 47.46/48.16/
  48.17) vs dep 45.81 / 59.54 / 2.727 (step 45.17/45.81/45.81) → **paired tok/s +5.07/+5.14/
  +5.15 % (med +5.14 %), block +5.15 %, step −4.82/−4.89/−4.90 %, tok/step Δ 0.00 %**, md5
  identical each rep (97e1e109 / 53010bc8 / 53010bc8; same draft counts). every arm 48.56 /
  56.17 (−0.80 %). Earlier 3-rep runs on intermediate builds: +5.30 / +5.02 / +4.98 % paired.
- **Verified:** greedy coherent; smoke 4 doc prompts + 1 image (`Red`) on final build; no
  kernel/MSL/math change → kbench untouched; gate **41f3bc45412c20f7 PASS** on `6333f849`
  (build-host after ccache `__FILE__` trap rebuild of text/quant/recipe/trigger `.o`, build-mac,
  smoke-mac; `tokenizer_perf_test` load-flaky under CPU-time fallback, passed on re-run); docs
  commit re-gated on final tip. Report `docs/reports/163-decode-barriers.md`; artifacts `~/m163/`
  (`out4/` final A/B + probe + timing); `:8020` killed, `:8000` left down, `:8010` untouched; no
  merge.**

## Harness (same as 155–162)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (rc3 + 162) — stop
  it before serving `:8020`, leave it DOWN at the end (parent restores). Never touch `:8010`.
  One engine at a time; `ps` check first. `RADIANCE_LAUNCH_PROBE=1` / `RADIANCE_METAL_CBTIME=1`
  (162's instrumentation) are your rulers. Build `scripts/mac/mac-build.sh` from the worktree.
  `:8020` from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m163/`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: rebuild only the failing
  text/quant/recipe/trigger `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate.
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/163-decode-barriers` == `rev-parse HEAD`. **Hard stop 110 min.**
