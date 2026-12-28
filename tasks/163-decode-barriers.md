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
