# 164 — prefill 2.85k → 3k tok/s: attack attn_sparse_sink (16 % of chunk time) or the int8-MMA moe shapes

**Status:** ready · **Size:** M · **Base:** `main` @ `b005c13d` (rc3 + 162 + 163) · **Branch:** `night/164-prefill-3k`

## What

RC4 item 3 / goal prefill 3k. RC3 BB: 8k 2847, 16k 2798, 32k 2690, 64k 2752 tok/s. 3k needs
**+5.4 % @8k, +7.2 % @16k, +11 % @32k**.

160's profile (per 6444-token chunk, quiet :8020 profiled): moe_gemm_ggml 714 ms (37.1 %),
gemm_nt_ggml 385 ms (20.0 %), **attn_sparse_sink 310 ms (16.1 %)**, mhc_post_collapse 165
(8.6 %, cut ~24 % by 160's wide r2), gemm_nt 102 (5.3 %, cut 93 % by 160 bf16 NAX).
Row bench on 146's q128w moe kernel: 12.15 ms = 9.13 MMA + 3.70 staging (~190 TOPS), dense rows
150–226 TOPS → moe/nt are int8-MMA bound; perfect staging overlap ≤ −8 % prompt. So the two big
families have little headroom; **attn_sparse_sink (310 ms/chunk, 16 %) has never had a tile
lever** — check its shape/mma utilisation first (row bench like 160's bench160.mm against the real
chunk shape), then either tile it wider / raise occupancy / cut its staging, or take one int8
MMA-utilisation item on the moe chunk shapes if attn is already at the bound.

## Bar / acceptance

- One quick profile or row bench confirming the family's headroom (don't guess).
- ONE lever (rollback env flag); paired unprofiled quiet `:8020` A/B same build: **≥ +5 % prompt
  tok/s at 8k AND 16k** (stretch ≥ 3000 tok/s both), decode & 1k unchanged ±2 %, coherent
  outputs, rec164 kbench fixture + ratchets if a kernel changed (bit-exact or bounded rel_l2;
  floor equal base).
- Report `docs/reports/164-prefill-3k.md`, Result in task, one MEMORY line, gate PASS on final
  tip, push fork `night/164-prefill-3k` (own call, askpass, no -f). **No merge.** NO-CHANGE with
  the bench is valid at 80 min.

## Harness (same as 155–163)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP — stop it before
  serving `:8020`, leave it DOWN at the end (parent restores). Never touch `:8010`. One engine at
  a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020` from a copy of
  `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to `build/radiance_home`),
  script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m164/`.
- Note 163 landed: Metal dispatch is now a dependency-aware concurrent encoder by default
  (`RADIANCE_DEC_CONC=0` rollback) — if a profile looks odd, check that flag is not confounding.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: rebuild only the failing
  text/quant/recipe/trigger `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate.
  (`tokenizer_perf_test` is load-flaky on the shared host — re-run before treating it as FAIL.)
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/164-prefill-3k` == `rev-parse HEAD`. **Hard stop 110 min — RC4 cuts at 05:00 CST.**
