# 164 — prefill 2.85k → 3k tok/s: attack attn_sparse_sink (16 % of chunk time) or the int8-MMA moe shapes

**Status:** merged · **Size:** M · **Base:** `main` @ `b005c13d` (rc3 + 162 + 163) · **Branch:** `night/164-prefill-3k` (partial: +2.5 % < +5 % bar, bit-exact; tip `303b1a67`, review `2026-12-28T07-12-11-310Z-night-164-prefill-3k-1798439656916.json` merge, merged `2ca8f262`, gates `56089b5ede8fe0d2` / `6763baeeeba15bb4` / merge `229f06d25990fb1a`)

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

## Result (bar missed — honest, +2.5 % prompt)

One lever landed: **K=32 tile (`mma_16x32_32`, 16x32x32) for `ds_attn_sparse_sink_nax_lf8_ws`**,
rollback `RADIANCE_ATTN_K32=0` (`_ws16` kernel). Row bench `tools/bench164.mm` at the real chunk
shape (M=6144 H=64 nk=640, 515.4 GFLOP/call): ratio1 11.18 → 8.90 ms (1.256x), ratio2 11.44 →
9.51 ms (1.203x), `bitdiff 0/201326592`; micro shape sweep: 16x32x16 92.0 TOPS vs 16x32x32 124.1
peak; ablation: MMA ~6.8 ms (76 TFLOPS effective — 1.6x off peak from cooperative-tensor staging
+ serialised load/softmax/partial), loads ~1.9 ms, softmax/partial ~2.1 ms. Paired quiet `:8020`
same-build A/B (`K32=0` vs default, fresh prompts): p8k 3283.4 → 3202.6 ms (**+2.52 %**, 2490 →
2553 tok/s), p16k 5888.9 → 5748.7 ms (**+2.44 %**, 2727 → 2794), decode +0.85 % within ±2 %,
p1k faster/no regression; all four content md5s identical. **≥+5 % at 8k AND 16k missed** (and
3000 stretch): this build's profile puts `attn_sparse_sink` at 380.1 ms per 8k request (ratio2
6.4 ms/call, ratio1 3.46 — already −20 %/−18 % vs 160), ~13 % of prompt wall time, so the bar
needs ~2x attention (remaining headroom is the staged 4-sg / shared-tensor tile). kbench floors
all equal base (rec91c_attn_m3 56/56 1.404e-4, rec93b_prefill 16/16 1.886e-2 running `_ws`,
rec91c_attn_m5/m6/m7 94/94 each, rec91c_attn 144/144 4.236e-4; bit-exact, no new .rkb).
Report `docs/reports/164-prefill-3k.md`; gate PASS `56089b5ede8fe0d2` on `a3e6c348` (docs commit re-gated PASS on the final tip); artifacts `~/m164/`; `:8020` dead, `:8000` down, `:8010` untouched; fork
`night/164-prefill-3k`; no merge.
