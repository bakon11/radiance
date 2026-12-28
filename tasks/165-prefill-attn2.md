# 165 — prefill 3k: attention kernel second lever (4-sg shared-tensor tile / overlap load-softmax-partial)

**Status:** ready · **Size:** M/L · **Base:** `main` @ `2ca8f262` (rc3 + 162 + 163 + 164) · **Branch:** `night/165-prefill-attn2`

## What (from 164's bench)

164 landed the K=32 MMA tile (`ds_attn_sparse_sink_nax_lf8_ws`, bit-exact): row bench 11.18→8.90 ms
(1.256×), prompt +2.5 % (8k 2490→2553, 16k 2727→2794 in that A/B). Remaining attention gap to
the 124 TOPS tensor peak is **1.6×**: per-MMA cooperative-tensor element staging plus serialised
load / softmax / partial-reduction phases (bench: 6.8 ms MMA = 76 TFLOPS effective; loads ~1.9 ms,
softmax/partial ~2.1 ms). attention is ~13 % of the 8k prompt wall; another 1.25× on it ≈ +3 %,
1.5× ≈ +4.5 %.

**One lever** in `ds_attn_sparse_sink_nax_lf8_ws` (or its `_ws16` sibling):
- 4-sg shared-tensor tile — one cooperative tensor load shared across 4 SIMD-groups instead of
  per-MMA copies (the 164 report's named next step), OR
- overlap phases: double-buffered key loads while softmax runs, partial-reduction folded into the
  PV accumulation.
Row-bench first (`tools/bench164.mm` exists) — keep only what beats 8.90 / 9.51 ms.

## Bar / acceptance

- Row bench: ≥ 1.2× over the 164 K=32 kernel on both ratios, bit-exact (bitdiff 0) OR bounded
  rel_l2 rec165 kbench fixtures + floors equal base.
- Paired quiet `:8020` same-build A/B (fresh prompts): **≥ +4.5 % prompt tok/s at 16k, ≥ +3 %
  at 8k** (stretch: combined with 164 = **≥ 3000 tok/s both**), decode & 1k unchanged ±2 %,
  coherent outputs + content md5s across arms. Rollback env flag (`RADIANCE_ATTN_*=0` family).
- Report `docs/reports/165-prefill-attn2.md`, Result in task, one MEMORY line, gate PASS on final
  tip, push fork `night/165-prefill-attn2` (own call, askpass, no -f). **No merge.** NO-CHANGE
  with the bench is valid at 80 min.

## Harness (same as 155–164)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (main `2ca8f262`,
  restored 00:33) — stop it before serving `:8020`, leave it DOWN at the end (parent restores).
  Never touch `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree.
  `:8020` from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m165/`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: rebuild only the failing
  text/quant/recipe/trigger `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate
  (`tokenizer_perf_test` is load-flaky, re-run once).
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/165-prefill-attn2` == `rev-parse HEAD`. **Hard stop 100 min — RC4 freezes
  04:00 CST, cuts 05:00 CST.**

## Result (NO-CHANGE with bench)

No bit-exact lever reaches the ≥1.2× row-bench bar (needed ≤7.42 / ≤7.92 ms from 8.90 / 9.51).
Bench `tools/bench165.mm` (M=6144 H=64 nk=640, same shape as 164; `~/m165/bench165.out`):
full 8.85 / 9.53 ms (bitdiff 0); **nobar** (all barriers removed, timing floor only, 73M diff)
**7.11 / 7.18 ms = 1.252× / 1.324×** — the cross-sgroup partial-exchange barrier is the whole
remaining gap (partial barrier alone ~1.45 / 2.38 ms; descriptor + end barriers ~0.3 ms total);
**fast** (all-mode K=32 key-load fast path) 8.75 / 9.46 ms = 1.017× / 1.005× bitdiff 0;
**precomp** (all-block descriptor table + fast) 8.95 / 8.66 ms = 0.994× / 1.099× bitdiff 0
(asymmetric → not kept); **pp** (ping-pong partial + end barrier removed) 10.02 / 10.70 ms =
0.889× / 0.889× bitdiff 0; nopart ablation 8.33 / 9.03 ms (partial loads ~0.56 / 0.50 ms).
Persistent cooperative tensors (QK left + 4 PV destinations) 9.27 / 9.96 ms = 0.965× / 0.960×
bitdiff 0. 4-sg shared-tensor probe (`~/m165/probe4.mm`): `matmul2d<16x32x512,
execution_simdgroups<4>>` = 129.2 TOPS isolated, but its destination puts the 16×32 scores on
2 sgroups (capacity 8/thread, 4 keys × 2 heads) and MPP restricts cooperative tensors to
M,N∈{16,32}, K∈{16,32} → needs a tile rewrite (softmax/PV layout), next slice.
No kernel change (`libr4d/*` = 164 tip), no A/B (no engine change), no rec165 fixture, kbench
untouched. Bench `tools/bench165.mm`; report `docs/reports/165-prefill-attn2.md`; `~/m165/`;
`:8020` unused, `:8000` stopped + left down, `:8010` untouched; gate **5991e38a65aaacf8 PASS** on
`7e84f724` (ccache `__FILE__` trap text/trigger/quant/recipe `.o` rebuilt with `CCACHE_DISABLE=1`,
build-mac 146.6 s, smoke-mac ok; docs-only follow-up re-gated on the final tip); fork
`night/165-prefill-attn2` pushed (no `-f`); no merge.
