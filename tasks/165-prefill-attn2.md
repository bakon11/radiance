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
