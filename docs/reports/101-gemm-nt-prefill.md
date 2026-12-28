# 101 — gemm_nt_ggml Q6_K prefill 64-row WMMA tile on 2.13 (host-only)

**Status:** complete (host gate passed); GPU A/B on 2026-12-28 negative —
**parked** (MT=4 is +6.6 % on the `gemm_nt_ggml` profile and +0.84 % on 130k
e2e). Dense `GG_Q6_K` prefill has an MT=4 (BM=64 rows) WMMA instantiation chosen
by the same dense wave-count heuristic as IQ2_XXS with the same `K >= 1536`
guard; Q6_K MoE and short bands stay MT=3, and IQ1_S/IQ2_XXS/other types/MoE
paths are unchanged. `radiance-1214-hip` gate passed (`0d6d73ea6fbafb7b`) on
code tip `329ad6f7`; host ctest `ref_test`, `deepseek41_test`, `arch_test`
passed 3/3; no GPU opened; daily `:8010` resident and `serve-watchdog.timer`
active. A/B details in "GPU A/B window" below.

**Branch:** `night/101-gemm-nt-prefill` · **Base:** `night/100-indexer-block-skip`
@ `7cf46f12` · **Date:** 2026-12-28.

## Kickoff brief

Task as understood: post-100 130k profile (`a-b-100/arm-p100on.log`,
`profile-ops: true`, 4-rank final-step aggregate) puts `gemm_nt_ggml` at
25,486 ms / 20.9 % of the all-op total (121,959 ms); the rank-0 final table
shows 6,665.0 ms / 21.9 % of 30,502.5 ms, with Q6_K ~82 % of it. Top rank-0 q6_K shapes:
`N=25600 K=6144` 1138.35 ms; `N=8192 K=1280` 956.74; `N=5120 K=2048` 883.88;
`N=1024 K=4096` 775.71; `N=1280 K=5120` 602.64; `N=1536 K=5120` 561.30;
`N=5120 K=768` 335.70; `N=512 K=5120` 246.97. Prefill `M > 48` uses
`gg_wm_kernel<T, MT>` (WMMA bf16 16x16x16 with factorised scales);
`gg_wm_mt` returned MT=4 only for IQ1_S and qualifying dense IQ2_XXS, fixing
every other type including Q6_K at MT=3 (BM=48 rows, 256 weight rows a block).
At M≈130k rows MT=4 cuts the blocks to 3/4 over the same N columns, sharing each
decoded weight block across 64 rows instead of 48; K order is independent of
MT, so bits are unchanged.

Plan: kickoff commit; add the dense `GG_Q6_K` MT=4 predicate in `gg_wm_mt` and
the `GG_Q6_K` `mt==4` dispatch in `gg_launch_wm`; prove
`gg_wm_kernel<GG_Q6_K, 4, false, uint16_t>` is instantiated and compiles for
gfx1201 under the gate build and that `gg_wm_lds<GG_Q6_K>(64)` fits the
existing LDS envelope (no new shared-memory size/ABI); host ctest
`ref_test`/`deepseek41_test`/`arch_test`; verify daily `:8010` and watchdog;
self-review; report, one `MEMORY.md` line, push branch to fork.

Acceptance: `radiance-1214-hip` gate passes on the final tip with digest
quoted; host ctest passes `ref_test`, `deepseek41_test`, `arch_test`;
`gg_wm_kernel<GG_Q6_K, 4, false, uint16_t>` instantiated and compiles for
gfx1201; `gg_wm_mt(GG_Q6_K, false, M, 0, N, K)` returns 4 when the dense wave
heuristic wins and 3 otherwise; MT=3 Q6_K, IQ1/IQ2 and MoE paths unchanged;
diff only `libr4d/r4d_ds41_ggml.hip`, `docs/reports/101-gemm-nt-prefill.md`,
`MEMORY.md`; daily `:8010` healthy/resident and `serve-watchdog.timer` active;
no GPU boot and no CURRENT/freeze change; 130k GPU profile and spec-OFF
bit-exactness are the conductor's separate window (target >=10 % on 25,486 ms
and >=5 % e2e, park if below).

## Commits

- `7ecbbd51` kickoff brief (empty commit)
- `329ad6f7` dense Q6_K MT=4 wave heuristic and dispatch
- report + `MEMORY.md` line (this commit)

## What changed (`libr4d/r4d_ds41_ggml.hip`)

### 1. `gg_wm_mt` — dense Q6_K shares the IQ2_XXS wave heuristic

Before:

```cpp
if (ty == GG_IQ1_S) return 4;
if (ty != GG_IQ2_XXS || K < 1536) return 3;
if (moe) return M >= 48 * L ? 4 : 3;
```

After:

```cpp
if (ty == GG_IQ1_S) return 4;
if (ty != GG_IQ2_XXS && (ty != GG_Q6_K || moe)) return 3;
if (K < 1536) return 3;
if (moe) return M >= 48 * L ? 4 : 3;
```

Thus `GG_Q6_K && !moe` falls through to the unchanged dense comparison
`5 * waves(64) < 4 * waves(48) ? 4 : 3` after the `K >= 1536` guard;
`GG_Q6_K` MoE, `K < 1536`, and every type other than `IQ1_S`/`IQ2_XXS` still
return 3, and IQ2_XXS's own predicate/`K` guard/MoE branch are unchanged
(the `K < 1536` guard is now a separate statement but equivalent for every
type). The comment above the function now notes Q6_K takes the dense wave
heuristic.

### 2. `gg_launch_wm` — Q6_K mt==4 dispatch

Before:

```cpp
case GG_Q6_K: return gg_launch_wm_t<GG_Q6_K>(moe, f32out, s, A, grid);
```

After:

```cpp
case GG_Q6_K: return mt == 4 ? gg_launch_wm_t<GG_Q6_K, 4>(moe, f32out, s, A, grid)
                             : gg_launch_wm_t<GG_Q6_K>(moe, f32out, s, A, grid);
```

The existing MT=3 path (`gg_launch_wm_t<GG_Q6_K>` default `MT = 3`) stays the
fallback. WMMA math, scale factoring, block tables, sum order, `gg_wm_kernel`
template body, and schema/ABI/arch are untouched.

### 3. LDS envelope (no new shared memory)

`gg_wm_lds<T>(bm) = TB + 2 * bm * kWmXP * 2 + (XG > 0 ? 2 * (kWmS / XG) * bm * 4 : 0)`.
For `Wq<GG_Q6_K>`: `TB = 0`, `XG = 16`; `kWmS = 128`, `kWmXP = 136`.

- `gg_wm_lds<GG_Q6_K>(64)` = `0 + 2*64*136*2 + 2*(128/16)*64*4` = **38,912 B
  (38.0 KiB)**, below the existing `IQ1_S` MT=4 launch (50 KiB, already
  commented in the file) and well inside the existing per-block LDS budget;
  MT=3 `gg_wm_lds<GG_Q6_K>(48)` = 29,184 B (28.5 KiB). No new shared-memory
  size or ABI.

## Acceptance evidence

### Gate

Harbor gate from `/home/don/llms/research/harbor` on code tip `329ad6f7`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/models/research/radiance-r25m/.worktrees/night/101-gemm-nt-prefill --json
```

Result (`rc=0`): `verdict: pass`, `status: passed`, `recipe: radiance-1214-hip`,
configure 511 ms exit 0, build 407,712 ms exit 0, total 408,224 ms.
`CMAKE_HIP_ARCHITECTURES:STRING=gfx1201` and `RAD_GPU_TARGETS=gfx1201` in the
gated build.

**Gate digest: `0d6d73ea6fbafb7b` — passed.**

### Template instantiations (gfx1201 gate object)

The gated build compiled
`libr4d/CMakeFiles/libr4d.dir/r4d_ds41_ggml.hip.o` for gfx1201. `nm -C` on
that object lists the new dense/bf16 instantiation (type `2` = `GG_Q6_K`,
`MT=4`, `MOE=false`, `OT=uint16_t`):

```text
void (anonymous namespace)::gg_wm_kernel<2, 4, false, unsigned short>((anonymous namespace)::GgTiledArgs)
void (anonymous namespace)::gg_wm_kernel<2, 4, true, unsigned short>((anonymous namespace)::GgTiledArgs)
void (anonymous namespace)::gg_wm_kernel<2, 4, false, float>((anonymous namespace)::GgTiledArgs)
```

Device symbols in the object include
`gg_wm_kernelILi2ELi4ELb0EtEEvNS_11GgTiledArgsE` (and `.kd` kernel
descriptor). Existing MT=3 Q6_K instantiations
(`gg_wm_kernel<2, 3, false/true, ...>`) remain present alongside the new MT=4
ones; `gg_launch_wm_t<GG_Q6_K, 4>` instantiates the moe/f32out branches too.

### `gg_wm_mt(GG_Q6_K, ...)` behavior probe (host)

A scratch host C++ probe compiled the exact `gg_wm_mt` source text extracted
from the worktree file (lines 4145–4153) with a stubbed `gg_cu_count` returning
64 (and 32 for a second point), then exercised the acceptance cases:

```text
Q6_K dense 130k N=25600 K=6144                                 got=4 want=4 ok
Q6_K dense 130k N=8192 K=1280 (K<1536)                         got=3 want=3 ok
Q6_K dense 130k N=8192 K=2048                                  got=4 want=4 ok
Q6_K dense M=130k N=5120 K=5120                                got=4 want=4 ok
Q6_K MoE M=768 L=16 K=5120                                     got=3 want=3 ok
Q6_K MoE M=256 L=16 K=5120                                     got=3 want=3 ok
Q6_K dense M=64 N=256 K=4096                                   got=3 want=3 ok
IQ1_S dense K=512 -> 4                                         got=4 want=4 ok
IQ2_XXS dense 130k N=25600 K=6144 -> 4                         got=4 want=4 ok
IQ2_XXS dense K=1280 -> 3                                      got=3 want=3 ok
IQ2_XXS MoE M=768 L=16 -> 4                                    got=4 want=4 ok
IQ2_XXS MoE M=256 L=16 -> 3                                    got=3 want=3 ok
Q5_K dense 130k N=25600 K=6144 -> 3                            got=3 want=3 ok
Q8_0 dense 130k N=25600 K=6144 -> 3                            got=3 want=3 ok
IQ3_XXS dense 130k N=25600 K=6144 -> 3                         got=3 want=3 ok
Q6_K dense 130k N=25600 K=6144 wgp=32                          got=4 want=4 ok
failures=0
```

Q6_K wins MT=4 on the large prefill shapes (`M=130k`, `N=25600`, `K=6144`;
also `N=8192 K=2048` and `N=5120 K=5120`), returns 3 below the `K>=1536`
guard, for MoE, and when the wave comparison loses; all sibling paths are
unchanged. No test files were added (outside the three `Files` paths).

### Host ctest (gated build)

```bash
ctest --test-dir build -R '^(ref_test|deepseek41_test|arch_test)$' --output-on-failure
```

```text
1/3 Test #158: arch_test ........................   Passed    2.77 sec
2/3 Test #202: ref_test .........................   Passed    0.78 sec
3/3 Test #163: deepseek41_test ..................   Passed    0.10 sec
100% tests passed, 0 tests failed out of 3
Total Test time (real) =   3.75 sec
```

### GPU / daily state

No engine GPU boot, no `:8010` downtime, no freeze/CURRENT change. Read-back:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

curl -s -m 5 http://127.0.0.1:8010/v1/models -> DeepSeek-V4.1-Flash, state "resident",
root ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad

systemctl --user is-active serve-watchdog.timer -> active
```

## Conductor's next window (not this host slice)

No 130k GPU profiling or spec-OFF bit-exactness measurement was run here (no
GPU opened). The separate conductor window must measure:
- 130k `gemm_nt_ggml` profile on the same-binary A/B (target **>=10 %** on
  25,486 ms, ~2.5 s; >=5 % e2e prompt to be promotion-eligible),
- paired prompt time on `:8011`,
- spec-OFF fixed-prompt exactness (MT=4 vs MT=3 order should be bit-identical
  per the kernel's K-order property),
- park if below target.

## Diffstat (vs base `7cf46f12`)

```text
 docs/reports/101-gemm-nt-prefill.md | 263 ++++++++++++++++++++++++++++++++++++
 MEMORY.md                           |   2 +
 libr4d/r4d_ds41_ggml.hip            |   9 +-
 3 files changed, 271 insertions(+), 3 deletions(-)
```

## Self-review

A fresh sub-agent reviewed the branch diff and rejected it for report-only
defects, all fixed in this commit: the diffstat placeholder is now the exact
stat above, the 25,486 ms / 20.9 % figure is attributed to the 4-rank
final-step aggregate (rank 0 is 6,665.0 ms / 21.9 % of 30,502.5 ms), "halves
the blocks" is corrected to 3/4 block count (BM 48→64), and the stray
`## Files` reference is rephrased. Code, template instantiations, gate
evidence, MEMORY append-only line and scope were confirmed clean.
**Review verdict: merge.**

## GPU A/B window (conductor, 2026-12-28)

Paired `:8011` window against daily `ds41-1214-v2130-indexer-block-20261228`
(base `b06288a274bdc2d3…`) with candidate `cand101` `radiance` sha256
`0dd38a574334d3f4…`; daily restored afterward (`:8010` health ok, resident,
`serve-watchdog.timer` active). Same fixed spec-OFF prompts; exactness checked
before the quality gates were skipped.

- **22k cold prompt**: base `3820.8 ms` → cand `3865.4 ms` (`+1.17 %`, slower).
- **130k cold prompt**: base `30611.6 ms` → cand `30868.2 ms` (`+0.84 %`, slower).
- **same-binary profile (`p101on`, 4-rank final tables)**: total `123,452.0 ms`;
  `gemm_nt_ggml` `27,164.8 ms` (22.00 %) vs `p100on` `25,486.0 ms` → **+6.59 %**
  slower. Eligible q6_K shapes also regressed: `N=25600 K=6144` 4,563.3→4,958.9 ms;
  `N=5120 K=2048` 3,545.3→4,063.2; `N=1024 K=4096` 3,107.8→3,424.3;
  `N=1280 K=5120` 2,388.1→2,615.6; `N=8192 K=1280` (MT=3 guard) 3,800.2→3,780.1
  flat. `index_score` 24,386.3 ms; family 28,382.2 ms.
- **spec-OFF exactness**: base and cand `text_sha256` identical at 22k
  (`ff4bad565851cbeb…`, 19,213 prompt tokens) and 130k (`ff4bad565851cbeb…`,
  130,013 prompt tokens); request hashes identical. Pass.
- **Decision**: misses both the **≥10 % `gemm_nt_ggml`** target and the **≥5 % e2e**
  bar; **parked**, no gauntlet/promotion; `CURRENT`/daily unchanged.
