# 10 — the 2.7.0 daily's KV replication on Radiance 2.9.0

2026-12-13 · branch `night/10-rebase-29` · base `v2.9.0` = `acd90986` · worktree
`/home/don/llms/research/radiance-r25m/.worktrees/night/10-rebase-29`

The 2.9.0 tree already carries `--busy-prefill-chunk`, the DMA mover's dedicated staging
stream, the DeepSeek41 per-row compressor ops, the fused window-key norm and the faster
IQ2_XXS routed-expert kernels. The one daily-local engine change it does not carry is the
compressed/index KV replication: `full_group()` declares DeepSeek-V4.1's two paged
whole-rank caches — `kv_compressed_r<r>` (the compressor's latent) and `kv_index_r<r>`
(the indexer's keys) — and every rank computes both whole, so the host tier's one copy per
rank was redundant. This slice ports the hunk proved on 2.5.0 (`d4e3e7b3`) and re-applied
on the 2.7.0 line (`f2513e13`); the function is body-for-body the same on 2.9.0, so the
change is the same hunk, not a re-implementation.

The 2.7.0 `--prefill-staging off` switch is not ported: it does not exist in the 2.9.0
engine (`grep -rn 'prefill_staging\|prefill-staging' core abi arch tools` = no hits), and
2.9's scheduler flag plus the mover's own staging stream are the replacements measured by
slices 11–12.

## The hunk

`arch/deepseek41/deepseek41.cpp:1154-1169`:

```cpp
/* A compressed or index group: bf16 rows of n values, or (kvf) E4M3 rows of the entry's bytes.
 * Every rank computes the whole compressed/index latent, so these bytes are alike on every rank
 * and the host tier keeps each group once a slot (rad_kv_group_replicated). Not when an
 * attention-zero rank exists: that rank zeroes the group (rad_kv_group_zero) and a group
 * replicated on one rank but zero on another is refused at bringup. */
static rad_kvgroup full_group(RadBuilder* b, Model& m, const char* fmt, int64_t n, int64_t r, int kvf) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_FULL;
    d.dtype = kvf ? RAD_F8E4M3 : RAD_BF16;
    d.n_head_kv = 1;
    d.head_dim = (kvf ? rad_kvf_bytes(kvf, n) : n) / r / 2;
    const rad_kvgroup g = rad_decl_kv_group(b, m.nm.f(fmt, (long long)r), &d);
    if (!g) return 0;
    if (m.aw == m.g.world && rad_kv_group_replicated(b, g) < 0) return 0;
    return g;
}
```

`0eee7585` is 1 file changed, 9 insertions(+), 2 deletions(-). The hunk's body matches
`f2513e13` line for line; only the header differs (`@@ -1171,14` on 2.7.0,
`@@ -1151,14` here).

`full_group` is called only for the two caches, once per path per ratio (post-edit lines):
the attention-zero path `kv_index_r<r>` `:1373` and `kv_compressed_r<r>` `:1378`, the
normal path `:1475` and `:1484`. `win_group` (`:1126`, `RAD_KV_WINDOW`) and `tail_group`
(`:1135`, `RAD_KV_LINEAR`) are untouched; the builder refuses the flag on a non-paged
group (`core/build/rad_builder.cpp:1191`), so `tail_group` could not carry it anyway.

## The guard is load-bearing

An attention-zero rank (`g.attn_zero = ctx->rank >= aw`, `:916`) declares both groups and
then zeroes them with `rad_kv_group_zero` (`:1377`, `:1382`). The builder refuses a group
replicated then zeroed (`core/build/rad_builder.cpp:1154-1156`) and a zero group replicated
(`:1196`), and `TierExec::slot_layout` refuses a group replicated on one rank but zero,
unflagged or another width on another (`core/runtime/tierexec.cpp:149-163`). Marking
unconditionally would fail bringup on any TP layout with an attention-zero rank. `m.aw` is
the model-wide attention world (`:918`), so `m.aw == m.g.world` is exactly "no rank is
attention-zero": the groups are marked on every rank or on none. The daily's TP4 layout has
`aw == world`, so it takes the replicated path; single-rank does too.

## Why the group is rank-invariant on this tree

- The latent both groups store is one whole buffer, `m.lat = bf("comp_latent",
  { LR, c.head_dim })` (`:1042`), and the index keys likewise, `m.ik = bf("index_k",
  { LR, c.idim })` (`:1044`). Neither is carved by rank.
- The compressor that writes `m.lat` is unsharded: at ratio > 1 its fused kvg weight is
  `RAD_SHARD_NONE` (`:1430`); at ratio 1 it goes through `lw()`, whose shard argument
  defaults to `RAD_SHARD_NONE` (`:617`). Every rank runs the same GEMM over the same
  `m.xn` and gets the same latent.
- `entry_store` writes the whole width on every rank: `n = c.idim` for the index
  (`:1374`/`:1476`), `n = hd` for the compressed latent (`:1379`/`:1485`), into the shared
  paged group — no rank offset, no head span.
- The 2.9 per-row recast keeps that true: `PinRows` pins the compressor's per-row ops'
  declared range at `m.work` (`:564-577`, scopes at `:1365`/`:1424`) while `step()` issues
  them over `min(m.work, ceil(T / r) + S)` rows (`:2717`), so a row's bytes do not depend
  on how many rows run. The index-key GEMM stays at `m.work` by its own split rule.
- `win_group` beside them stays per-rank: the window is the raw-key ring the attention
  world splits, which is why it is left alone.

## Build gate

The default gfx1201 HIP Release configuration, `-j8`, no card opened (the target list is
named, so configure does not enumerate devices) and no boot:

```
$ cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
-- radiance: HIP backend ON, targets gfx1201
-- radiance: HIP Release flags '-O3 -DNDEBUG'
-- libr3d: RDNA3 (gfx11xx) only, and this build targets gfx1201 -- not built
-- libhalo: RDNA 3.5 (gfx115x) only, and this build targets gfx1201 -- not built
-- libr2d: RDNA2 (gfx103x, gfx10-3-generic) only, and this build targets gfx1201 -- not built
-- libv20: Vega 20 (gfx906) only, and this build targets gfx1201 -- not built
-- libcdna: AMD CDNA1 (gfx908) only, and this build targets gfx1201 -- not built
-- Configuring done
$ cmake --build build -j8 > build-10.log 2>&1; echo rc=$?
rc=0
$ grep -cE 'error:|FAILED' build-10.log
1        # the one hit is "from /usr/include/c++/15/system_error:45," an include chain
```

The build was run under a 560 s foreground cap and resumed once (first pass reached
1010/1187, second returned rc=0); `ninja -C build -n` now leaves only the CMake glob re-check
and its own re-run, no compile edge. `build/radiance_home/architectures/deepseek41.so` was
relinked after the edit (05:37:26 > source 05:27:12), and the five excluded kernel
libraries declare no gfx1201.

## Arch suite

`arch_test` declares every shipped plugin's graph; `deepseek41_test` is the focused
plugin's own suite. No card opened, no engine booted, no daily stopped:

```
$ ./build/tests/arch_test; echo rc=$?
304588 check(s) over 343 case(s) (2 skipped) in 2.38 s, 2.38 s of CPU
rc=0
$ ./build/tests/deepseek41_test; echo rc=$?
3115 check(s) over 10 case(s) in 0.02 s, 0.02 s of CPU
rc=0
```

Both exit 0. The suite has no case that asserts this flag on DeepSeek-V4.1's groups; the
flag's effect on a host tier slot is what slice 11's `RADIANCE_DEBUG_TIER_VERIFY=1` boot is
for, and the declare-phase check stays with the 2.7.0 slice's external probe on branch
`night/01-kvrep-270` (`docs/reports/01-kvrep-270.md`; the probe itself is scratch).

## Why `--prefill-staging off` is not ported

The key does not exist in 2.9.0 (`grep -rn 'prefill_staging\|prefill-staging' core abi arch
tools` returns nothing), and the 2.9 changelog has the pieces that replace what it worked
around:

1. **`--busy-prefill-chunk`** (`core/config.cpp:708-720`): `auto` leaves decode rows and new
   requests their room, `off` takes the whole step, `N` holds a prefill chunk to N tokens.
   This is the upstream form of the daily's `3a0adebe` scheduler commit ("an explicit
   --busy-prefill-chunk caps a lone prefill too").
2. **The DMA mover's dedicated bulk staging stream** (`core/place/mover.h:860-862`:
   `stage_stream_` under `mover_dma_`; `core/place/mover.cpp:555`:
   `RAD_INFO("mover: bulk prefill/file staging keeps its own stream")`), with the 2.9 drain
   fixes that make it safe: a ring wrap syncs the staging stream and the mover before a
   stage slot is reused (`core/place/mover.cpp:720-722`), a rollback waits queued staging
   DMA copies before freeing their slots (`:1094-1096`), and reclaim/free refuse to return
   memory until they drain (`:121`, `:2312`). The 2.7.0 switch skipped the copy into the
   arena ring; 2.9 stages bulk prefill/file copies on their own stream, overlapping compute
   instead of serializing on compute_ (mover.h:860).

The rest of the 2.9 items the goal names are in this tree and were re-derived above for
the invariance argument: the DeepSeek41 per-row compressor ops (`PinRows`,
`arch/deepseek41/deepseek41.cpp:564-578`, issue bound `:2717`), the fused window-key norm
issued behind `q_b` so it runs under that GEMV (`:2864-2876`), and the faster IQ2_XXS
routed-expert kernels (`libr4d/r4d_ggml_wmma.hip:351` `iq2w_moe_sa_kernel`, `:439`
`iq2w_moe_dx_kernel`).

## Scope and the daily

```
$ git diff --stat v2.9.0..HEAD
 arch/deepseek41/deepseek41.cpp |  11 ++-
 docs/reports/10-rebase-29.md   | 171 +++++++++++++++++++++++++++++++++++++++++
 2 files changed, 180 insertions(+), 2 deletions(-)
$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
```

No GPU boot, no `:8011`, no watchdog or `:8010` change. What this does not prove: that a
slot's bytes actually dropped and that every rank's bytes hash the same — slice 11 boots
the candidate for that.
