# 89b — Fix the moe_gemm_ggml dx guard rejected in 89 review

**Status:** complete — dx launch guarded to `iq2w_kw(K) == 8`, stale lane comment corrected,
`radiance-1214-hip` build gate passed (digest `f5479c8b9278747f`), host `ref_test` /
`deepseek41_test` / `arch_test` 14/14 passed from the gated build, no GPU opened, daily
unchanged on `:8010` with `serve-watchdog.timer` active.
**Branch:** `night/89b-moe-dx-kw-guard`
**Base:** `night/89-moe-gemm-ggml-port` (`38c7491f`)
**Date:** 2026-12-21.

## Kickoff brief

Task as understood: slice 89's review rejected one correctness defect and one stale comment in
`libr4d/r4d_ggml_wmma.hip`. At `K=3072` (`nb=12`), `iq2w_kw(K)` returns `4`, so
`r4d_ggml_wmma_moe` computes `tpb=2` and `gx=N/32` while `iq2w_moe_dx_kernel` still indexes
one 16-column tile per `blockIdx.x` and reduces with a fixed 8-partial order: an `AR<=2`
decode would write only half the N columns and would not match the gemm sum order. The
`iq2w_moe_dx_kernel` comment also still claims all 32 lanes store unconditionally while the
code stores only `lane < 16`.

Plan: add `iq2w_kw(K) == 8 &&` to the `dx` condition in `r4d_ggml_wmma_moe`; statically check
the `K=3072` (`nb=12`, `kw=4`) fall-through through the `sa`/`ls` and walk paths (grid and
kw-partial sum order); correct the stale dx-kernel comment without changing the store; run
the `radiance-1214-hip` gate and host `ref_test`/`deepseek41_test`/`arch_test` from the
gated build; write this report with the exact diff, reachability evidence, gate digest, test
output and no-GPU note; append one `MEMORY.md` line; commit and push the branch to `fork`.

Acceptance: `iq2w_kw(K) == 8` guards the dx launch; `K=3072` (`nb=12`, `kw=4`) does not
select the dx kernel and no half-N or sum-order mismatch remains; stale comment corrected;
diff against base touches only `libr4d/r4d_ggml_wmma.hip`,
`docs/reports/89b-moe-dx-kw-guard.md`, `MEMORY.md`; `radiance-1214-hip` gate digest quoted;
host tests pass; branch pushed to `fork`; daily `:8010` healthy, resident model answering,
`serve-watchdog.timer` active, no GPU opened.

## Review finding

Slice 89 ported the Hyperloom `moe_gemm_ggml` candidate verbatim and its report flagged the
K=3072 corner case (report 89, "Honest caveats") as an untouched live defect:

- At `K=3072`, `nb = K/256 = 12`. `iq2w_kw(3072)` sees `nb >= 8`, `nb % 8 != 0`,
  `nb % 4 == 0` and returns `4` (`libr4d/r4d_ggml_wmma.hip:220-224`).
- `r4d_ggml_wmma_moe` computes `tpb = 8 / kw = 2` and `gx = ceil((N/16)/2) = N/32`
  (`:1209-1210`), i.e. the launch grid assumes two 16-column tiles per block, each with a
  4-wave partial reduction.
- `iq2w_moe_dx_kernel` (entered whenever `nb > KW && nb <= kGwDxMaxNb`, i.e. `nb=12`
  qualified) still uses `n0 = blockIdx.x * 16`, covers only one 16-column tile per block,
  and folds `nb` blocks with stride `KW = 8` into 8 partials (`:456-457`, `:546-558`). So a
  single-token / `AR<=2` decode at K=3072 would write only half the N columns, and its partial
  sum order would not match `iq2w_tile`/gemm's kw=4 order.
- The `iq2w_moe_dx_kernel` comment at `:538-539` said "Store unconditionally across all 32
  lanes (reduction reads lanes 0..15) so the compiler cannot sink the WMMA above into a
  half-wave branch" while the code right below is `if (lane < 16) { ... }`.

## Guard diff

Exact diff against base `38c7491f`:

```diff
@@ -535,8 +535,9 @@
                 if (dead) a = v4f{0.f, 0.f, 0.f, 0.f};
                 dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd : zero);
             }
-            /* Store unconditionally across all 32 lanes (reduction reads lanes 0..15) so the
-             * compiler cannot sink the WMMA above into a half-wave branch. */
+            /* Only lanes 0..15 store: the reduction reads these 16 slots (one per column
+             * cc = lane & 15 of the pass row's dd[0] and its scale); lanes 16..31 are not
+             * written. */
             if (lane < 16) {
                 s_dd[(wave * 8 + u) * 16 + lane] = dd[0];
                 s_db[(wave * 8 + u) * 16 + lane] = db;
@@ -1213,7 +1213,7 @@
      * wave a block. iq2w_moe_sa_kernel takes rows of at least 4 blocks (3 measured slower) whose
      * passes fit its list (a pass's first row takes 10 bits). Both give the same bytes as the
      * walking kernel. */
-    const bool dx = nb > KW && nb <= kGwDxMaxNb && (T <= top_k || AR <= 2) && T <= kGwListMax;
+    const bool dx = iq2w_kw(K) == 8 && nb > KW && nb <= kGwDxMaxNb && (T <= top_k || AR <= 2) && T <= kGwListMax;
     const bool sa = nb >= 4 && T <= 1023 && L + (T + 15) / 16 + 1 <= kGwListMax;
```

Only these two hunks change `libr4d/r4d_ggml_wmma.hip`; store code is unchanged.

## K=3072 reachability evidence (static)

At `K=3072`: `nb = 12`, `iq2w_kw(3072) = 4`, `tpb = 8/4 = 2`, `dx = false` (guard fails) even
when `T <= top_k || AR <= 2` and `nb <= 14`.

Path chosen for `K=3072`:

- `sa = nb >= 4 && T <= 1023 && L + (T+15)/16 + 1 <= kGwListMax` is true for normal decode
  (`nb=12`). `kGwSa` is compile-time `false` (`:1255`), so the `sa` block only runs the
  `ls` branch when `AR == 1 && T <= kGwLsRows(8) && K <= kGwLsMaxK(5120)` (`:1258`); K=3072
  qualifies. Otherwise control falls through to `iq2w_moe_kernel` (`:1275`).

`ls` path (`libr4d/r4d_ggml_wmma.hip:644-739`, launch `:1258-1265`):

- Grid uses `kw = iq2w_kw(K) = 4`: `gx = ceil((N/16)/tpb) = ceil(N/32)`;
  `glx = (gx + kGwLsTiles - 1)/kGwLsTiles = ceil(gx/2)`.
- Kernel computes `kw = iq2w_kw(K) = 4` (`:659`) and per tile
  `tile = (blockIdx.x * kGwLsTiles + tl) * (KW / kw) + wave / kw`
  `= (blockIdx.x*2 + tl)*2 + wave/4` (`:698`). Tile range is `blockIdx.x < glx`, `tl<2`,
  `wave<8` -> tiles `0 .. 4*glx-1`; `4*glx >= 2*gx >= N/16`, so every N/16 tile is covered
  (extra tiles have `live=false`). Half-N cannot occur.
- Tile dot product `iq2w_tile_lds(row, s_grid, xs, K, wave % kw=wave%4, kw=4, h, false)`
  walks blocks `b = wave%4; b < nb; b += 4` (`:610`) — the same 4-partial grouping as
  `iq2w_tile`.
- Reduction uses `w0 = wave - wave % kw` and sums `P[w0 + w]` for `w = 0..kw-1 = 0..3`
  (`:713-718`) — `tile_out`'s fixed kw=4 partial order, matching gemm's `iq2w_kernel` at
  K=3072 (which also computes `kw=4`, `tile = blockIdx.x*(KW/kw)+wave/kw`, `tile_out(kw=4)`).

Walking path (`iq2w_moe_kernel`, `:271-370`, launch `:1238,1275`):

- Grid `g = (gx, gy)` with the same `gx = ceil(N/32)` and `tpb = 2` (`:1209-1210,1238`).
- Kernel computes `kw = iq2w_kw(K) = 4`, `tile = blockIdx.x * (KW/kw) + wave/kw` (`:284`),
  covering `2*gx >= N/16` tiles, and `tile_out(..., kw, ...)` sums `kw=4` partials in fixed
  order (`:226-242,324`). Same bytes and sum order as gemm.

`dx` kernel itself (`:440-574`) is unchanged and now only reached when `kw=8`: `n0 =
blockIdx.x*16` matches `gx = ceil((N/16)/1)`, `nb` blocks become 8 waves with stride `KW=8`
and `tile_out`'s 8-partial order. Both `K=5120` (`nb=20`, `kw=8`) and `K=2304` (`nb=9`,
`kw=8`) still satisfy the guard (`iq2w_kw == 8`), preserving slice 89's behaviour on the 1214
MoE shapes.

## Gate and tests

Host pre-warm build in a 32 GiB scope (gate then incremental):

```bash
systemd-run --user --scope -p MemoryMax=32G -- bash -c \
  'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 && cmake --build build -j16'
```

Harbor gate run from `/home/don/llms/research/harbor`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/89b-moe-dx-kw-guard --json
```

Result (`rc=0`):

```json
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/89b-moe-dx-kw-guard",
  "startedAt": "2026-12-22T05:21:51.076Z",
  "ms": 1098,
  "steps": [
    { "id": "configure", "exit": 0, "ms": 654, "status": "passed" },
    { "id": "build", "exit": 0, "ms": 443, "status": "passed" }
  ],
  "digest": "f5479c8b9278747f"
}
```

**Gate digest: `f5479c8b9278747f` — passed.**

Host tests from the gated build:

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test' --output-on-failure
```

Exact output (`rc=0`):

```text
Test project /home/don/llms/research/radiance-r25m/.worktrees/night/89b-moe-dx-kw-guard/build
      Start 156: arch_test
 1/14 Test #156: arch_test ........................   Passed    2.70 sec
      Start 198: ref_test
 2/14 Test #198: ref_test .........................   Passed    0.85 sec
      Start 158: bailing_hybrid_arch_test
 3/14 Test #158: bailing_hybrid_arch_test .........   Passed    4.46 sec
      Start 159: breeze_arch_test
 4/14 Test #159: breeze_arch_test .................   Passed    0.00 sec
      Start 161: deepseek41_test
 5/14 Test #161: deepseek41_test ..................   Passed    0.04 sec
      Start 169: fishomni_arch_test
 6/14 Test #169: fishomni_arch_test ...............   Passed    0.00 sec
      Start 170: flashvsr_arch_test
 7/14 Test #170: flashvsr_arch_test ...............   Passed    0.01 sec
      Start 171: flint_arch_test
 8/14 Test #171: flint_arch_test ..................   Passed    0.28 sec
      Start 178: laguna_arch_test
 9/14 Test #178: laguna_arch_test .................   Passed    0.14 sec
      Start 193: qwen3vl_arch_test
10/14 Test #193: qwen3vl_arch_test ................   Passed    0.00 sec
      Start 207: spark25_arch_test
11/14 Test #207: spark25_arch_test ................   Passed    0.01 sec
      Start 211: voxcpm2_arch_test
12/14 Test #211: voxcpm2_arch_test ................   Passed    0.04 sec
      Start 213: wan_arch_test
13/14 Test #213: wan_arch_test ....................   Passed    0.00 sec
      Start 217: zimage_arch_test
14/14 Test #217: zimage_arch_test .................   Passed    0.00 sec

100% tests passed, 0 tests failed out of 14

Total Test time (real) =   8.61 sec
```

## GPU / daily state

This slice opens no GPU: only the HIP `gfx1201` compile gate (no card opened) and host ctest
ran. No daily config, freeze, or serve was changed. Read-back at the end:

```text
curl -sf -m 3 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

systemctl --user is-active serve-watchdog.timer   -> active
```

## Files touched

- `libr4d/r4d_ggml_wmma.hip`
- `docs/reports/89b-moe-dx-kw-guard.md`
- `MEMORY.md`
