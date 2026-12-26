# 141 — decode glue folds round 2 (138-skipped families)

**Verdict:** **≥150 more launches off met: 1 094 → 941 (−153, −14.0 %)**, exactness held on the
row benches, spec-OFF byte-identical content and kbench (rec141 14/14, rec140 12/12). **Step
time target ≥1 ms matched-content MISSED on measured truth**: best same-content/same-draft-rows
pair was 51.24 → 50.41 ms/step (−0.83 ms), quiet spec-OFF was flat (+0.05 ms), and a fixed-depth
matched-content pair was +0.60 ms slower. The launch cut did not translate into a step win because
the three folds' kernel gains are small and the fused attention merge's coherent part traffic
offsets its two removed launches on this card.

## What landed

- **Attention merge + `o_f` (rope_rows_roundtrip) folded into `ds_attn_dec_sgmm`** (`libr4d/r4d_ds41_attn.metal`,
  `libr4d/r4d_ds41_attn_metal.mm`, `abi/rad_op_schemas.h`): `attn_sparse_sink` gains optional
  `cos_sin` and `o_rope_pos` operands and `o_rope_rot`/`o_rope_off`/`o_rope_block` params; the
  decode SGMM kernel writes split-K parts through the device **coherent** address space and the
  last 8 arriving threadgroups per row/head group merge + apply the gptj rope + fp8/ue8m0
  roundtrip epilogue in the same launch (M ≤ 8, `splits > 1`). `o_rope_pos` is the batch positions
  operand for `dsp_query` (its attention positions are `d.apos`, while old `L.o_f` used batch
  positions; missing this initially degraded drafter acceptance). Trunk calls omit `o_rope_pos`,
  and the launcher aliases the attention positions when absent (so existing fixtures replay).
  The arch reaches this form through a distinct **`attn_sparse_sink_fold`** capability op: only
  Metal's decode SGMM row declares it, and `attn_fold` also checks the launcher band — M ≤ 6,
  `nk = window + topk ≤ 768`, dim 512, heads a multiple of 8, and the fp8 lf8 compressed slot a
  multiple of 16. HIP and out-of-band configs get no row / no fold and keep `attn_sparse_sink` +
  `o_f`. Rollback: `RADIANCE_DEC_FUSE=0` (also `RADIANCE_DEC_FUSE2=0` disables only the 141 folds for A/B).
- **`gemm_nt_ggml_rope`** (`libr4d/r4d_ds41_ggml_fuse.metal`, `r4d_ds41_ggml_metal.mm`,
  `r4d_ds41_ggml.h`, `rows`/`shapes`, schema, libref + libavx rows): `q_b` GGUF linear + gptj
  `q_rope` epilogue, M 2..6, q5_K/q6_K/q8_0. Replaces `L.q_b` + `L.q_rope` where q_b is the
  plain GGUF linear (`!L.qb_f`, `!L.reuse_qb`). Rollback under `RADIANCE_DEC_FUSE=0`.
- **`gemm_nt_ggml_gated`** (`r4d_ds41_ggml_fuse.metal` + rows/schema/libref/libavx): shared
  expert GGUF gate_up + clamped SwiGLU (two warps per output column, gg_warr_row order), M 2..6,
  q5_K/q6_K only. The 13 `q8_0` shared layers stay on the old `gate_up + swiglu_clamped` path so
  their M=6 `gg_mma_q8` arithmetic is unchanged. Rollback under `RADIANCE_DEC_FUSE=0`.
- **Arch**: `arch/deepseek41/deepseek41.cpp` folds trunk + drafter attention when `T <= 6` and the
  `attn_sparse_sink_fold` capability/launcher band holds (`nk <= 768`, lf8 cslot % 16 == 0), q_b
  + rope when `2 <= T <= 6`, and `arch/common/rad_block_moe_q.h` folds shared q6_K gate_up when
  `2 <= rows <= 6`; new optional `o_rope_pos` is wired for `dsp_query` only.
- **Fixtures**: `data/kbench_rows/rec141_fuse.rkb` (7 cases, 37,404 B, sha256
  `ce628e9f…3946`) + `rec141_fuse.md` manifest + coverage ratchets
  `kbench_rows_rec141_fuse_{libr4d,libref}.txt` (5 + 3 rows). `tests/ref_test.cpp` kOps/sweep
  entries and `libavx` rows were added for the two new op names; `ref_test` and `avx_check` pass.

## Launch probe (22k, spec ON, `RADIANCE_LAUNCH_PROBE=1`, final tree)

| arm | pass 0 | pass −1 | pass 1 | total |
|---|---:|---:|---:|---:|
| `RADIANCE_DEC_FUSE2=0` (141 folds off, 138 on) | 955 | 11 | 128 | **1094** |
| default (141 on) | 808 | 11 | 122 | **941** |

Cut **−153 launches**: trunk attention merge+o_f 40 × 2 = 80 (pass 0), drafter query attention
3 × 2 = 6 (pass 1), `q_b + q_rope` 40 (pass 0), shared q6_K gate_up + SwiGLU 27 (pass 0).
`RADIANCE_DEC_FUSE=0` disables 138 and 141 together (the 138 rollback remains valid).

## Row benches / exactness

- `bench141` (host-local, Metal `ATTN/rope/gated` vs old chains, alternating-input `ATTN_ALT`):
  - attention merge+o_f: bitdiff 0 vs `ds_attn_dec_sgmm(fuse=0) + merge + rope_rt` at M=1/4/5/6
    (ratio2 lf8 splits16/10, ratio1 lf8, ratio0 bf16 splits16/12), including the `o_rope_pos`
    position split; new kernel 0.0612 vs 0.0677 ms (M=4 of=1), 0.041–0.072 ms at M=5/6.
  - `gemm_nt_ggml_rope`: bitdiff 0 vs `gg_col_m4/6 + ds_rope_rows` for q6_K M=4/6 and q5_K M=4/6
    (new 0.086 / 0.100 ms vs old 0.088 / 0.105 ms).
  - `gemm_nt_ggml_gated`: bitdiff 0 vs `gg_warr_m4/6` ×2 + `ds_swiglu_clamped` for q6_K M=4/6
    (new 0.048 / 0.064 ms vs old 0.054 / 0.065 ms).
  - Normal device stores/loads for parts failed alternating-input checks (L1 stale); atomic loads
    were too slow (~25×); `device coherent` stores/loads + seq_cst fences around the arrival
    counter gave bitdiff 0 at 0.061–0.072 ms/call.
- Committed rerunnable source: `tools/bench141.mm` (command in its header; macOS/Metal, row
  kernels directly, attention `[M splits]` args defaulting to 4 16 and taking `1 16`, `5 12`,
  `6 10` for the M=1/5/6 rows; q_b+rope and gated sections are M=4). The host-local copy predated
  the final kernel's 16-buffer / args-at-15 layout (`o_rope_pos` stride field `ops`); the committed
  source is corrected and rerun on the final build: ATTN/ATTN_ALT/QB_ROPE/GATED bitdiff **0** at
  M=4, attention bitdiff **0** at M=1/5/6 too; M=4 of=1 old 0.0678 → new 0.0615 ms, q_b+rope
  0.0922 → 0.0907 ms, gated 0.0538 → 0.0484 ms.
- `build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --all-rows --coverage data/kbench_rows` on the final Mac build:
  - `rec141_fuse.rkb`: **14 checked, 14 passed**, 0 failed/skipped/diverged/capped, worst
    rel_l2 **1.952e-04**, 7 guarded allocations/0 overruns, 5 libr4d + 3 libref rows.
  - `rec140_attn_dec.rkb`: **12 checked, 12 passed**, worst rel_l2 **5.307e-05** (2 vacuous).
- Engine exactness: spec-OFF deterministic content md5 **`2bc6b2de`** identical ON vs
  `RADIANCE_DEC_FUSE2=0` across paired quiet runs (4 pairs, see below). Spec-ON content is not
  seed-pinned per boot (observed `dd17e931`, `f0f407ff`, `c1d76ed6`, `7608b592`, `38621de0`, …),
  so acceptance/content variation on its own is not an exactness test; after the `o_rope_pos` fix,
  fixed-depth runs matched content (`3c2f3f0b`, `a910502b`/`0d7a9aa8`) and adaptive acceptance
  returned to old-arm levels (e.g., ON `c1d76ed6` 15 steps / 45 drafts / 17 accepted vs old
  `c1d76ed6` 15 / 45 / 17 before the fix it was 23 / 71 / 13).

## Quiet `:8020` engine A/B (22k, max_tokens 32, seed 7 unless noted)

`:8000` daily stayed live (pid 25757 untouched; `max_requests_running` 0 when quiet, 1 during
earlier contended pairs). `:8020` killed after every arm. `real_step_ms =
engine_step_seconds_decode_total / engine_steps_decode_total`.

| test | content md5 | draft rows | ON ms/step | OFF (`DEC_FUSE2=0`) ms/step | delta |
|---|---|---:|---:|---:|---:|
| adaptive no-seed matched content | `7608b592` | 17 steps / 53 drafts / 18 acc | 50.41–50.59 | 51.24 | **−0.83 / −0.65 ms** |
| adaptive no-seed unmatched | `c1d76ed6` / `3c2f3f0b` | 15 / 45 / 17 vs 18 /54/15 | 49.87 | 50.28 | −0.41 ms |
| fixed depth (spec ON, M=6) matched content | `3c2f3f0b` | 17 vs 16 steps | 59.35 | 58.75 | **+0.60 ms** |
| spec OFF deterministic (4 paired runs) | `2bc6b2de` | 31 steps both | 38.29/38.39/38.32/38.32 | 38.26/38.26/38.26/38.32 | **+0.05 ms (flat)** |

`real_step_ms` samples are the quietest paired rows; earlier live-daily pairs swung ±3–5 ms
with content/acceptance. `RADIANCE_DEC_FUSE_ATTN=0` spec-OFF paired runs were 38.16–38.29 vs ON
38.29–38.35, isolating the attention fold as a small net loss despite 80 fewer launches; the
spec-OFF launch-probe enqueue time was unchanged (~1.85 ms for 1 272 vs 1 192 launches), so the
removed launches are already overlapped on this host. **Measured truth: launch goal met, step
goal ≥1 ms not met.**

## 141-fix (review reject fixes)

Review of `night/141-decode-fuse2` rejected the slice: the folded attention op was declared in the
shared arch whenever `L.o_f` existed, while only Metal's decode-SGMM small-band path runs its
epilogue. Fixed on branch `night/141-fix`.

- **Capability guard (blocker).** The folded form is now its own schema op
  `attn_sparse_sink_fold` with one Metal-only row (`ds41_attn_sparse_sink_fold_d512_bf16`,
  `cMetalAttnSinkFold`). `arch/deepseek41` uses it only when `rad_op_declared` finds that row and
  the band the Metal launcher accepts: M ≤ 6, `nk = window + topk ≤ 768`, dim 512, heads a
  multiple of 8, lf8 compressed slot a multiple of 16, valid `o_rope_rot/off/block`. Otherwise
  (HIP, libref/host, Metal outside the band, M=7..8) it issues the old `attn_sparse_sink` +
  `L.o_f` chain. This is general capability selection, not lab special-casing: `op_declared`
  requires a surviving device row on a card and `r4d_rows.cpp` (HIP) has no fold row; `attn_sparse_sink`
  keeps its optional epilogue params for ref/kbench. M 7..8 stay on the old path — the fold's
  splits=9/8 arrival barrier was outside the bench-tested band (M=1/4/5/6); `kAttnFoldMaxRows=6`
  also caps the M range and all three issue sites. Test
  `ds41_attn_fold_needs_the_fold_op_and_launcher_band` (`tests/deepseek41_test.cpp`) checks:
  declared row picks the fold with M range hi 6, missing row falls back without asking
  undeclared, nk=769 falls back, cslot=136 falls back.
- **gg_gemm_rope_m span bound.** The 4-byte `metal_slice` probes on `cos_sin`/`positions` are
  replaced by the real accessed spans — `((tab-1)*stride0 + (rot-1)*stride1 + 1)*4` and
  `((M-1)*pos.stride0 + 1)*4` — with negative strides and rank-2 pos not shaped `[M,1]` rejected;
  rank-1 pos now honours `stride[0]` like rank-2. rec141 kbench replay exercises the row.
- **Rerunnable evidence / M≥2 scope.** `tools/bench141.mm` is committed with its build/run command;
  the row-bench bitdiff-0 claim reruns on the final build (attention M=1/4/5/6, q_b+rope/gated
  M=4). `rec141_fuse.rkb` replays 14/14 (M=4 attention o_rope + q6_K/q8_0 rope & gated) and
  `rec140` 12/12. `:8020` spec-OFF deterministic content md5 **`2bc6b2de`** still holds (31 steps,
  len 160; daily untouched). Spec-ON `:8020` `/graph` on the final build shows the fold is really
  selected and issued: `attn_sparse_sink_fold` 4 op records issued (counts 2+18+20+3 = 43 =
  40 trunk + 3 drafter), `gemm_nt_ggml_rope` 2 records issued, `gemm_nt_ggml_gated` 1 record
  issued. M≥2 coverage: the rec141 rows and spec-ON graph/engine runs exercise q_b+rope and gated
  at M=4 / M=2..6; the spec-OFF M=1 md5 exercises the attention fold (M=1) only and is a no-drift
  check, not a bit-exact proof for the M≥2 q_b/gated folds.
- **Scope note.** The task asked ONE or TWO families; three landed — attention 86 launches,
  q_b+rope 40, gate_up 27 = 153 — because one/two families did not reach the ≥150 launch target;
  each is independently rollback-gated (`RADIANCE_DEC_FUSE`, `RADIANCE_DEC_FUSE2`).
- **Docs.** `docs/OPS.md` documents `attn_sparse_sink_fold` and the 141 optional epilogue params/
  operands on `attn_sparse_sink`.

## Gate

- `harbor gate radiance-mac --repo <worktree> --json` PASS digest **`2c7e695d776daf7d`** on code
  commit `848c06db` (build-host 202/202 after fixing `ref_test` kOps/sweep + `libavx` rows and
  rebuilding the ccache `__FILE__` trap objects `text/quant/recipe` with `CCACHE_DISABLE=1`;
  build-mac; smoke-mac `radiance-on-mac-ok`).
- First gate failed `ref_test` (missing kOps/sweep entries for the two new ops; `attn_sparse_sink`
  schema optional `o_rope_pos` skip), `avx_check`/`avx_check_general` (libavx lacked the two new
  rows), plus the known text/quant/recipe ccache `__FILE__` trap; all fixed/rebuilt before the
  PASS above.
- Post-gate `libr4d.so` (Dec 26 00:07) carries `gg_col_rope_m4_bf16`,
  `gg_warr_gated_m4_bf16`, `o_rope_pos`; kbench fixtures replay green on the gate build.
- **141-fix final gate** PASS digest **`8587e7079c26462c`** on the working tree (build-host 202/202
  — 2 skipped as before — after the ccache `__FILE__` trap objects `rad_suite_text/text_test`,
  `rad_suite_format/{quant,recipe}_test` were rebuilt with `CCACHE_DISABLE=1`; build-mac was a
  clean `make -C build clean` rebuild because the cross-branch 131-merge rsync left older-mtime
  objects missing `r4d_shape_gemm_nt_ggml_gated` (`rad-kbench` dlopen failed until clean);
  smoke-mac `radiance-on-mac-ok`). Final artifacts Dec 26 01:58–02:20 (`radiance`, `rad-kbench`,
  `architectures/deepseek41.so`, `libr4d.so` — the last relinked by the final gate's cmake
  reconfigure); `strings libr4d.so` has `attn_sparse_sink_fold`,
  `rad-kbench` replay 14/14 + 12/12, `bench141.mm` rerun bitdiff 0, `:8020` spec-OFF md5
  `2bc6b2de`, spec-ON `/graph` folds issued, `:8020` killed, `:8000` untouched.

## Files

- `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm` — fused decode SGMM merge+o_f,
  `o_rope_pos`, coherent parts, seq_cst fences
- `libr4d/r4d_ds41_ggml_fuse.metal` (new), `r4d_ds41_ggml.h`, `r4d_ds41_ggml_metal.mm`,
  `r4d_ds41_ggml_metal_rows.cpp`, `r4d_ds41_ggml_shapes.inc`, `libr4d/CMakeLists.txt`
- `abi/rad_op_schemas.h`, `libr4d/r4d_ds41_sparse_shapes.inc`,
  `arch/common/rad_block_moe_q.h`, `arch/deepseek41/deepseek41.cpp`
- `libref/ref_ggml.cpp`, `ref_ops.h`, `ref_registry.cpp`, `ref_shapes.cpp`, `ref_sparse_kv.cpp`;
  `libavx/avx_ggml.cpp`, `avx_isa.h`, `avx_registry.cpp`, `avx_cases.cpp`; `tests/ref_test.cpp`
- `data/kbench_rows/rec141_fuse.{rkb,md}`, `kbench_rows_rec141_fuse_{libr4d,libref}.txt`
- 141-fix: `abi/rad_op_schemas.h`, `arch/deepseek41/deepseek41.cpp`,
  `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_ds41_ggml_metal.mm`,
  `tests/deepseek41_test.cpp`, `tools/bench141.mm`, `docs/OPS.md`, `tasks/141-fix.md`,
  `docs/reports/141-decode-fuse2.md`, `MEMORY.md`

## Risks / notes

- **Attention fold exactness protocol**: `ds_attn_dec_sgmm` now takes 16 buffers (pos_rt buffer
  14, args buffer 15); old bench tools need the extra alias. Parts use `device coherent` and the
  arrival counter uses seq_cst fences; normal stores/loads are not safe for cross-threadgroup
  parts (verified by alternating-input rows and engine spec-OFF).
- **q8_0 shared gate_up left unfolded**: old M=6 uses `gg_mma_q8` (fp32 sum order) rather than
  `gg_warr`; the 13 q8 layers keep the old path. q5_K/q6_K gate_up folds cover 27 layers.
- **Launch cut vs step time**: 153 launches off, but the three families' fused kernels are only
  ~equal or modestly faster at the verify row counts while the attention coherent merge costs
  ~0.1–0.2 ms/step; launch overhead is largely overlapped here, unlike 138's mHC folds whose
  kernels were 14 µs/call faster. If future depth is M=6-heavy, re-bench `gemm_nt_ggml_gated`
  (0.064 vs 0.065 ms) and attention M6 (0.072 vs 0.078 ms).
- **141-fix fold band**: attention folding is limited to M ≤ 6 (the bench-tested band; M=7/8 keep
  the two-op chain, avoiding the untested splits=8/9 spin-barrier rows the review flagged) and
  only where Metal's `attn_sparse_sink_fold` row is declared and the launcher band holds
  (`nk <= 768`, lf8 cslot % 16 == 0, dim 512, heads % 8 == 0). HIP and non-band builds take the old
  path; the guard was verified statically (HIP `r4d_rows.cpp` has no fold row; `op_declared`
  needs a surviving device row) and by the fake-builder test, not by a HIP run. The fold's 8-way
  arrival spin barrier remains for M=1..6 (splits 10..16), which is the bench-tested band.
- **141-fix `gg_gemm_rope_m`**: span checks now reject negative strides and rank-2 positions
  not shaped `[M,1]`; engine passes contiguous views, and rec141 kbench replays the row.
- **Spec-ON content/acceptance is boot-dependent**; matched content pair above is the defensible
  timing row; full TF-quiet could not be held across all arms (daily `:8000` traffic came and
  went). No live `:8000` kill; `:8020` server killed; Mac lease released.
