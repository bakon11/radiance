# 86 — Merge upstream Radiance v2.11.0 onto the daily line

**Branch:** `night/86-upstream-2110-merge` (base `night/85-fold-hyperloom-ports`, tip `c99afca1`)
**Status:** complete — `radiance-1214-hip` build gate passed (digest `a7b11cfa84972ebc`), host
`ctest -R 'ref_test|arch_test|deepseek41_test|chatparse_test'` 16/16 passed, no GPU opened,
daily unchanged on `:8010` with `serve-watchdog.timer` active. Build-only slice: no e2e, no
daily promotion (the A/B and promote are separate conductor steps).

## Kickoff brief

Task as understood: merge tag `v2.11.0` (`127f1647`, squashed on `v2.10.1` `fb0b4a3c`, itself on
`v2.10.0` `666dc202` and `v2.9.0` `acd90986`) into `night/85-fold-hyperloom-ports` (`c99afca1`)
with a merge commit, resolving every conflict by keeping both upstream's general engine changes
and the daily line's own work: 1214 `shape_v41` support, the 1214 image-marker literal text
(slice 68), CED prefill concurrency (slices 43–48), the Hyperloom kernel fast paths (57 ngram,
58 MXFP4, 79 sparse-sink), DSpark, IQ2 int8 MoE (slice 73) and the IQ2_XXS decode VALU form
(slice 71). This merge imports v2.10.0, v2.10.1 and v2.11.0 in one step on this v2.9-lineage
branch; where a conflict is 2.10.1-vs-2.9.0, `night/56-upstream-210-merge` (merge `0b77bcde`) is
the reference.

Plan: verify `v2.11.0` SHA and ancestry; commit the kickoff brief; merge `v2.11.0` with a merge
commit, reading both sides of every conflict; mirror v2.10/v2.11 declaration changes that
`step_ced` issues (the CED path is a copied `step()` body); build with the `radiance-1214-hip`
gate in this worktree; run the host tests; confirm the daily-line features survived; write this
report; append the durable `MEMORY.md` line after the gate passes; commit and push the branch to
`fork`. Do not touch `GOAL.md`, `tasks/QUEUE.md`, the daily, or its freeze.

Acceptance: `git merge-base --is-ancestor v2.11.0 HEAD` succeeds; the gate passes with its digest
quoted here; `ref_test`, `arch_test`, `deepseek41_test`, `chatparse_test` all pass from the built
worktree; this report lists every conflict with its resolution and enumerates the DeepSeek
changes brought in; daily-line features still present (1214 shape_v41 path, image-marker literal
test, three Hyperloom fast paths); branch pushed to `fork`; daily `:8010` unchanged.

## SHAs and provenance

- Base worktree commit before this slice: `c99afca1b8eeefc71bcfe06d1c87c78d5d5c1fa8`
  (`night/85-fold-hyperloom-ports`).
- Kickoff brief commit (empty): `e04b011512770282d366cd9924a49bcf41f449b1`.
- Merge commit: `b8e6fcff1ca764ea23e72fc0c756ee37afc8c605` — parents
  `e04b011512770282d366cd9924a49bcf41f449b1` and `127f164786e107d2c93c7021d9711db1c06a4a43`.
- Follow-up compile fix: `6c59506bd8ea5202366693b9d1dee1fe33b4d666` (`tests/r4d_ggml_wmma_device_test.cpp`:
  slice 73's `moe_i8` helper passed `true` for `Weight`'s `Ty` enum; the target is compiled by
  the full build, and the merged tree needs `kIq2`).
- Target tag `v2.11.0` commit `127f164786e107d2c93c7021d9711db1c06a4a43` ("Radiance 2.11.0");
  `v2.10.1` `fb0b4a3cfdf4f810592f1bdb3d02dd1f10fa8949`; `v2.10.0`
  `666dc20247b65154abd6723297995c761be7164f`; `v2.9.0`
  `acd90986892f8c6da16342989a24fc4850191d2a` (merge base of the daily line and `v2.11.0`).
- `git merge-base --is-ancestor v2.11.0 HEAD` -> rc 0 at the final commit.
- Reference resolution for 2.10.1-vs-2.9.0 conflicts: `night/56-upstream-210-merge`
  (`0b77bcde`, report `docs/reports/56-upstream-210-merge.md` at that branch). None of this
  merge's conflicts were pure 2.10.1-vs-2.9.0; the 56 resolutions were consulted for the
  overlapping files (`arch/deepseek41/deepseek41.cpp`, `libr4d/r4d_ggml_wmma.hip`,
  `tests/arch_test.cpp`).

## Conflict resolution table (8 files)

| File | Conflict | Resolution |
|---|---|---|
| `arch/common/rad_block_moe_q.h` | 1 hunk: `gq_exp.declare` call — ours passes `Geom gq` with `gq.w_bf16 = act_bf16()` (slice 6587ef94, DSpark MXFP4 gate rule); upstream v2.11 passes `gx` with `gx.w_bf16 = false` plus `relu2_round`, `active_rows_buf/off`, `act_limit` | Kept our `gq` (`w_bf16 = act_bf16()`, false in the quantised branch, equal to upstream) and added upstream's `relu2_round`, `active_rows_buf = w.eoff` / `active_rows_off = c.n_expert` (when `n_expert < n_expert_all`) and the combined `act_limit` (`relu2_limit` for ungated experts, else `swiglu_limit`). |
| `arch/deepseek41/deepseek41.cpp` | 4 hunks: (1) `Dsp::ffn_q` comment; (2) `s.cfg.allow_mxfp4` in `dsp_stage_ops`; (3) sizing-declare `index_runs`/`iparts` block + our CED shape-gate block; (4) `dsp_query` `col_f`/`norm_f` vs `cn_f` | (1) upstream comment wording; (2) our MXFP4 comment + `allow_mxfp4 = 1` followed by upstream's `DS_TRY(shared_iqr_pair(b, m, d.mw, "dspark_", d.Q))`; (3) upstream's `if (real) m.iparts = real->iparts;` (drops `m.irows = real->irows`, as v2.11 does; `index_runs` already caps the plane at `min(max_tok, real->irows)`) plus our CED block (`m.ced`, `ced_shape_gate`, `ced_cut`, log line); (4) upstream's `if (L.cn_f) ... else { col_f; norm_f; }` followed by our `d.ffn_q` issue with its comment. |
| `libr4d/r4d_ds41_ggml.hip` | 2 hunks (2.10/2.11 vs daily): (1) `Wq<GG_IQ2_XXS>::pre` — slice 71's `ubfe` field extraction + two-table grid/sign (`f.sm`) vs upstream's one-table `f.sel` + `f.sq` sign packing; (2) `gg_moe` WMMA branch — slice 73's `RADIANCE_MOE_IQ2_I8` path and stock `gg_launch_wm(s, ty, true, ...)` vs upstream's `gg_launch_wm(s, ty, mt, true, ...)` | (1) kept slice 71's `__builtin_amdgcn_ubfe` extraction with upstream's `sq` sign packing (`sg = sx \| (popcount(sx) << 7)`, `f.sq = sg \| (sg << 15)`, bfrag's `f.sq` shifts) and one table read (`tab + 16 * gi`); upstream's single 256-entry table and `TB = 256 * 16` stand. (2) kept the i8 branch (`ty == GG_IQ2_XXS && gg_moe_i8_on()`); the stock return takes upstream's `mt`; the i8 branch computes its own grid at the kernel's fixed MT=3 (`gxi = (T + 47) / 48 + L`) because `gg_wm_mt` can now choose 4 row tiles while `gg_wm_i8_kernel<3>` is the 3-tile instantiation. |
| `libr4d/r4d_ggml_wmma.hip` | 1 hunk: SA kernel gate — slice 29's measured `kGwSa = false` holdoff vs v2.11's new `if (sa)` (any grid) and one-token `iq2w_moe_ls_kernel` branch | Kept upstream's `if (sa)` gate, grid rule (`gy` walks whenever `T < ne`) and `iq2w_moe_ls_kernel` one-token branch; held off only the SA emit behind `if (kGwSa) { ... }` with the 52-row measurement comment, so LS stays active and SA stays off. |
| `tests/arch_test.cpp` | 2 hunks: include block (our `deepseek41.cpp` CED-gates include vs upstream's `flux2.cpp` include); tail appended suites (our 9 CED gate tests vs upstream's appended flux2/cohereasrv2/... suites) | Kept both includes (flux2 then deepseek41 block); kept both appended suites in order: our DeepSeek CED gates block, closed, then upstream's appended suite block, sharing the final `}`. |
| `tests/checkpoint_test.cpp` | 1 hunk: both appended a test at the same point (ours: `add_lora_merges_into_imported_fp8_and_mxfp4_targets_after_their_scales`; upstream: `a_plain_tensor_of_an_imported_checkpoint_pads`) | Kept both, our test closed, then upstream's test, sharing the final `}`. |
| `tests/deepseek41_test.cpp` | 1 hunk: both appended tests at the end (ours: 1214 chat format spellings; upstream: `ds41_dspark_fuses_only_resolved_chains_and_preserves_all_rows`) | Kept both, our test closed, then upstream's test, sharing the final `}`. |
| `tests/r4d_ggml_wmma_device_test.cpp` | 1 hunk: both appended a test at the end (ours: slice 73's `ggml_wmma_device_i8_moe_matches_the_dequant_within_quant_tolerance`; upstream: `ggml_iq3_xxs_device_rows_match_the_dequant_and_a_routed_row_is_the_gemm_s`) | Kept both, our test closed, then upstream's test, sharing the final `}`. The `moe_i8` helper's `Weight` constructor call was fixed to `kIq2` in `6c59506b`. |

Whitespace check at resolution time: `git diff --check` over the staged resolved tree exit 0;
`git diff --cached --check` afterwards still flags six upstream v2.11.0 files ending in a blank
line (`libv20/v20_gemm_fp8.hip`, `libv20/v20_gemm_mxfp4.hip`, `libv20/v20_quant_fp8.hip`,
`tests/v20_fp8_device_test.cpp`, `tests/v20_iqr_prefill_device_test.cpp`,
`tests/v20_mxfp4_device_test.cpp`); upstream bytes outside the conflict files, left untouched
(as in slice 56).

## Semantic merge notes

- **`step_ced` is a copied `step()` body.** The daily line's CED path duplicates v2.9's `step()`;
  `declare()`/`layer()` now carry v2.10/v2.11 declaration shapes, so two upstream changes were
  mirrored into `step_ced` by hand:
  - v2.10.0's row-sharded Engram (`Model::e_cols`, `L.e_gemm1`, `L.e_gath`, `m.ekv_part`,
    `L.e_kv_rows`) and the wide-step destination slice `bcol(m.ekv, 0, (c.hc + 1) * D, T)`
    (at TP4 the daily has `e_cols = 8960`, `e_n = 8960`);
  - v2.10.1's `k_gemm` issue over `rows` (the index-key GEMM is declared over `rows`, unpinned;
    the old `ctail ? m.work : rows` would issue past the declared M range).
- **v2.11's distributed-candidate layer is not mirrored into `step_ced`.** In `step()` each
  attention rank now scores only its slice of index runs into `m.sel_part` and `L.i_join`
  all-gathers the full selection into `m.sel`; the `index_topk` op is declared with two optional
  output buffers and `m.sel` is declared `[T + extra, itopk]`. `step_ced()` keeps the pre-merge
  per-run scoring into `m.sel` directly (each rank scores every run; `index_topk` still writes
  its one `sel` operand, and `m.sel` is large enough), so the CED path's results do not change;
  `m.sel_part`/`L.i_join`/`L.i_pad` stay unissued there. This is a deliberate merge simplification
  and a candidate for a follow-up A/B, not a dropped kernel capability.
- **v2.11's DSpark `quant_act_fp8` declaration is alongside our slice-6587ef94 declaration.**
  The daily line declares `d.act.q/s`, `mw.eff.q/s` and `d.ffn_q` unconditionally in
  `dsp_declare` (and `mw.h = d.act` carries the pair into the shared expert); upstream's new
  `if (s.cfg.expert_mx && !d.ffn_q)` block in `dsp_stage_ops` is then skipped (and would set the
  same pair where the daily declaration is absent). Both sides' `shared_iqr_pair` and
  `moe_iqr_pairs` calls for DSpark are kept.
- **`m.irows = real->irows` dropped as upstream v2.11 does**; our CED shape gate sits after
  `if (real) m.iparts = real->iparts;` in the sizing declare.
- **`ar_out_take` removal** in `declare()` (upstream v2.11) pairs with the new `issues_ar` rule
  in `rad_block_moe_q.h` (`ar_out_rows > 0` completely governs); our 42-ar row-cap semantics are
  preserved by `ar_out_rows = kArPcnMaxRows` at every world.
- Other auto-merged overlap files on this line (`core/config.cpp`, `core/engine_bringup.cpp`,
  `core/format/checkpoint.{cpp,h}`, `core/place/heat.h`, `core/rad_core.h`,
  `core/server/{admin.cpp,bridges.h,iface.h,oai.cpp}`, `core/text/tokenizer.cpp`,
  `libr4d/r4d_ar_mhc_pcn.hip`, `tests/chatparse_test.cpp`, `tests/tokenizer_test.cpp`) keep the
  daily line's additions (1214 `shape_v41`, `encode_prompt`/literal tokenization, 1214 fixtures)
  beside upstream's general changes; the 1214 chat/tokenizer tests pass.
- `core/text/chat.cpp` was named in the slice's expected conflict list but upstream v2.9..v2.11
  does not touch it (`git diff v2.9.0 v2.11.0 -- core/text/chat.cpp` empty); ours is unchanged.

## v2.11.0 DeepSeek changes: landed vs dropped

Landed (all v2.10.0/v2.10.1/v2.11.0 DeepSeek-area changes are in the merged tree):

- `arch/deepseek41/deepseek41.cpp`:
  - IQR/int8 routed experts: `moe_iqr_pairs`, `shared_iqr_pair`, `MoeQ::a8` wires, pair
    declaration calls in `layer()` and `dsp_stage_ops()`.
  - DSpark MXFP4 `quant_act_fp8` (`Dsp::ffn_q`), DSpark `shared_iqr_pair`, `cn_fin` fused tail
    and `cn_f` fused FFN norm in `dsp_stage_ops`/`dsp_query`, DSpark `L.kv_f`/`L.o_f` fused
    forms, `m.zero` gating of rope tables.
  - Replicated-candidate layer: `m.sel_part`, `L.i_join`/`L.i_pad`, `index_topk` optional second
    output, `m.sel` `[T + extra, itopk]`, `step()` split-run scoring + per-pass `all_gather`,
    attention-zero `m.zero` path, `m.zero` skipping `cs_a`/`cs_b` tables.
  - Rope positions from a work buffer: `comp_bpos` passed as `pos` through `rope_rows`,
    `norm_rope_rt`, `rope_rt` and `fused` (`m.bpos` on `k_f`/`l_f`).
  - Engram affine-plane notes (E4M3 codes with e8m0 scale per 32, not with fp8_e4m3 tables) and
    `embed_lookup_planes` E4M3 code support; relaxed post-collapse norm comments.
  - `ar_out_take` removal at the fused post-collapse-norm declaration (with the
    `rad_block_moe_q.h` `issues_ar` change).
  - MoeQ gate changes: `relu2_limit`/`relu2_round`, `act_limit` (`swiglu_step`/`swiglu_alpha`
    validation), `active_rows_buf/off`, `op_gu_relu2_fp8` fused MXFP4 w1 + clamped relu² + UE8M0
    FP8 quantiser (`moe_gemm_q_relu2_fp8`), `router_sigmoid_gemm_topk_scatter`, calibration row
    samples (`RADIANCE_CALIB_ROWS`).
- `libr4d/r4d_ds41_sparse.hip`: `ds41_index_score_decode` single-sequence FP8 score kernel
  (reach-limited, eight dots in flight), `ds_topk_select_512` / `ds_topk_low` / `ds_topk_reach`
  radix-select kernels with `index_topk_body`'s K == 512, M <= 8, C <= 16 * kDsChunk fast path
  (reusing the split scratch). Auto-merged; slice 79's sparse-sink changes are untouched
  (`git diff HEAD~2 -- libr4d/r4d_ds41_sparse.hip` adds only upstream's 272 lines).
- `libr4d/r4d_ds41_elem.hip` / `.inc`: `embed_lookup_planes` accepts `RAD_F8E4M3` codes (decoded
  with `ds_e4m3`; table may not be F8E4M3 with F8E4M3 codes), schema description updated.
- `arch/deepseek41/ds41_vision.h`: split error paths — "vision grid sizes disagree with patches"
  for `total != n`, new "vision merged rows exceed encoder pass capacity" for `rows > P / mm`;
  slice 68's `RAD_MAP_PAD` patch-weight padding is kept.
- `tests/deepseek41_test.cpp`, `tests/arch_test.cpp`, `tests/checkpoint_test.cpp`: upstream's new
  tests (split-index ownership/gather order, DSpark fused chains, flux2/cohereasrv2/etc.,
  sparse/checkpoint suites) appended beside ours.

Dropped / adapted on this line:

- The v2.11 distributed-candidate split is **not** applied in `step_ced` (see above).
- Slice 29's SA WMMA holdoff (`kGwSa = false`) stays over the v2.11 `if (sa)` gate; the new
  one-token LS kernel path remains active.
- Slice 71's `Wq<GG_IQ2_XXS>` `ubfe` preprocessing is kept combined with v2.11's `sq` sign
  packing (bit-identical to both sides).
- Slice 73's IQ2 int8 MoE path is kept and its grid pinned to the kernel's MT=3 instantiation.

## Per-area diffstat

`git diff --numstat b8e6fcff^1 6c59506b` (727 files, +146,877 / −12,238), top areas by churn:

| Area | Files | + | − |
|---|---|---|---|
| `libr4d/` | 77 | 42,295 | 3,928 |
| `tests/` | 131 | 33,020 | 1,292 |
| `core/` | 150 | 12,640 | 2,725 |
| `libv20/` | 15 | 7,744 | 580 |
| `libgeneric/` | 38 | 6,627 | 644 |
| `arch/mistrallarge5/` | 9 | 4,629 | 0 |
| `libr3d/` | 16 | 4,237 | 210 |
| `libavx/` | 28 | 3,870 | 284 |
| `libhalo/` | 27 | 3,160 | 417 |
| `libref/` | 18 | 2,869 | 139 |
| `integrations/` | 15 | 2,680 | 0 |
| `arch/common/` | 19 | 1,820 | 243 |
| `arch/deepseek41/` | 2 | 403 | 143 |
| `data/` | 32 | 731 | 125 |
| `docs/` | 10 | 481 | 53 |
| `abi/` | 11 | 765 | 46 |
| (remaining arch/vendor/tools/scripts/plugin/etc.) | — | — | — |

DeepSeek-area files (`arch/deepseek41`, `libr4d/r4d_ds41_sparse.hip`,
`libr4d/r4d_ds41_elem.{hip,inc}`, `tests/deepseek41_test.cpp`): 6 files, +1,136 / −222 against
the merged parent.

## Build gate — `radiance-1214-hip`

Build (full build done in the 32 GiB user scope as in slice 56; first call hit the 600 s tool
cap, second resumed and returned rc 0):

```bash
cd /home/don/llms/research/radiance-r25m/.worktrees/night/86-upstream-2110-merge
systemd-run --user --scope -p MemoryMax=32G -- bash -c 'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201'
systemd-run --user --scope -p MemoryMax=32G -- bash -c 'cmake --build build -j8'
```

Then the gate itself:

```bash
cd /home/don/llms/research/harbor
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/86-upstream-2110-merge --json
```

Result (`rc=0`):

```json
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/86-upstream-2110-merge",
  "startedAt": "2026-12-20T14:53:58.386Z",
  "ms": 933,
  "steps": [
    {
      "id": "configure",
      "cmd": "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 > /tmp/1214-hip-configure.log 2>&1",
      "exit": 0,
      "ms": 506,
      "status": "passed",
      "tail": []
    },
    {
      "id": "build",
      "cmd": "cmake --build build -j8 > /tmp/1214-hip-build.log 2>&1 && test -x build/bin/radiance",
      "exit": 0,
      "ms": 427,
      "status": "passed",
      "tail": []
    }
  ],
  "digest": "a7b11cfa84972ebc"
}
```

## Host tests

Command:

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test|chatparse_test' --output-on-failure
```

Exact result (`rc=0`): 16 tests run, `100% tests passed, 0 tests failed out of 16`, total real
11.84 s:

```text
1/16 Test #156: arch_test ........................   Passed    2.79 sec
2/16 Test #198: ref_test .........................   Passed    0.78 sec
3/16 Test   #3: chatparse_test_perf ..............   Passed    0.29 sec
4/16 Test #132: chatparse_test ...................   Passed    2.93 sec
5/16 Test #158: bailing_hybrid_arch_test .........   Passed    4.36 sec
6/16 Test #159: breeze_arch_test .................   Passed    0.00 sec
7/16 Test #161: deepseek41_test ..................   Passed    0.04 sec
8/16 Test #169: fishomni_arch_test ...............   Passed    0.01 sec
9/16 Test #170: flashvsr_arch_test ...............   Passed    0.02 sec
10/16 Test #171: flint_arch_test .................   Passed    0.28 sec
11/16 Test #178: laguna_arch_test .................   Passed    0.15 sec
12/16 Test #193: qwen3vl_arch_test ...............   Passed    0.01 sec
13/16 Test #207: spark25_arch_test ...............   Passed    0.01 sec
14/16 Test #211: voxcpm2_arch_test ...............   Passed    0.04 sec
15/16 Test #213: wan_arch_test ...................   Passed    0.00 sec
16/16 Test #217: zimage_arch_test .................   Passed    0.02 sec

100% tests passed, 0 tests failed out of 16
```

Direct binary totals from the built worktree:

```text
build/tests/arch_test:        417817 check(s) over 362 case(s) (2 skipped) in 2.57 s
build/tests/deepseek41_test:  11343 check(s) over 19 case(s) in 0.04 s
build/tests/rad_suite_legacy -perf_ --suite chatparse_test:
                              27915 check(s) over 84 case(s) in 2.87 s
build/tests/rad_suite_tokref chat_1214_accepts_the_picture_marker_in_text:
                              8 check(s) over 1 case(s)
```

The deepseek41 binary includes both our retained cases (`ds41_vision_patch_weight_declares_column_pad_to_multiple_of_eight`,
`ds41_chat_format_matches_the_1214_encoder_spellings`, …) and upstream's new cases
(`ds41_split_index_preserves_run_ownership_and_gather_order`,
`ds41_dspark_fuses_only_resolved_chains_and_preserves_all_rows`, …). The 1214 parity cases in
`chatparse_test` passed, including `deepseek41_1214_matches_the_official_encoder_and_tokenizer`,
`deepseek41_1214_keeps_a_literal_image_marker_as_text` and
`deepseek41_1214_replays_json_string_tool_call_arguments`. Also run for the image-marker
behaviour: `ctest -R 'tokenizer_test|chat_test'` 5/5 passed.

## Daily-line features still present

- 1214 `shape_v41` path and the 1214 literal image-marker text: `core/text/chat.cpp`
  (`shape_v41` at :884, `kImgLiteralSentinel` at :30), `core/text/tokenizer.cpp` /
  `core/server/oai.cpp` `encode_prompt` + literal split, tests passing (above).
- Hyperloom kernel fast paths:
  - `libgeneric/gen_ngram_ids.hip` blob `45359d0dd6479b3d794e34f83b92e5c30064b946` — unchanged
    from slice 85 (upstream v2.11 did not touch the file).
  - `libr4d/r4d_gemm_mxfp4a8_gemv.hip` blob
    `1c946245fc54b03a5edbe558ce8b1642f41b10be` — unchanged from slice 85 (upstream v2.11 did not
    touch the file).
  - `libr4d/r4d_ds41_sparse.hip` — slice 79's sparse-sink port (`e254bb51`) plus upstream's 272
    lines; merged blob `a2060363a13b505a37723f5ffd505b27cdd071ed`, with `ds_wm_ld_f8`,
    `ds_wm_ld_bf16`, `ds_load_tr` bypass and the RNE bf16 P-tile intact.
- CED prefill concurrency (`ced_shape_gate`, `step_ced`, `ced_split_gate`, `pass_key`), DSpark,
  slice 71/73 IQ2 kernels: present and compiled; tests pass.

## Daily state (unchanged)

No GPU window, no promotion, no config/freeze change. Read-back after the merge:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

systemctl --user is-active serve-watchdog.timer   -> active
systemctl --user is-enabled serve-watchdog.timer  -> enabled
running daily: /home/don/llms/research/radiance/ds41-daily/ds41-1214-marker-literal-20261218
               (daily-host.yaml, RADIANCE_DS41_CED= unset, RADIANCE_R4D_MOE_LIVE=1)
```

## Deferred

- GPU/boot gates are deferred: this is a host build/merge check only. The merged GPU paths need a
  later spare-`8011`/window run: v2.11's `ds41_index_score_decode` and `ds_topk_select_512`,
  `index_topk` distributed-candidate split in the stock (non-CED) prefill path, `m.zero` rope
  table skip, v2.11's IQR/int8 routed-expert pairs, `embed_lookup_planes` E4M3 Engram codes,
  `moe_gemm_q_relu2_fp8` and the MoeQ/router/calibration-row additions, plus the CED-path
  Engram `e_cols` and `k_gemm` rows mirrors.
- No e2e/quality gate, no daily promotion, freeze refresh, goal/queue change, or GPU test run in
  this slice.
