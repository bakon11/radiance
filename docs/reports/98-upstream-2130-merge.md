# 98 — Merge upstream Radiance v2.13.0 onto the daily line

**Status:** complete — upstream `v2.13.0` (`fdf733d9`) merged into the daily line at
`a58ab85b` with a `--no-ff` merge commit `aad723d2`; the single conflict
(`arch/deepseek41/deepseek41.cpp`) resolved keeping both sides, and follow-up
`12895277` mirrors upstream 2.13's GLP control-vector steering into the daily
CED prefill path and removes the duplicate cut-layer collapse declaration.
Promoted kernel files are byte-identical to `a58ab85b`;
`radiance-1214-hip` gate passed (`cc20b04496afd59f`); host tests 23/23 passed;
no GPU opened; daily `:8010` unchanged and healthy.

**Merge commit:** `aad723d2` (parents `f1012524` kickoff commit on `a58ab85b`,
and `fdf733d9` v2.13.0)
**Follow-up commit:** `12895277` (GLP control vector mirrored into `step_ced`,
duplicate cut-layer `cv_cn` suppression)
**Branch:** `night/98-upstream-2130-merge`
**Base:** `night/92-upstream-2121-merge` @ `a58ab85b` (v2.12.1 daily line)
**Date:** 2026-12-23.

## Kickoff brief

Task as understood: merge upstream Radiance 2.13.0 (`fdf733d9`, tag `v2.13.0`,
232 files, +14210/-1788) onto the daily line at `a58ab85b` with a `--no-ff`
merge commit, resolving the dry `merge-tree` conflict in
`arch/deepseek41/deepseek41.cpp` so that upstream 2.13 behavior and all daily-line
features survive (CED prefill split, DSpark hybrid/MXFP4, 1214 config/literal
image marker, slices 86/88 engine/scheduler/chat work, promoted kernels).
Audit auto-merged files for silent loss in `arch/deepseek41`, `core/sched`,
`core/engine*`, `core/format/checkpoint*`, `core/server`, `core/text/chat.cpp`,
`core/rad_core.h`, and the promoted kernel files. Prove the promoted kernel
blobs/greps survived. Run the `radiance-1214-hip` build gate (build-only, no
GPU opened), host ctest regex
`ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test|engine_e2e_test`
plus any new 2.13 tests, enumerate 2.13 changes and superseded daily changes in
this report, append one `MEMORY.md` line, commit and push to `fork`.

Acceptance: `v2.13.0` and `a58ab85b` are both ancestors of `HEAD` and the merge
commit has both parents; promoted kernel files carry daily-line changes; gate
passed with digest quoted; host tests pass with totals quoted; report lists
conflict resolution and 2.13 changes; branch pushed to fork; daily `:8010`
untouched and healthy.

## Merge

- Merge commit `aad723d2` has parents `f1012524` (empty kickoff commit on
  `a58ab85b`) and `fdf733d9` (`v2.13.0`). `git merge-base --is-ancestor v2.13.0
  HEAD` and `--is-ancestor a58ab85b HEAD` both succeed.
- Dry `git merge-tree --write-tree a58ab85b v2.13.0` reported exactly one
  content conflict: `arch/deepseek41/deepseek41.cpp`. All other 231 files
  auto-merged.
- Upstream release delta: `232 files changed, 14210 insertions(+), 1788 deletions(-)`.
- Kickoff commit `f1012524` carries this slice brief in its commit body.

## Conflict resolution — `arch/deepseek41/deepseek41.cpp`

Located in `layer()` at the attention collapse site (`deepseek41.cpp:1848-1870`).
Both sides declare a fallback collapse + norm when no fused post exists; upstream
2.13 adds a GLP control-vector re-collapse (`cv_cn`) beside the fused `pcn_a`
post, while the daily line keeps the CED cut-layer unfused `cn_a` for the band.

Resolved hunk (verbatim, as committed in `aad723d2`, with the follow-up
duplicate suppression in `12895277`):

```cpp
        /* attention.ced_replay: the cut layer's fused collapse+norm is issued at the end of the
         * previous layer's body, over every row; the decoder band re-enters the layer from its own
         * staged rows, so it needs the unfused form to rebuild xn there. Idempotent with the fused
         * op, and declared only for the split (the default graph is unchanged). */
        if (!L.pcn_a || (m.ced && l == m.ced_cut))
            L.cn_a = collapse_norm(b, m, T, L.attn_norm, m.h0, m.pre_f, m.xcol, m.xn);
        /* pcn_a collapses the streams before the previous layer's fold projects them; a steered
         * step collapses them again after it. The CED cut layer already declares its unfused
         * collapse as cn_a (daily CED band), which is issued after the fold as well. */
        if (L.pcn_a && !(m.ced && l == m.ced_cut) && m.cv_on &&
            HcProject::layer_active(m.cvec, l - 1) &&
            !(L.cv_cn = collapse_norm(b, m, T, L.attn_norm, m.h0, m.pre_f, m.xcol, m.xn))) {
            fprintf(stderr, "radiance: deepseek41: no mhc_collapse_rmsnorm beside the fused "
                            "post -- this rank cannot serve the control vector\n");
            return RAD_E_UNSUPPORTED;
        }
```

No conflict marker remains in the tree. Blob evidence for
`arch/deepseek41/deepseek41.cpp`: stage 1 (merge base v2.12.1) `5e401549`,
stage 2 (daily `a58ab85b`) `17882cb4`, stage 3 (upstream `v2.13.0`) `94684f57`;
resolved merge blob at `aad723d2` is `d2592197` (diff vs upstream = 826+/3−,
the daily delta; diff vs daily = 85+/6−, the 2.13 delta). After follow-up
`12895277` the `HEAD` blob is `9065fabe` (+29/−5 over `aad723d2`).

### Follow-up `12895277` — GLP in `step_ced` (self-review finding)

A fresh reviewer rejected `aad723d2` on two points; both were fixed in
`12895277` before the final gate/tests:

1. **Silent upstream feature loss in the CED path.** `step_ced()` is a copied
   `step()` body (MEMORY note from slice 86). Upstream 2.13's new GLP control
   vector (`steer`, `L.cv_attn`, `L.cv_fold`, `nx->cv_cn`, `fin_redo`) was wired
   only into `step()`, while `probe()` advertises `control_vector_ok = 1` and
   `control_vector_glp = "dsv41"` for this arch. Any single-chunk CED prefill
   (`n_tok > 1024`, `n_out <= 1`) ran `step_ced()` and served the prompt
   unsteered. Mirrored the same wiring into `step_ced()`: `steer`/`fin_redo`
   state, `cv_w` disabling the fused `ar_pcn_f` for the companion writer,
   `L.cv_attn.step(x, batch, 0, T)`, the `post_f` fold site with `cv_cn`
   re-collapse, and `if (m.pcn_fin && !fin_redo)` for the final norm.
2. **Duplicate cut-layer collapse op.** Keeping both conditions declared both
   `L.cn_a` and `L.cv_cn` with identical `collapse_norm()` operands for the CED
   cut layer, so a steered `step()` issued the same collapse twice. Guarded
   `cv_cn` with `!(m.ced && l == m.ced_cut)` because `cn_a` is already declared
   there and issued after the fold in both `step()` and `step_ced()`.

Caveat: `deepseek41_test`'s GLP suite uses a 4-layer model whose CED gate yields
`cut=-1` and max 40 rows, so it does not exercise `step_ced()` with GLP; the
mirror is verified by inspection and the gated build, not by a CED+GLP runtime
test.

## Audit of auto-merged files

For every file changed on both sides since `v2.12.1` (16 files), every added
line from each parent is present in the merged tree (scripted line-set check:
`arch/common/rad_block_moe_q.h`, `arch/deepseek41/deepseek41.cpp`,
`core/config.cpp`, `core/engine_bringup.cpp`,
`core/format/checkpoint.{cpp,h}`, `core/rad_core.h`,
`core/sched/scheduler.cpp`, `core/server/{admin.cpp,bridges.h,iface.h}`,
`tests/{arch,chatparse,checkpoint,config,deepseek41}_test.cpp`). No daily-only
file was modified or dropped; no upstream-only file was modified.

- `core/text/chat.cpp` was **not changed by upstream 2.13** (diff empty); the
  daily 1214 path (826-line delta) is untouched. 2.13 text changes are in
  `core/text/chatfmt.{h,cpp}` and `chatparse.cpp`.
- `core/sched/scheduler.cpp` retains the full 2.13 restructure (pre-reclaim,
  uncovered-stream hold_decode, two-attempt loop, `prefill_active_locked`), and
  the daily-only delta is intact (diff vs upstream = 2 lines).
- `core/format/checkpoint.cpp` retains both upstream 2.13 LoRA scaling
  (`lora_alpha`, rsLoRA rank/alpha patterns via `pair_scale`) and daily
  imported-weight staging (`WeightLora`, `lora_patches_`, `apply_weight_loras`).
- `arch/common/rad_block_moe_q.h` keeps the daily producer-geometry rule
  `gq.w_bf16 = act_bf16()` alongside upstream 2.13's GLM router scoping and
  sigmoid logit-bias changes.

## Upstream 2.13.0 areas landed

- **DeepSeek-V4.1 (`arch/deepseek41/deepseek41.cpp`, `ds41_vision.h`)**:
  GLP control-vector support (`cv_fold`/`cv_cn`/`cv_attn`, `m.cvec`/`m.cv_on`,
  `steer`, `fin_redo`, refusal beside DSpark, probe `control_vector_ok=1` /
  `control_vector_glp="dsv41"`); include move to `rad_expert_split.h` under
  `abi/` and `<arch/rad_block_hc.h>`. Vision tower folds `silu`+`mul` into
  `act_mul`, residual add into the output GEMM, and `gelu` into `merger1`.
- **Scheduler**: `IKVManager::prereclaim` + `KVBinding` forward; lone
  multi-chunk prefill prereclaim at admission; uncovered-KV-streaming detection
  and `hold_decode`; hold-aware `behind_pf`/`behind_dec`; two-attempt scheduling
  loop with fallback; `prefill_active_locked()`; `step()` clock starts at entry
  so KV-loan reclaim is charged to `step_ns`; `step_next_locked` returns to
  `step()` when decoders are held.
- **Engine / bringup / server**: `loan_tick` respects
  `prefill_active_locked()`; `host_pinned_bytes()` counts the encoder tower once;
  shared replicated encoder tower (`shared_towers`, `host_pool_total_mib_for_rank`);
  expert-split kernel refusal against `kRadExpertLimitsGroupedGemm`;
  `--per-card-budget` per-card sizing and heavy-spill prefill-ring skip; KL
  corpus pictures (`mm::Processor`, `--mm-max-patches`); LoRA snapshot
  `reclaim_host_room`; `in.samplers` unconditional; audio `voices`/`voice_free`;
  video `max_long_chunks`/`keyframes_with_refs`.
- **Checkpoint**: `moe.expert_hidden_dim_per_layer.<L>` validation; safetensors
  `set_allow_missing_shards`/`missing_shards`; `add_lora` reads
  `adapter_config.json` scaling (`lora_alpha`, rank/alpha/rsLoRA patterns,
  finite checks, effective scale log) and `target_parameters` matches `.weight`.
- **Server**: image-edit `mask_feather`, `mask_crop`/padding, `strength`
  conditioning; video long-chunk/keyframe-ref caps and per-job phase/progress;
  audio voice caps and `/v1/audio/voices` builtin list; `bridges.h` one-call
  truncation when `parallel_tool_calls` is false; `http.cpp` `SO_REUSEADDR`
  (drops httplib default `SO_REUSEPORT`); `oai_responses.cpp` invalid historical
  `function_call.arguments` wrapped as `{"_raw": ...}`; admin capabilities and
  dashboard bundle hash.
- **Chat formatting/parsing (`chatfmt`, `chatparse`, not `chat.cpp`)**: call
  channel handling, unconstrained grammar and `tool.tool` leniency.
- **rad_core.h / MoE block**: `VideoGenPass` continuation layout,
  audio/video long fields, `host_pool_total_mib_for_rank`, `kld_progress`,
  `per_card_budget`; GLM router unscoped stem + legacy fallback; removed
  qwen4exp `plain_bf16_view` probe; sigmoid router logit-bias fused scatter at
  `n_group <= 1`.

## Superseded / duplicated daily changes (not silently dropped)

- `arch/deepseek41/deepseek41.cpp` conflict: both sides kept; upstream `cv_cn`
  suppressed only where the daily CED cut layer already declares the equivalent
  `cn_a` (no behavior dropped, duplicate op removed).
- `arch/deepseek41/deepseek41.cpp` daily `dspark` group-128 predeclarations
  (removed in slice 92's `723503a1`) stay retired in favour of upstream
  `RAD_MX_GROUP`/`ue8m0` `MoeQ` ownership; 2.13 keeps that ownership and drops
  the remaining `plain_bf16_view` probe. Daily `gq.w_bf16 = act_bf16()`
  producer rule remains.
- `core/format/checkpoint.cpp`: daily `add_lora` alpha/r scale logic is
  superseded by upstream `pair_scale` (rank/alpha agreement, rsLoRA patterns);
  daily imported-weight staging remains and now inherits upstream scaling.
- `arch/common/rad_expert_split.h` moved to `abi/rad_expert_split.h`; daily's
  `expert_split` call in `deepseek41.cpp:1160` is unchanged and uses the shared
  ABI header. The old daily include line is the only daily line dropped by the
  merge.
- No verbatim duplicate feature found between daily and upstream 2.13 deltas;
  all daily CED/DSpark/1214-kernel behavior is retained.

## Promoted-kernel proof

Upstream 2.13 did not touch the three promoted kernel files (their `v2.13.0`
blobs equal `v2.12.1`). Resolved tree equals `a58ab85b` byte-for-byte; no
resolution was needed:

| File | `a58ab85b` / `HEAD` blob | upstream `v2.13.0` blob |
|---|---|---|
| `libr4d/r4d_ds41_gg_mr_forms.h` | `38d8e474a1087c84c0871088c1cd8b2b88be9cd3` | `18c5129e1f53291462a3feaf0b896d5619727312` |
| `libr4d/r4d_ds41_ggml.hip` | `0e41d65b0284da43728d91ea0df08b6d3a24749b` | `b2d75cbf8485d84b280a8b788aaab38750d4e71d` |
| `libr4d/r4d_ggml_wmma.hip` | `2b5c0306ec24df3e53795182e6741ac3e639f30d` | `09c79cb970a776c217f75c244924934b7915c576` |

Grep evidence in `HEAD`:

- `libr4d/r4d_ds41_gg_mr_forms.h:15`: `#define R4D_GG_MR_FORMS_N 274` (slice-87
  GGML form table).
- `libr4d/r4d_ggml_wmma.hip:1216`: `const bool dx = iq2w_kw(K) == 8 && nb > KW
  && nb <= kGwDxMaxNb && (T <= top_k || AR <= 2) && T <= kGwListMax;` (slice-89b
  `iq2w_kw(K)==8` dx guard).
- `libr4d/r4d_ggml_wmma.hip:1024,1056,1171,1285,1311`: `iq3w_kernel`,
  `iq3w_moe_ls_kernel`, `r4d_ggml_wmma_moe_iq3` and `GW_MOE_I3` (slice-89
  IQ3_XXS WMMA decode path).
- `libr4d/r4d_moe_mxfp4.hip:2698,2895,3151`: `moe_mxfp4_small_kpar_decode_kernel`,
  its dispatch, and the 768×4096 relu2 heuristic (slice 88 / upstream 2.12).

## Gate and tests

Pre-warm build (32 GiB scope, no card opened, full build from fresh worktree):

```bash
systemd-run --user --scope -p MemoryMax=32G -- bash -c \
  'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 && cmake --build build -j16'
```

Harbor gate from `/home/don/llms/research/harbor` (run after `12895277`):

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/98-upstream-2130-merge --json
```

Result (`rc=0`): `verdict: pass`, `status: passed`, `recipe: radiance-1214-hip`,
configure 603 ms exit 0, build 550 ms exit 0, total 1154 ms.

**Gate digest: `cc20b04496afd59f` — passed.**

Host tests from the gated build (`rc=0`):

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test|engine_e2e_test' --output-on-failure
```

Exact totals:

```text
100% tests passed, 0 tests failed out of 23
Total Test time (real) = 130.99 sec
```

Named suites passed: `arch_test` 2.73 s, `engine_e2e_test` 117.90 s, `ref_test`
0.74 s, `sched_test` 0.72 s, `deepseek41_test` 0.10 s, `chatparse_test` 3.01 s,
`config_test` 0.06 s (plus 16 related perf/config/arch variants matched by the
regex). `deepseek41_test` standalone: 20861 checks over 33 cases in 0.10 s.

## GPU / daily state

No GPU opened: only the HIP `gfx1201` compile gate (no card opened) and host
ctest ran. No daily config, freeze, or serve was changed. Read-back at the end:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

systemctl --user is-active serve-watchdog.timer   -> active
0.0.0.0:8010 LISTEN radiance pid 1545060
```

## Files touched

- Merge-resolved / follow-up: `arch/deepseek41/deepseek41.cpp`
- Auto-merged upstream 2.13 files (231 files; full `v2.12.1..v2.13.0` surface),
  including `arch/common/rad_block_moe_q.h`, `core/config.cpp`,
  `core/engine_bringup.cpp`, `core/format/checkpoint.{cpp,h}`,
  `core/rad_core.h`, `core/sched/scheduler.cpp`, `core/server/*`, tests.
- `docs/reports/98-upstream-2130-merge.md`
- `MEMORY.md`
