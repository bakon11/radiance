# 92 — Merge upstream Radiance v2.12.1 (DeepSeek fixes) onto the daily line

**Status:** complete — upstream `60883f88` (v2.12.1, containing v2.12.0 `45bdf760`) merged into
the daily line with a `--no-ff` merge commit; 16 conflicts resolved keeping both sides; promoted
kernel files unchanged from `be8daad7`; `radiance-1214-hip` gate passed (`8882657195104ce9`);
host tests 23/23 passed; no GPU opened; daily `:8010` unchanged and answering.
**Merge commit:** `ea301b64` (parents `b591bb3a` kickoff commit on `be8daad7`, and `60883f88`)
**Branch:** `night/92-upstream-2121-merge` (follow-up fix `723503a1`; report/MEMORY commit on top)
**Base:** `night/89b-moe-dx-kw-guard` (`be8daad7`, freeze `ds41-1214-s89b-moe-gemm-20261222`)
**Date:** 2026-12-22.

## Kickoff brief

Task as understood: merge upstream Radiance 2.12.1 (`60883f88`, containing 2.12.0 `45bdf760`)
onto the daily line at `be8daad7` with a merge commit, resolving the 16 merge-tree conflicts so
upstream 2.12 DeepSeek/engine/scheduler/chat behavior and the daily line's slices 86/88, 1214
config/literal image-marker behavior, CED replay, DSpark MXFP4 support, and promoted kernel fast
paths all survive. Audit the `libr4d/r4d_moe_mxfp4.hip` conflict; prove the promoted kernel files
(`r4d_ds41_gg_mr_forms.h`, `r4d_ds41_ggml.hip`, `r4d_ggml_wmma.hip`) are byte-identical to
`be8daad7`; run the `radiance-1214-hip` build gate (build-only, no GPU), run host
`ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test|engine_e2e_test`,
enumerate upstream changes and superseded daily changes in this report, append one `MEMORY.md`
line, commit and push the branch to `fork`.

Acceptance: both `60883f88` and `be8daad7` are ancestors of `HEAD`; the merge commit has both
parents; the three promoted kernel files carry the daily-line changes (differ from upstream only
by our slices); gate digest quoted; all seven named test suites pass from the gated build; report
lists every conflict resolution and upstream DeepSeek changes; branch pushed to `fork`; daily
port 8010 unchanged, resident model answering, watchdog active.

## Merge

- Merge commit `ea301b64` has parents `b591bb3a` and `60883f88`. `b591bb3a` is the empty kickoff
  commit on `be8daad7`, so `be8daad7` is an ancestor of `HEAD` through the first parent and
  `60883f88` is the second parent. `git merge-base --is-ancestor 60883f88 HEAD` and
  `git merge-base --is-ancestor be8daad7 HEAD` both succeed.
- A dry `git merge-tree --write-tree be8daad7 60883f88` reported the 16 conflicts below.
- Follow-up commit `723503a1` fixes a DSpark MXFP4 activation-pair collision found by self-review
  (see conflict 2 and "Self-review" below).
- Upstream release diff surface: v2.11.0→v2.12.0 `461 files changed, 84933 insertions(+),
  5552 deletions(-)`; v2.12.0→v2.12.1 `91 files changed, 2284 insertions(+), 610 deletions(-)`.

## Conflict resolutions

Every conflict below was resolved keeping both sides unless noted; no conflict marker remains in
the tree and no file outside the merge surface, the report, or `MEMORY.md` was edited.

| File | Resolution |
|---|---|
| `arch/common/rad_block_moe_q.h` | Kept the daily producer-geometry rule `Geom gq = g; gq.w_bf16 = act_bf16();` and upstream's new `calib` argument `c.calib && calib_bf16()` to `gq_exp.declare` (with `gq` as the geom). |
| `arch/deepseek41/deepseek41.cpp` (3 hunks) | (a) Layer cut: kept daily CED `if (!L.pcn_a || (m.ced && l == m.ced_cut))` unfused `collapse_norm`, and took upstream's generalized `else if (l > 0 && !L.e_ids && ar_pcn_world(m))` (upstream dropped the daily `m.g.world == 3` qualifier and generalized the comment to every attention-zero rank). (b) `dsp_stage_ops`: replaced the daily inline DSpark MXFP4/i8 declaration block with upstream's `declare_experts(b, m, L, l, s, d.mw, true)`, which absorbed that block (encoding detection, `allow_mxfp4`, `shared_iqr_pair`, `probe`, `quantize_expert_input`, `moe_iqr_pairs`). (c) `dsp_query`: took upstream's removal of the duplicate `if (d.ffn_q) ...; L.moe.step(x, batch);` tail because upstream now issues them in both the `L.pcn_f` and non-`pcn_f` branches. Follow-up `723503a1`: dropped the daily unconditional `dspark_ffn.q/s` + `dspark_expert_ff.q/s` group-128 predeclarations and `d.ffn_q` op from `dsp_declare`, so upstream `declare_experts`'s enabled MXFP4 path declares both activation pairs at `RAD_MX_GROUP` (32) with `ue8m0` and `MoeQ::declare` owns the single quantiser; the non-enabled fallback still declares its own group-128 pair + `d.ffn_q`. |
| `core/device/aql.cpp` | Kept the daily `queue_kargs`/`all_fit` logic and took upstream's chain slot bound `r.karg_len > (r.chain ? RAD_CHAIN_KARG_OFF : kKargSlot)` so a chained record fits in the queue slot. |
| `core/engine.cpp` | Took upstream v2.12.1's strict FIFO `CardGate` check `git->second->waiting.load(acquire) > 0` in `tp_gate_contended`; this supersedes the daily `writers_waiting` check written against the old writer-preferring gate. |
| `core/engine_draft.cpp` | Took upstream's extended context-pass comment (mentions `--draft-max-lanes` `block_skip_` and invalidating the range at the committed end); daily `BuildFault` per-sequence fail/cancel handling merged elsewhere and kept. |
| `core/format/checkpoint.cpp` (2 hunks) | Kept both new helpers: restored complete bodies for daily `apply_weight_loras` and upstream `convrot_hadamard_inplace`; in `ckpt_rows_f32` kept daily `apply_weight_loras(w, r0, nr, out)` followed by upstream's ConvRot Hadamard un-rotation. |
| `core/rad_core.h` | Took upstream `bool prefill_tail_64 = false;` field; daily config fields (`prefill_staging`, 1214 values) retained by the merge. |
| `core/runtime/ctx.h` | Took upstream comment indentation for `kTapes = 256` (semantics identical on both sides; 48→256 already present). |
| `core/sched/ngram.cpp` | Took upstream formatting of `NgramIndex::may_repeat`; daily and upstream added the same function (deduplicated to one). |
| `core/sched/ngram.h` | Took upstream comment formatting for `may_repeat`; one declaration remains. |
| `core/sched/scheduler.cpp` (3 hunks) | Took upstream `block_skip_` in `block_context()`, upstream `block_cancel()` clearing `block_skip_`, and upstream's extended `block_end()` comment; daily ahead/hybrid/fault/prefill behavior merged elsewhere and kept. |
| `core/sched/scheduler.h` (2 hunks) | Took upstream doc comments for `block_context()` and `block_end()`; daily declarations retained. |
| `core/text/chat.cpp` | Kept the daily 1214 branch call `parse_messages(v41 ? flat : msgs)` and upstream's `parse_messages` lambda escaping `<｜deepseek_image｜>` in content/reasoning/content_parts when the template carries both the marker and the `Message content contains image special token` check; the second upstream call in the lead-system retry uses `parse_messages(merged)`. Both mechanisms coexist: the 1214 `render_v41` path uses the daily sentinel/direct render, the lift parser path gets upstream's escape. |
| `libr4d/r4d_moe_mxfp4.hip` | Conflict was a single blank line before `int table`; resolved to one blank line. Content is upstream v2.12.0's file (already containing the slice-88 `moe_mxfp4_small_kpar_decode_kernel`, 4096/768/256/10 dispatch and `kk[0]==768 && nn[0]==4096` heuristic, plus upstream `offset[0]` normalization, `top_k <= 32`, pitched-shape `< K`/`< N` guards, `StageK <= 256` wave cap, `% 256 != 0` dispatch and broad pipe selection). Verified by `git diff 60883f88 -- libr4d/r4d_moe_mxfp4.hip` = only the blank-line removal. |
| `tests/arch_test.cpp` | Kept both includes: daily DeepSeek-V4.1 CED test include block (with `-Wunused-function` pragma and `#undef DS_TRY`) and upstream MiniCPM5-MoE include; upstream hash updates merged elsewhere. |
| `tests/config_test.cpp` | Took upstream comment "the hybrid is on by default"; daily retired-flag assertions and `--prefill-staging` legal value retained. |

## Upstream 2.12.0 / 2.12.1 areas landed

### DeepSeek-V4.1 (`arch/deepseek41/deepseek41.cpp`, all in 2.12.0; none in 2.12.1)

- **DSpark coupled propose**: `Dsp::{draws, state, propose, q_temp}`, env `RADIANCE_DS41_DSPARK_CAND`
  and `RADIANCE_DS41_COUPLE_QTEMP`, rejection with `dspark-walk`, `dflash_couple_propose`
  declaration/issue in `dsp_query`, and whole-block/seq-id requirement.
- **DSpark fusion / placement**: `pcn_f` fused post-collapse and `mix_f` issued beside the MoE
  via `MoeQ::Beside` in `dsp_query`.
- **Output groups**: `output_group()` / `issue_output_groups()` with strided cast temp when
  `m.gr > 1` and weight is quantised; used by trunk and DSpark.
- **Activation reuse / query norm**: `reuse_context`, `reuse_kv`, `reuse_qb`, `plan_query_pairs()`,
  `query_norm_pair()` / `issue_query_norm()` sharing exact-shaped dense activation pairs.
- **Head path**: `logits_head()` / `issue_head()` — quantised head runs `linear()` to BF16 temp
  then casts to FP32; GGUF head uses `logits_gemm_ggml`; used by trunk and DSpark.
- **`declare_experts()` refactor**: checkpoint-encoding detection via `weight_enc`,
  `allow_mxfp4 = 1`, `expert_labels()` rate/order labels, `RADIANCE_DS41_EXPERT_RATES`,
  `custom_split` guard, `cfg.quantize_expert_input = 1` for MXFP4/i8, shared IQR pair, DSpark
  MXFP4 declaration and router row-order permutation.
- **`ar_pcn_world` generalized** (attention-zero rank fusion no longer limited to `world == 3`),
  `ar_pcn6` world-6 fused post-collapse, IQR scale-group-aware dense pairs, and vision tower layer
  count offset by DSpark stages (`n_layer + dsp.n_stage`).
- Daily-only CED replay (`attention.ced_replay`, `ced_band_rows`, `ced_force`, env
  `RADIANCE_DS41_CED`, `ced_shape_gate`, `ced_band_geom`, `ced_wskip`, `step_ced`, `pass_key`)
  survived untouched; the only edit in that area is the conflict merge keeping upstream's
  generalized `ar_pcn_world` alongside the daily CED unfused cut-layer norm.

### Scheduler / ngram / batch

- **2.12.0**: `NgramIndex::may_repeat` + `SchedReq::guard_ix` + ahead-hybrid guard;
  `--draft-max-lanes` whole-step skip (`block_skip_`, `block_begin`, `block_context` null,
  `block_end` range invalidation, `block_cancel`/`serial_cancel`, `draft_range`,
  `block_context_skipped`, engine notice/fail handling); `--prefill-tail-64` editable cut;
  prefill staging tail shift (`stage_rows_`) and lone-cold prompt rebalance; defaults
  `prefill-span-first` on, `draft-hybrid` on, prefill-interleave `auto:0.25`; preemption admission
  (`preempted_could_prefill`, `took_.clear`), prefix-cache reset epoch, waiting vector growth,
  `fail_request`, `BuildFault` plumbing for serial/block passes, fixed draft-depth cut; retired
  flags `--mixed-step-target-ms`, `--long-prefill-token-threshold`, `--prefill-room-gate`,
  `--sched-policy`; added `--prefix-cache-ttl-stop`, `--edit-lora`, `--prefill-tail-64`;
  `batch.cpp/h` `derives_conv_state_index_`, FULL-KV pitch clamp to `max_ctx` blocks, encoder
  modality validation.
- **2.12.1**: async-prefill TPS accounting — `kTpsPendingCap = 128`,
  `step_finished(RadEvent, bool synced)`, `tps_pending_`/`tps_retired_` rings and
  poll/flush/clear/read helpers, `fini()` clears pending. No ngram/batch/draft_depth diff.

### Engine / bringup / draft / server

- **2.12.0**: `CardGate` turn-taking (then superseded by 2.12.1 FIFO); `park()` `forget_ring()`
  and fence-failure-only `memory_fence_status_`; card-aware `xflex_grow_to/tick`, room-aware step
  sizing and `flex_room`, `TpCardPause(cards)`; `expire_tick()` for `--prefix-cache-ttl-stop`;
  `tgate_pid_rows_` snapshot before commit; stream-probe overflow latch cleared at issue and host
  edge at take; bringup chain inference env/blocked, `prefill-interleave auto:0.25`, unified
  host-pinned KV-host sizing, checkpoint-store sizing including KV-stream/handoff, compact
  traversal all-gather agreement, tier transfer-stream borrow, `read_vocab`/`prompt_server` split;
  `engine_server` `init_chat`/`chat_options`/`prompt_server` extraction and `gen_edit_loras`;
  `engine_draft` `RAD_MTP_COUPLE_MAX_ROUNDS` cap, system-scope step/token events, `BuildFault`
  per-seq fail/cancel, unconditional stale-checkpoint skip, drafter mismatch diagnostics,
  fixed block-cut fast path; `engine.h` additions (`prompt_server`, `vision_cache_`,
  `TgatePidRow`, `read_vocab`, `init_chat`/`chat_options`, `prefix_ttl_stop_pending_`,
  card-aware xflex signatures).
- **2.12.1**: `CardGate` rewritten to strict FIFO (`next_ticket`/`serving`, single `lock()`/
  `unlock()`, atomic `waiting`; every GPU step exclusive), `tp_gate_contended` checks `waiting`;
  `TpCardPause` pauses every active card via `all_active_cards_locked()`; `TpStepLock` no longer
  tracks `exclusive`; exported `run_with_card_pause`, `run_with_all_cards_pause`,
  `run_with_step_lock`; paging holds `TpStepLock` across `refill_weights` pin/unpin and copies,
  runs `dev_page_in_end` before `dev_page_in_elastic`, `release_host_spare`/`repin_host_spare`
  under `TpCardPause`, bringup pauses around `copy_table`, `measure_mem_bw`, `load_weights`,
  `configure_kv`, `seed_host_copies`, `step_state_init`; TPS async prefill event pool
  (`prefill_ev_`), event record per unsynced chunk, `step_finished(ev, synced)`, drain flush and
  `reclaim_tps_events`; `engine_server` bounded `d1set` JSON parsing with `parse_container`, and
  runtime LoRA path canonicalized/confined to `--lora-dir`.

### Chat / checkpoint / MoE / MXFP4

- **`core/text/chat.cpp` (2.12.0 only)**: `parse_messages` escaping of the DeepSeek image marker
  `<｜deepseek_image｜>` to `\u003c` in content/reasoning/content_parts when the template contains
  both the marker and `Message content contains image special token`; applied at both parse call
  sites. `chatparse.cpp` adds Muse `to=self` channel reasoning/tool parsing.
- **`core/format/checkpoint.cpp`**: 2.12.0 adds GGUF `general.sampling.*` → `generation.*`
  defaults, qwen4exp `nextn_predict_layers` trunk count and table-divisor inference, MiniMax-H3
  ComfyUI transformer layout, ComfyUI `int8_tensorwise` `comfy_quant` parsing with ConvRot
  (`with_convrot`, `convrot_hadamard_inplace`, un-rotation in `ckpt_rows_f32`), qwen4exp fused
  projections/layout reordering, per-tensor scale row-slice handling. 2.12.1 adds bounded YAML
  reading and `piece_f32` empty-shape guard.
- **`arch/common/rad_block_moe_q.h` (2.12.0)**: `Config::quantize_expert_input`;
  `Serve::ff` / `Cohort::w_local` narrower-cohort width discovery, validation and sharding;
  `calib_bf16()` for calibration paths; `RADIANCE_CALIB_EXPERTS` >4 GiB gram skip;
  `router_sigmoid_group_topk_scatter` and gemm scatter options; sigmoid prefetch metadata;
  `gq_exp.declare` calib key. Daily `gq` producer-geom fix coexists.
- **`libr4d/r4d_moe_mxfp4.hip` (2.12.0; none in 2.12.1)**: `offset[0]` normalization in decode,
  prefill and p64 bodies; `top_k <= 32` guard; pitched-shape `< m.K` / `< m.N` checks;
  `StageK <= 256` wave cap; `% 256 != 0` small dispatch; broadened prefill pipe selection;
  `moe_mxfp4_small_kpar_decode_kernel` with the 4096/768/256/10 (`T<=50`, `gx*lrows>96`) dispatch;
  relu2 short-decode 768×4096 heuristic.

## Superseded / duplicated daily-line changes (not dropped)

- `libr4d/r4d_moe_mxfp4.hip`: slice-88's `moe_mxfp4_small_kpar_decode_kernel`, its dispatch and
  the `kk[0] == 768 && nn[0] == 4096` relu2 heuristic are **exactly duplicated in upstream
  2.12.0**; resolved deduped to upstream's single copies (verified diff vs upstream is only a
  blank line). Upstream's other 2.12.0 improvements are kept.
- `arch/deepseek41/deepseek41.cpp`: daily inline DSpark MXFP4/i8 block in `dsp_stage_ops` was
  absorbed into upstream `declare_experts`; the daily unconditional group-128 predeclarations in
  `dsp_declare` were redundant with upstream's MXFP4 path and caused a group-32 vs group-128
  scale-buffer mismatch; removed in `723503a1` so upstream's `RAD_MX_GROUP`/`ue8m0` declaration and
  `MoeQ` quantiser are authoritative. The upstream non-enabled fallback retains the old group-128
  `d.ffn_q` path. Daily CED replay remains entirely daily-owned.
- `core/sched`: `NgramIndex::may_repeat`/`guard_ix`, ahead-hybrid guard, `prefill_span_first`,
  `fail_request`, `block_cancel`/`serial_cancel`, serial/block `BuildFault` handling, waiting
  vector growth, `took_.clear()` and `derives_conv_state_index_` were added by both the daily line
  (slices 86/88) and upstream 2.12.0; the merged tree holds one copy each (plus upstream's
  `block_skip_` clearing in `block_cancel` and extra batch pitch/modality checks).
- `core/engine*.cpp`: daily `park()` fence-failure logic, stream-probe overflow latch move,
  `tgate_pid_rows_` snapshot, `--prefill-interleave auto:0.25`, checkpoint-store KV-stream sizing,
  `TgatePidRow`, `RAD_MTP_COUPLE_MAX_ROUNDS` cap and `BuildFault` fail/cancel handling were
  duplicated by 2.12.0; resolved with single upstream copies. The daily `writers_waiting`
  contention check was superseded by 2.12.0 reader-writer/2.12.1 FIFO `CardGate` (`waiting` stays
  in the resolved tree). Daily-only `--prefill-staging` gate remains.
- `core/text/chat.cpp`: daily 1214 contract (`is_v41_1214`, `adapt_v41_template`, `shape_v41`,
  `flatten_v41`, `render_v41`, literal-marker sentinel, direct render) is retained alongside
  upstream's `parse_messages` marker escape; neither is dead, the 1214 direct path uses the
  sentinel and the lift-parser path uses upstream's escape.
- `arch/common/rad_block_moe_q.h`: daily `gq.w_bf16 = act_bf16()` producer rule and upstream's
  `c.calib && calib_bf16()` argument are complementary and both kept.
- `core/format/checkpoint.cpp`: daily LoRA-into-imported-target support (`staged_imported`,
  `lora_patches_`, `apply_weight_loras`) is retained; upstream's ConvRot/`comfy_quant` and
  sampling-defaults features are additive.
- `tests/arch_test.cpp` / `tests/config_test.cpp`: both the daily DeepSeek CED tests and retired
  flag assertions and upstream's MiniCPM5-MoE tests/hash updates are present.

## Promoted-kernel proof

The three promoted kernel files were not touched by upstream v2.12.0/v2.12.1: their `127f1647`
(v2.11.0) and `60883f88` blobs are identical. Resolved blobs equal `be8daad7` byte-for-byte:

| File | `be8daad7` blob | resolved blob | upstream `60883f88` blob | work vs `be8daad7` | work vs upstream |
|---|---|---|---|---|---|
| `libr4d/r4d_ds41_gg_mr_forms.h` | `38d8e474a1087c84c0871088c1cd8b2b88be9cd3` | `38d8e474a1087c84c0871088c1cd8b2b88be9cd3` | `18c5129e1f53291462a3feaf0b896d5619727312` | identical | 9+/6− (slice 87 form table) |
| `libr4d/r4d_ds41_ggml.hip` | `0e41d65b0284da43728d91ea0df08b6d3a24749b` | `0e41d65b0284da43728d91ea0df08b6d3a24749b` | `b2d75cbf8485d84b280a8b788aaab38750d4e71d` | identical | 504+/8− (slices 79/85/89 paths) |
| `libr4d/r4d_ggml_wmma.hip` | `2b5c0306ec24df3e53795182e6741ac3e639f30d` | `2b5c0306ec24df3e53795182e6741ac3e639f30d` | `09c79cb970a776c217f75c244924934b7915c576` | identical | 416+/48− (slice 89/89b) |

Grep evidence in the resolved tree:

- `libr4d/r4d_ds41_gg_mr_forms.h:15`: `#define R4D_GG_MR_FORMS_N 274` (slice-87 form table, 274
  rows).
- `libr4d/r4d_ggml_wmma.hip:1216`: `const bool dx = iq2w_kw(K) == 8 && nb > KW && ...` (slice-89b
  dx-launch guard).
- `libr4d/r4d_ggml_wmma.hip:846,1024,1053`: IQ3_XXS WMMA decode-path section, `iq3w_kernel` and
  `iq3w_moe_ls_kernel` (slice-89 `moe_gemm_ggml` port), with `r4d_ggml_wmma_moe_iq3` at `:1285`
  and 768×4096 relu2 heuristic in `libr4d/r4d_moe_mxfp4.hip:3151`; the MXFP4 decode kernel is at
  `:2698` with dispatch at `:2895`.

## Self-review

A fresh reviewer subagent inspected the resolved merge against both parents and flagged one
reject-worthy item: the DSpark MXFP4 activation pair had been declared at group 128 by the daily
`dsp_declare` block, while upstream's `declare_experts` enabled path set `w.h.group = RAD_MX_GROUP`
(32), `ue8m0 = true` and `quantize_expert_input = 1` and skipped `declare_qs` because `q` existed;
this would have left a D/128-wide scale buffer written at group 32 plus two quantisers. Fixed in
`723503a1` by dropping the daily predeclarations (see table above); gate and tests were rerun
after the fix. Caveats left as-is: `apply_weight_loras` runs before ConvRot un-rotation (currently
no LoRA target can be a ComfyUI int8 ConvRot weight because they are not imported), and upstream's
image-marker escape also runs on the 1214 flattened analysis input (the 1214 prompt itself uses
the daily sentinel/direct render).

## Gate and tests

Pre-warm build (32 GiB scope, no card opened):

```bash
systemd-run --user --scope -p MemoryMax=32G -- bash -c \
  'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 && cmake --build build -j16'
```

Harbor gate from `/home/don/llms/research/harbor`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/92-upstream-2121-merge --json
```

Result (`rc=0`): `verdict: pass`, `status: passed`, `recipe: radiance-1214-hip`, configure 553 ms
exit 0, build 36 ms exit 0.

**Gate digest: `8882657195104ce9` — passed.**

Host tests from the gated build:

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test|engine_e2e_test' --output-on-failure
```

Exact summary (`rc=0`, 23/23 passed; the regex also matched related suites):

```text
Test #157: arch_test ........................   Passed    2.81 sec
Test #126: engine_e2e_test ..................   Passed  111.22 sec
Test #201: ref_test .........................   Passed    0.76 sec
Test #123: sched_test .......................   Passed    0.71 sec
Test #133: chatparse_test ...................   Passed    3.05 sec
Test #14:  config_test ......................   Passed    0.06 sec
Test #162: deepseek41_test ..................   Passed    0.08 sec
... (plus chatparse_test_perf, fleet_config_test, gen_config_test and the arch variants)
100% tests passed, 0 tests failed out of 23
Total Test time (real) = 124.61 sec
```

`sched_test` is registered in ctest (`#123`) and passed directly; no fallback binary run was
needed.

## GPU / daily state

This slice opens no GPU: only the HIP `gfx1201` compile gate (no card opened) and host ctest ran.
No daily config, freeze, or serve was changed. Read-back at the end:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

curl /v1/chat/completions (max_tokens=8, temperature=0) -> assistant content "OK"
systemctl --user is-active serve-watchdog.timer   -> active
0.0.0.0:8010 listeners: radiance pid 1026529
```

## Files touched

- 16 merge-resolved files: `arch/common/rad_block_moe_q.h`,
  `arch/deepseek41/deepseek41.cpp`, `core/device/aql.cpp`, `core/engine.cpp`,
  `core/engine_draft.cpp`, `core/format/checkpoint.cpp`, `core/rad_core.h`,
  `core/runtime/ctx.h`, `core/sched/ngram.cpp`, `core/sched/ngram.h`,
  `core/sched/scheduler.cpp`, `core/sched/scheduler.h`, `core/text/chat.cpp`,
  `libr4d/r4d_moe_mxfp4.hip`, `tests/arch_test.cpp`, `tests/config_test.cpp`
- upstream merge surface files (all files changed by v2.11.0..v2.12.1)
- `docs/reports/92-upstream-2121-merge.md`
- `MEMORY.md`
