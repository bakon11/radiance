# 88 — Merge upstream PR 1505 (engine scheduler + MXFP4 decode) onto the daily line

**Branch:** `night/88-upstream-pr1505-merge` (base `night/86-upstream-2110-merge`, tip before slice
`ac984dd7`)
**Status:** complete — merge commit `ab83c0ac`, `radiance-1214-hip` gate passed (digest
`5ef1b069e638f1e6`), host `ctest -R
'ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test'` 20/20 passed,
commit-25 survival greps hit, no GPU opened, daily `:8010` unchanged.

## Kickoff brief

Task as understood: merge Codeberg StillDeadcode/radiance PR 1505 head
`76e5fe4c42c4a80b36a067b76a275c4b5a37a102` (25 commits on v2.11.0 `127f1647`, branch
`pr/engine-scheduler-mxfp4-2.11`) into `night/86-upstream-2110-merge` with a `--no-ff` merge
commit, preserving both upstream's scheduler/engine/AQL changes and the daily line's features
(1214 `shape_v41`, literal image-marker text, slice 71/73 IQ2 kernels, slice 85 fast paths,
CED/DSpark/IQ2-MoE), prove PR commit 25 survived slice 85's rewrite of
`libr4d/r4d_moe_mxfp4.hip`, confirm the four retired scheduler flags are gone and rejected, run
the `radiance-1214-hip` build gate and the six host suites, and document everything.

Plan: verify the dry merge-tree; merge with `--no-ff` (kickoff brief as the merge commit body);
grep commit-25 symbols and read the dispatch reachability; check retired flags and default
changes; build in this worktree via the `radiance-1214-hip` gate; run ctest; verify daily-line
markers; write this report; append `MEMORY.md`; commit and push the branch to `fork`.

Acceptance: `git merge-base --is-ancestor 76e5fe4c HEAD` succeeds; gate passes with digest in
this report; `ref_test`, `arch_test`, `deepseek41_test`, `chatparse_test`, `config_test` and
`sched_test` all pass from the built worktree; report names conflicts/resolutions, PR areas
landed, retired flags/defaults affecting daily host config, commit-25 greps, `sched_test`
counts; daily-line markers present; branch pushed to `fork`; daily `:8010` unchanged.

## SHAs and provenance

- Base worktree commit before slice: `ac984dd72964f15aa43bc8a86e7c92bb6e1735b9`
  (`night/86-upstream-2110-merge`, which has v2.11.0 `127f1647` as an ancestor).
- PR head commit: `76e5fe4c42c4a80b36a067b76a275c4b5a37a102` ("libr4d: specialize MXFP4 wave
  occupancy and tiling for short MoE decode"), 25 commits on v2.11.0 (`127f1647`), already in
  the shared object store.
- Merge commit: `ab83c0ac32c55100b414d201512c1130c582d2c6` — parents
  `ac984dd72964f15aa43bc8a86e7c92bb6e1735b9` and
  `76e5fe4c42c4a80b36a067b76a275c4b5a37a102`; subject "Merge upstream PR 1505 (engine scheduler
  + MXFP4 decode) onto the daily line".
- Follow-up config_test fix: `4ccf36c8` (`tests/config_test.cpp`: list the daily line's
  `--prefill-staging` in the option inventory's `legal_values`; it was added to
  `core/config.cpp` in slice 29 but never listed in the test map, so the PR's option-inventory
  test failed on the merged tree). This is inside `Files`.
- `git merge-base --is-ancestor 76e5fe4c42c4a80b36a067b76a275c4b5a37a102 HEAD` -> rc 0.

## Conflicts

**None.** Dry merge-tree before merging:

```text
$ git merge-tree --write-tree HEAD 76e5fe4c42c4a80b36a067b76a275c4b5a37a102
b2c901f2e8cd671675d04e3cb18c445068ac7c2a
rc=0
```

The real `git merge --no-ff` reported `Merge made by the 'ort' strategy.` with no conflicts and
auto-merged `core/config.cpp`, `core/engine_bringup.cpp`, `core/rad_core.h` cleanly.

## PR areas landed

25 commits, 33 files, +692/−191 (`git diff --numstat ac984dd7 HEAD`):

- **Engine / KV gates**: TP gates yield to queued writers, park refusal distinguished from a
  failed device fence, tgate PID inputs snapshotted before commit can release requests, KV
  overflow latch cleared after its copy and before ahead issue, host room reserved for
  KV-stream mirrors and the prefill-handoff pool (`core/engine.cpp`, `engine_bringup.cpp`,
  `engine_kv.cpp`, `sched/scheduler.cpp`).
- **Disagg / lora / mm**: per-rank entry sizes verified before the exact P2P path, pending
  stream imports fail after an unsuccessful drain fence, summed adapter strengths validated
  after merging duplicates, typed encodes missing their span buffer rejected (`engine_disagg.cpp`,
  `engine_lora.cpp`, `engine_mm.cpp`).
- **Draft guards**: depths beyond the coupled round limit rejected at bring-up, request-local
  serial and block batch build failures isolated (`Scheduler::fail_request`) and failed
  requests closed, checkpoint saves skipped when the block context pass is missing, chain heads
  default to hybrid and coupling/traversal inferred (`engine_draft.cpp`, `sched/*`).
- **Scheduler**: geometric waiting-queue growth and stale admission-index clearing, full decode
  batches may issue ahead with non-preempting waiters, hybrid lookahead guarded against matches
  created by draft acceptance, lookahead deferred when convolution cursors depend on commit,
  prefill spans rejected when they cannot fit a shared chunk quantum, prefill spans default to
  step mode and the first span interval aligns with resume (`core/sched/scheduler.cpp`,
  `batch.*`, `geometry.cpp`, `ngram.*`).
- **Config defaults and flag retirement**: throughput admission default, `auto:0.25` interleave
  served default, draft hybrid default on, prefill span step/first defaults on;
  `--sched-policy`, `--mixed-step-target-ms`, `--long-prefill-token-threshold` and
  `--prefill-room-gate` retired (`core/config.cpp`, `core/rad_core.h`, `core/engine_bringup.cpp`).
- **AQL runtime**: fitting tape arguments replayed from queue-local kernarg slots
  (`Tape::queue_kargs`, `PlayRun`), initial weight-table uploads kept out of tape capture, and
  recorded passes retained up to 256 across decode shapes (`core/device/aql.cpp`,
  `core/runtime/issue.cpp`, `core/runtime/ctx.h`).
- **libr4d MXFP4 tiling**: `moe_mxfp4_small_kpar_decode_kernel` (`R4D_WAVES(7)`, unchained
  short latent MoE decode) and the 64-column relu2 fp8 tile for short verify passes in
  `libr4d/r4d_moe_mxfp4.hip` (PR commit 25).
- **Configs and tests**: Qwen4 35B A3B R9700 TP1/TP2 examples; appended/updated `sched_test`,
  `config_test`, `engine_e2e_test`, `fleet_config_test`.

## Commit 25 survival vs slice 85's `r4d_moe_mxfp4.hip` rewrite

Slice 85 folded the Hyperloom MXFP4 GEMV into `libr4d/r4d_gemm_mxfp4a8_gemv.hip` and slice 58
also touched `r4d_moe_mxfp4.hip`; PR commit 25's hunks merged intact into the merged file:

```text
$ git grep -n 'moe_mxfp4_small_kpar_decode_kernel' HEAD -- libr4d/r4d_moe_mxfp4.hip
HEAD:libr4d/r4d_moe_mxfp4.hip:2692:__global__ __launch_bounds__(128) R4D_WAVES(7) void moe_mxfp4_small_kpar_decode_kernel(
HEAD:libr4d/r4d_moe_mxfp4.hip:2889:                return R4D_EMIT(stream, moe_mxfp4_small_kpar_decode_kernel,

$ git grep -n 'MX_SMALL_AG32_R2' HEAD -- libr4d/r4d_moe_mxfp4.hip
HEAD:libr4d/r4d_moe_mxfp4.hip:3124:#define MX_SMALL_AG32_R2(SK, CT) \
HEAD:libr4d/r4d_moe_mxfp4.hip:3144:            m.T >= 20 && m.T <= 50) return MX_SMALL_AG32_R2(256, 1);
HEAD:libr4d/r4d_moe_mxfp4.hip:3145:        if (kk[0] <= 512) return MX_SMALL_AG32_R2(256, 2);
HEAD:libr4d/r4d_moe_mxfp4.hip:3146:        if (m.N <= 1024) return MX_SMALL_AG32_R2(256, 1);
HEAD:libr4d/r4d_moe_mxfp4.hip:3148:            if (m.T > 32 && m.N > 1024) return MX_SMALL_AG32_R2(512, 2);
HEAD:libr4d/r4d_moe_mxfp4.hip:3149:            return MX_SMALL_AG32_R2(512, 1);
HEAD:libr4d/r4d_moe_mxfp4.hip:3151:        return MX_SMALL_AG32_R2(256, 2);
```

Dispatch reachability in `body()` (merged file, lines 2882–2895): the condition sits inside
`if (ag32_fast && m.T < p64_min_T && kk[0] % 256 == 0)` then `if (m.N <= 1024 && kk[0] >= 2048)`.
For the 1214/ag32=1 latent MoE (K=4096, N=768, experts=256, topk=10, `sorted_a=1`, `parts=1`),
`m.ag32`=1 (`ag == 32`), `ag32_fast` holds because `nn[0]==nn[1]` and `kk[0]==kk[1]`,
`p64_min_T = max(512, 4*experts) = 1024` so `T <= 50 < 1024`, `kk[0]=4096 % 256 == 0`,
`m.N=768 <= 1024`, `kk[0]=4096 >= 2048`; the remaining guard `gx*lrows > 96` (with `gx =
768/16 = 48` and `lrows = cliff_rows(rows, 48, 4)`) selects the `R4D_WAVES(7)` unchained decode
kernel instead of the chained/unbarred `small_kpar` branch that follows. The relu2 fp8 tile
condition at lines 3143–3144 is likewise live inside `body_relu2_fp8`'s `ag32_fast` short-M
branch.

## Retired flags and defaults affecting our daily host config

Retired from `core/config.cpp` (option table) and rejected by name in `diagnose_removed_flag`
with the new defaults message; `tests/config_test.cpp` asserts all four return `RAD_E_INVAL`:

- `--sched-policy` (serving now defaults to throughput admission; `Config::sched_policy =
  Throughput`)
- `--mixed-step-target-ms` (internal tuning only; defaults off/0)
- `--long-prefill-token-threshold` (internal tuning only; defaults off/0)
- `--prefill-room-gate` (internal tuning only; defaults off)

Default changes: prefill interleave served default `auto:1` -> `auto:0.25`
(`core/engine_bringup.cpp`); `prefill_span_step` false -> true; `prefill_span_first` false ->
true; `draft_hybrid` false -> true (warning suppressed unless explicitly given); draft-verify
traversal/coupling inference; `--prefill-span-pass` default text now `step`.

**Daily host config impact:** the current daily freeze
`/home/don/llms/research/radiance/ds41-daily/ds41-1214-v2110-merge-20261220/daily-host.yaml`
still contains `prefill-room-gate: off` (line 30). That flag is now retired and will be
rejected by a binary built from this line; it must be removed from the daily host config before
serving with this build. It also sets `draft-hybrid: on` (still accepted, now the default).
`prefill-staging: off`, `max-num-batched-tokens: 6144`, `busy-prefill-chunk: 3072` and the
other keys are unaffected. The daily was not edited by this slice (outside `Files`).

## Build gate — `radiance-1214-hip`

Commands (32 GiB user scope, gfx1201, no card opened):

```bash
cd /home/don/llms/research/radiance-r25m/.worktrees/night/88-upstream-pr1505-merge
systemd-run --user --scope -p MemoryMax=32G -- bash -c 'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201'
systemd-run --user --scope -p MemoryMax=32G -- bash -c 'cmake --build build -j12'
# resumed once after the 590 s foreground cap (1297/1314, then 17/17 targets)
systemd-run --user --scope -p MemoryMax=32G -- bash -c 'cmake --build build -j8'
```

Gate:

```bash
cd /home/don/llms/research/harbor
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/88-upstream-pr1505-merge --json
```

Result (`rc=0`):

```json
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/88-upstream-pr1505-merge",
  "startedAt": "2026-12-20T18:03:23.818Z",
  "ms": 963,
  "steps": [
    { "id": "configure", "exit": 0, "status": "passed" },
    { "id": "build", "exit": 0, "status": "passed" }
  ],
  "digest": "5ef1b069e638f1e6"
}
```

## Host tests

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test' --output-on-failure
```

Result (`rc=0`): `100% tests passed, 0 tests failed out of 20` — 20 test entries matched the
regex (`config_test`, `sched_test`, `ref_test`, `deepseek41_test`, `chatparse_test`, `arch_test`
plus the arch-suite label matches `bailing_hybrid_arch_test`, `breeze_arch_test`,
`fishomni_arch_test`, `flashvsr_arch_test`, `flint_arch_test`, `laguna_arch_test`,
`qwen3vl_arch_test`, `spark25_arch_test`, `voxcpm2_arch_test`, `wan_arch_test`,
`zimage_arch_test`, `chatparse_test_perf`, `fleet_config_test`, `gen_config_test`), total real
12.02 s.

`sched_test` is registered by ctest (Test #122, `rad_suite_sched -perf_ --suite sched_test`).
Direct `./build/tests/rad_suite_sched --suite sched_test -perf_` output:

```text
561588 check(s) over 330 case(s) in 0.54 s, 0.50 s of CPU
slowest: a_held_back_chunk_refused_kv_leaves_no_mark_on_the_plan 0.39 s
```

(Both with and without `-perf_` this tree reports 330 cases / 561,588 checks; the slice brief's
"420 cases, 567,737 checks" is not what this merged tree's binary reports — `tests/sched_test.cpp`
is identical to PR head `76e5fe4c`, whose only change is the mxfp4 file, so the merged source
equals the PR source.)

`config_test` initially failed one check on the merged tree: the option-inventory test
(`every_listed_option_parses_and_is_reported_as_given`) reported `no legal value listed for
--prefill-staging MODE`; `--prefill-staging` is a daily-line option (slice 29) never added to
`legal_values()`. Fixed in `4ccf36c8` by adding `{ "--prefill-staging", { "off" } }`; then
`ctest -R '^config_test$'` passed (1/1).

## Daily-line features still present

- 1214 `shape_v41`: `core/text/chat.cpp:884` (`shape_v41`, dispatched at :1375).
- Literal image-marker sentinel: `core/text/chat.cpp:30` (`kImgLiteralSentinel`), test
  `tests/chatparse_test.cpp:4408` uses `<|rad_img_literal_sn|>`; `tests/tokenizer_test.cpp:2255`
  `chat_1214_accepts_the_picture_marker_in_text` (chatparse/deepseek41 suites passed).
- Slice 85 fast paths, blob identical to `night/86-upstream-2110-merge`:
  - `libgeneric/gen_ngram_ids.hip` `45359d0dd6479b3d794e34f83b92e5c30064b946`
  - `libr4d/r4d_gemm_mxfp4a8_gemv.hip` `1c946245fc54b03a5edbe558ce8b1642f41b10be`
  - `libr4d/r4d_ds41_sparse.hip` `a2060363a13b505a37723f5ffd505b27cdd071ed`
  (`git diff --stat night/86-upstream-2110-merge HEAD -- <those three>` is empty).
- CED/DSpark/IQ2 kernels untouched by the merge (no PR hunks in those files).

## Daily state (unchanged)

No GPU window, no promotion, config/freeze change, or `GOAL.md`/`tasks/QUEUE.md` edit. Read-back:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
systemctl --user is-active serve-watchdog.timer -> active
CURRENT -> ds41-1214-v2110-merge-20261220
```

## Remaining / next

- Before serving this line, remove the retired `prefill-room-gate: off` from the daily host
  config (see above).
- GPU/boot verification of PR 1505's runtime changes (AQL queue-local kernargs / 256 cached
  passes, MXFP4 short-decode tiling, scheduler ahead-issue and hybrid lookahead) is deferred to
  a spare-`:8011`/window run; this slice is host build + tests only.
