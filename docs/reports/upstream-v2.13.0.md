# upstream-v2.13.0 — sync `mac/metal` onto Radiance 2.13.0

**Result:** merged upstream tag `v2.13.0` (`fdf733d9`, 2.10.0–2.13.0) into `mac/metal` @ `4a199c00`.
Merge commit **`25ccf5fcef5bae8df6a67f848a6ceadda70ead36`** (12 conflicts resolved; upstream wins shared
core; Metal files/hooks kept), plus carry fix **`e6cbc735f2ba7c1c2eca24b92615925dd195e46b`**
(`gemm_nt_f32 w_dtype=bf16` Metal dispatch). Gate on the fix commit: **PASS
`1dbe203bd9891d72`** (33.3 s: build-host, build-mac, smoke-mac; smoke `radiance-on-mac-ok`). kbench as
103: all floors met (rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30 + index 10/10). Battery pair `b7`/`s7` was quiet
(`qpre=qmid=qpost=0`, `maxq=0`, `:8020` killed) at a held **~320 GiB** window (not the warm ~149 GiB
window); five non-doc contents are byte-identical to the 103-tip baseline, doc content drifts in both
rows. Text-drift root cause is **open** (follow-up slice): the only trunk op-graph changes are the new
bf16 `fill` value=1.0 op and `gemm_nt_f32` `w_dtype=bf16`; see below. No merge; pushed fork
`night/upstream-v2.13.0`.

## What 2.10–2.13 brought

- Bigger arch work (`2.10–2.12`): `arch/mistrallarge5` (NemoChonk) and other arch additions.
- DeepSeek-side (`2.13`): GLP control-vector steering (`hc_project_mean`, `cv_attn`/`cv_cn`; needs
  `num-speculative-tokens: 0`), `ds41_vision.h` op fusions (`act_mul`, fused output+add),
  `libr3d/r3d_ds41_sparse.hip` scalar sparse path (AMD HIP).
- Metal path: shared core changes only; the new fused MoE ops (`moe_gemm_q_gated`,
  `moe_gemm_q_relu2_fp8`) are declared-if-present and have **no Metal rows** → Mac keeps the unfused
  `moe_gemm_ggml` / `moe_gemm_mxfp4a8` / `quant_act_fp8` paths. DSpark fused helpers
  (`rmsnorm_rope_roundtrip`, `rope_rows_roundtrip`, `mhc_collapse_rmsnorm`,
  `mhc_post_collapse_rmsnorm`) and `quant_act_fp8_g32` / `moe_gemm_mxfp4a8` (`a_group=32`) have Metal
  rows and were kept. GLP hooks/cv_cn combined with the CED split in `deepseek41.cpp`; GLP is not
  exercised by the default battery (`num-speculative-tokens: 5`). `ds41_vision.h` fusions are not
  exercised by the text battery (Mac vision impact unverified).
- Removed config flags carried in deploy yaml migration: `--prefill-room-gate`, `--sched-policy`,
  `--mixed-step-target-ms`, `--long-prefill-token-threshold`; the `mup13f` serve config dropped
  `prefill-room-gate` (2.13 rejects it as an unknown key).

## Conflict resolutions (one line per file)

- `arch/common/rad_block_moe_q.h` — took upstream fused-op block (declare-if-present
  `moe_gemm_q_gated` / `moe_gemm_q_relu2_fp8`); kept Metal `Geom gq` + `act_bf16()` (Mac falls back to
  unfused ops).
- `arch/deepseek41/deepseek41.cpp` — combined upstream (GLP `hc_project_mean`/`cv_attn`/`cv_cn`,
  draft experts `declare_experts(..., true)`, DSpark changes) with our Metal/CED hooks
  (`ced_prefill_dispatch`/`step_ced`, `fuse_qb`/`dedup_q` defaults true, Metal fused
  `rmsnorm_rope_roundtrip`/`rmsnorm_had_quant_i8g`).
- `core/CMakeLists.txt` — kept both Apple Metal frameworks and upstream OpenSSL /
  `RAD_HAVE_VISION_DIGEST`; restored the missing `endif()`.
- `core/device/device.h` — kept all three: `stored_ptr` (our Metal code uses it) + upstream
  `trim_idle` + `process_vram`.
- `core/format/checkpoint.cpp` — upstream take (stage check: theirs +164 lines, no conflict markers).
- `core/runtime/cputail.cpp` — kept Mac/arm64-safe `kCpuSetSize`/fallback placement.
- `core/text/chat.cpp` — kept Metal-line chat/DeepSeek v41 changes; upstream additions merged
  (stage differences inspected; no conflict markers).
- `libr4d/r4d_ggml_wmma.hip` — upstream take; removed dead `constexpr bool kGwSa = false` + gated SA
  emit path (SA held off) in the merge amend.
- `tests/arch_test.cpp` — took upstream cases, kept our arch tests; fixed missing closing braces
  after the merge splice.
- `tests/checkpoint_test.cpp` — upstream take (stage check: theirs +73 lines, no conflict markers).
- `tests/config_test.cpp` — resolved to upstream config expectations (removed 2.13 flags), tests pass.
- `tests/deepseek41_test.cpp` — combined upstream GLP/DSpark tests with our CED tests; fixed missing
  closing brace.

Post-merge Mac fixes: `#include <algorithm>` in `libr3d/r3d_shapes.cpp`; `#include <thread>` in
`tests/hostbench_test.cpp`; Apple linker `-Wl,-dead_strip` instead of `-Wl,--gc-sections` for
`mistrallarge5_vision_test` in `tests/CMakeLists.txt`.

## Upstream interface carry into Metal

- `gemm_nt_f32` now carries `w_dtype=bf16` (compressor weight held raw bf16 rather than widened
  f32). Our `dense_gemm_m` selected `P_GB` (bf16-weight, f32-output via `yf32=1`) then the
  `if (f32_op)` threadgroup-count optimisation overrode `which` to an f32-weight template that reads
  bf16 bytes as f32 → garbage. Fix `e6cbc735`: gate that optimisation on `wmode` (`f32_op && wmode`);
  bf16 weights keep `P_GB` bucket kernel (`m1..m6` exact, `m8` guarded for M>6) with `yf32=1`.
  Op-oracle `gemm_nt_f32` on slice now **agrees** with host at M=5/384 and doc-prefill compressor
  shapes (`#311 N=1024 K=5120 w_dtype=bf16`, 80 checked … host agrees); five/six battery contents
  match 103 baseline after the fix.
- New trunk op in graph (base 1872 blocks → slice 1850 blocks): **+`fill n=1 dtype=bf16 value=1`**
  (`fill_bf16` Metal row supplies it; it is the new `shared_one` / `kTrimOnes` shared-expert gate
  buffer). All remaining differing blocks are DSpark-section fusions/ops (removed one
  `quant_act_fp8 group=128`; added `quant_act_fp8 group=32 ue8m0=1 → quant_act_fp8_g32`,
  `moe_gemm_q a_group=32` same `moe_gemm_mxfp4a8` provider, plus the four fused helpers above).
  Three trunk blocks changed from `gemm_nt_f32 … dtype=bf16` to `… w_dtype=bf16` (same provider
  `gemm_nt_f32_bf16`).

## kbench as 103 (`~/mup13f/snap`, same fixtures/commands as `~/m103/kb103.sh`)

| fixture | result |
|---|---|
| `rows_ggml.rkb` | 22 checked, 22 passed, worst rel_l2 1.824e-06 |
| `rec78.rkb` | 40 checked, 40 passed, worst 4.418e-05 |
| `rec91c_attn_m3.rkb` | 56 checked, 56 passed, worst 3.261e-09 (4 vacuous, 180 capped) |
| `rec91c_attn.rkb` | 144 checked, 144 passed, worst 1.161e-04 (4 vacuous) |
| `rec74.rkb` | 30 checked, **29 passed, 1 failed**, worst 2.434e-03; `--op index` 10/10 0 |
| `rec93b_prefill.rkb` | 16 checked, 16 passed, worst 7.390e-03 |
| `rec97_nax_i8.rkb` | 4 checked, 4 passed, worst 7.390e-03 |

Floors met (rec74 29/30 expected, index 10/10).

## Paired quiet battery (`~/mup13/warm/pair_stopped.log`, `~/bat98c.sh`)

Window: held **321.70 / 163.12 GiB** (base `b7`) and **319.34 / 165.51 GiB** (slice `s7`) — not the
post-103 warm ~149 GiB window; TF `:8000` was stopped at 21:12:56Z (Bakon relaxation) and the
supervisor auto-restarted it at 21:12:59Z (PID 65291), so rows ran with TF back up; `:8020` killed
after each. `qpre=qmid=qpost=0`, `maxq=0` (b7 39/39 zero samples; s7 54/54; `tf_state` b7=stopped at
script start, s7=200). The pair is **valid quiet** but the prefill timing comparison is **noisy /
invalid for perf** (TF auto-restart/contention: s7 doc prefill 6498 ms vs b7 3554 ms; `b7` also
shows 2334 ms on 19-token `29x37` prompt vs 295 ms). Warm 149 GiB window could not be restored under
live TF; previous clean 103 warm baseline: base 2337/2952.12 ms=791.63, slice 2337/2599.13=899.14.

| row | held / elastic GiB | doc prompt_n/prompt_ms | doc tok/s | doc predicted_n/ms | code predicted_ms |
|---|---:|---:|---:|---:|---:|
| base `b7` | 321.70 / 163.12 | 2337 / 3554.4 | 657.6 | 128 / 3475.0 | 2503.7 |
| slice `s7` | 319.34 / 165.51 | 2337 / 6498.5 | 359.6 | 128 / 3335.5 | 2462.2 |

Six contents (post-fix): **five non-doc byte-identical to 103 baseline** in both rows:
`29x37` 4/`390e9825`, `haiku` 87/`b9744b10`, `17x23` 28/`78fde286`, `hello` 26/`a771e398`,
`code` 480/`c2f6cbc4`. **Doc drifts**: base `b7` 421/`0dd55b68`, slice `s7` **393/`1ac81e4f`**
(= 103 baseline doc); prior post-fix `quickbat` slice row gave doc 484/`eb7310` (cold, TF live);
prior pre-fix quiet pair: base `b6` 393/`1ac81e4f`, slice `s6` 104/`31d35078` (28 tok early stop,
CUDA-style doc early-stop caused compressor bf16 read bug, fixed by `e6cbc735`). Root cause of the
remaining doc non-determinism/difference is **not isolated**: op graph facts above; bf16
`gemm_nt_f32` fix verified by oracle; new bf16 `fill` value=1.0 is the other trunk change; DSpark
spec-on is active (`num-speculative-tokens: 5`) and doc output varies across base/slice rows/runs
(base itself `b6` 1ac81 → `b7` 0dd55, slice quickbat eb731 → s7 1ac81). Follow-up slice.

## Open items

- Doc content non-determinism/drift root cause (new `fill` bf16=1 shared gate consumption in Metal
  MoE or spec/DSpark acceptance numerical ordering; follow-up slice).
- Warm ~149 GiB quiet window battery for final code (only ~320 GiB window available; TF auto-restore).
- GLP steering and `ds41_vision.h` fusions not exercised by the text battery / Mac verification.
- Code gate `1dbe203bd9891d72` PASS on `e6cbc735`; report/task/MEMORY commit `7863e660` final gate
  **`5f58e12089cdf944` PASS** (build-host 201 tests, build-mac, smoke-mac; evidence at
  `.harbor/evidence/2026-12-23T21-45-05-505Z-radiance-mac-5f58e12089cdf944.json`).
