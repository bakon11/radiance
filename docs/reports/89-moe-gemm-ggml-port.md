# 89 — Port the Hyperloom moe_gemm_ggml candidate

**Status:** complete — Hyperloom/KernelForge candidate applied verbatim,
`radiance-1214-hip` build gate passed (digest `3fce6354c31698fa`), host `ref_test` /
`deepseek41_test` / `arch_test` 14/14 passed, no GPU opened, daily unchanged on `:8010`
with `serve-watchdog.timer` active.
**Branch:** `night/89-moe-gemm-ggml-port`
**Base:** `night/87-gemm-nt-ggml-port` (`1e464f30`)
**Date:** 2026-12-21.

## Kickoff brief

Task as understood: on base `1e464f30` (daily freeze `ds41-1214-s87-gemm-20261221`), port
the KEEP Hyperloom 1.3.0 + KernelForge 1.3.0 candidate
`3f15b47a2f7cfc3ffa9f590fc8a6d1886be3b9a7` (branch `forge-moe-gemm-ggml` in
`/home/don/llms/research/hyperloom-study/radiance-clean`) for the `moe_gemm_ggml` target.
Base blobs verified identical to candidate parent blobs (`ad98d5dd...` for
`libr4d/r4d_ds41_ggml.hip`, `aa6479ea...` for `libr4d/r4d_ggml_wmma.hip`), so the
candidate diff applies verbatim.

Plan: verify the two blobs and candidate; `git apply` only the candidate diff; inspect the
new IQ3_XXS WMMA decode path and the IQ2 MoE occupancy/balance fixes; confirm generic and
decode paths intact and no harness/driver/program files ported; build the worktree and run
the `radiance-1214-hip` gate; run host `ref_test`, `deepseek41_test`, `arch_test` from the
gated build; write this report; append one `MEMORY.md` line; commit and push the branch to
`fork`. No GPU lease opened, daily `:8010` untouched.

Acceptance: campaign outcome recorded (candidate SHA, 1.180666x mean case speedup,
SNR 86.70 dB, allclose True); diff against base touches only `libr4d/r4d_ds41_ggml.hip`,
`libr4d/r4d_ggml_wmma.hip`, `docs/reports/89-moe-gemm-ggml-port.md`, `MEMORY.md`; gate
digest quoted; host tests pass; branch pushed to `fork`; daily `:8010` healthy with
resident model and `serve-watchdog.timer` active.

## Campaign outcome

Hyperloom 1.3.0 + KernelForge 1.3.0, campaign `6a0b9a1443f748e5a8951683e3a6ff13`
(experiment `cc5a3f1e`), agent backend DeepSeek on Refuseless fast
(`deepseek-v4.1-flash-abliterated-fast`), 1 iteration, **KEEP**:

- Baseline raw mean: `0.0895 ms` (pristine baseline and search start both `0.0895 ms`).
- Selected candidate raw mean: `0.0751 ms`.
- `mean_case_speedup`: `1.1806655811573759x` (+18.1%; required `1.005919x`), across
  the 5 shaped MoE bench cases (`iq2_gate_m1 0.101601`, `iq2_down_m1 0.061361`,
  `iq2_walk_v2 0.033001`, `iq3_gate_m1 0.112640`, `iq3_down_m1 0.067040` ms, 3
  independent measurements).
- Correctness: SNR `86.70 dB` (`best_result.json` `snr_db`; validation pipeline text
  `PASS SNR=86.7dB`, `Verdict: ALL PASSED`), `allclose True`, `validation_passed: true`,
  `correctness_passed: true`.
- Decision: KEEP (`kept: true`).

Source artifacts in the study tree:
`forge_experiments/best_result.json`, `forge_experiments/candidates/iter_001/meta.json`,
`forge_experiments/best/iter_001/benchmark.json`,
`forge_experiments/best/iter_001/validation.txt`,
`forge_experiments/best/iter_001/forge.patch` (sha256
`3bd13aef5a69dfdcda660e62fd336c69291762c8739e32e81a7d34c0f3989e34`).

## Candidate provenance and blobs

- **Candidate commit:** `3f15b47a2f7cfc3ffa9f590fc8a6d1886be3b9a7`
  (`iter-1: [gate edits=2 pass=True end=candidate_submitted turns=4 mean_case_speedu`),
  parent `23d6079306f9cd14d749edc001fb3c2843a64c9b`, branch `forge-moe-gemm-ggml`.
- **Candidate parent blobs:** `ad98d5dd6ecfcf754dc80a9940451efac6bc7c6f` for
  `libr4d/r4d_ds41_ggml.hip` and `aa6479ea5c4c710a92bce7ee20dfa623a713e691` for
  `libr4d/r4d_ggml_wmma.hip` — both identical to this base's blobs.
- **Applied file blobs:** `0e41d65b0284da43728d91ea0df08b6d3a24749b` and
  `d3cc13a622f6ea0d61e55a91f647a751ce5268f0` — identical to the candidate's file blobs
  (`git hash-object` == `3f15b47a:<path>`).
- **Patch command:**
  `git -C /home/don/llms/research/hyperloom-study/radiance-clean show --format= 3f15b47a -- libr4d/r4d_ds41_ggml.hip libr4d/r4d_ggml_wmma.hip | git apply`

## Applied diff

Diff against base `1e464f30`:

```text
 libr4d/r4d_ds41_ggml.hip |  24 ++-
 libr4d/r4d_ggml_wmma.hip | 453 ++++++++++++++++++++++++++++++++++++++++++-----
 2 files changed, 428 insertions(+), 49 deletions(-)
```

Only the candidate diff is applied and no harness, driver or program files are ported
(`tools/hyperloom/forge_moe_gemm_ggml/` stays only in the study tree).

### New IQ3_XXS WMMA decode path (`libr4d/r4d_ggml_wmma.hip`)

- `kIwIq3xxsGrid[256]` constant (the libquant `iq3xxs_grid` values) plus `iq3w_kw` wave
  count and `iq3w_group` (grid lookups + `gw_sign_word` signs), and `iq3w_tile<MR>` /
  `iq3w_tile_lds<MR, DK>` using the same `wmma_f32_16x16x16_bf16_w32_gfx12` tile as the
  IQ2 path.
- `iq3w_kernel<1, MR, OT, CH>` (one 16-row token tile a launch) and
  `iq3w_moe_ls_kernel<CH>` (one-token MoE rows walked in LDS, dynamic LDS sized to K,
  grid table and x row 0 in LDS, two tiles a block via `kGwI3Tiles = 2`).
- `r4d_ggml_wmma_moe_iq3` entry point (`T <= 8`, `AR == 1`, `K <= 5120`, 98-byte IQ3
  blocks, `w_ld == K/256*98`) with `pick_gy`-style grid balance.
- `r4d_ggml_wmma_gemm` and `launch()` now take a type selector `ty` (`1 = IQ2_XXS`,
  `2 = IQ3_XXS`, `0 = Q8_0`); `gg_gemm` routes `GG_IQ3_XXS` in the decode band, and
  `gg_moe` dispatches `r4d_ggml_wmma_moe_iq3` for `GG_IQ3_XXS` one-token rows.

### IQ2 MoE occupancy / balance fixes

- `iq2w_kw` 4-wave split: `nb >= 8` now returns `8` for multiples of 8, `4` where `nb`
  is a multiple of 4 but not 8 (e.g. K=5120, nb=20), else `8`; marked host+device.
- Wave-aware `pick_gy(gx, cap)` minimizes `waves x experts-a-block` (cap = blocks a card),
  replacing the old `(gx + 255)/gx` heuristic for `T < ne` in the walk, dx and ls grids.
- Dynamic LDS in `iq2w_moe_dx_kernel`: `s_dd`/`s_db` are `[nb][8][16]` in dynamic shared
  memory (launch size `nb*1024 + 512`), replacing the fixed `[kGwDxMaxNb][8][32]`; the dx
  path also opens for `AR <= 2` and is caps its `gy` by the LDS-limited blocks a card.
- Single-row P in `iq2w_moe_ls_kernel` (and the new `iq3w_moe_ls_kernel`): `AR == 1` uses
  `iq2w_tile_lds<1, false>`, stores one row per wave in `sP[2][KW][16]`, and the
  reduction writes live rows / zeroes dropped slots.
- Generic (non-WMMA) and decode paths are otherwise intact; `r4d_ggml_wmma_gemm` keeps
  its Q8_0 branch and shape checks.

## Gate and tests

Host pre-warm build in a 32 GiB scope (gate then incremental):

```bash
systemd-run --user --scope -p MemoryMax=32G -- bash -c \
  'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 && cmake --build build -j16'
```

Harbor gate run from `/home/don/llms/research/harbor`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/89-moe-gemm-ggml-port --json
```

Result (`rc=0`):

```json
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/89-moe-gemm-ggml-port",
  "startedAt": "2026-12-21T23:27:54.915Z",
  "ms": 911,
  "steps": [
    {
      "id": "configure",
      "cmd": "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 > /tmp/1214-hip-configure.log 2>&1",
      "exit": 0,
      "ms": 495,
      "status": "passed",
      "tail": []
    },
    {
      "id": "build",
      "cmd": "cmake --build build -j8 > /tmp/1214-hip-build.log 2>&1 && test -x build/bin/radiance",
      "exit": 0,
      "ms": 415,
      "status": "passed",
      "tail": []
    }
  ],
  "digest": "3fce6354c31698fa"
}
```

**Gate digest: `3fce6354c31698fa` — passed.**

Host tests from the gated build:

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test' --output-on-failure
```

Exact output (`rc=0`):

```text
Test project /home/don/llms/research/radiance-r25m/.worktrees/night/89-moe-gemm-ggml-port/build
      Start 156: arch_test
 1/14 Test #156: arch_test ........................   Passed    2.55 sec
      Start 198: ref_test
 2/14 Test #198: ref_test .........................   Passed    0.59 sec
      Start 158: bailing_hybrid_arch_test
 3/14 Test #158: bailing_hybrid_arch_test .........   Passed    4.23 sec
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
 9/14 Test #178: laguna_arch_test .................   Passed    0.15 sec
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

Label Time Summary:
fast    =   7.92 sec*proc (14 tests)
unit    =   7.92 sec*proc (14 tests)

Total Test time (real) =   7.99 sec
```

## GPU / daily state

This slice opens no GPU: it ran only the HIP `gfx1201` compile gate (no card opened) and
host ctest. No daily config, freeze, or serve was changed. Read-back at the end:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

systemctl --user is-active serve-watchdog.timer   -> active
systemctl --user is-enabled serve-watchdog.timer  -> enabled
```

## Honest caveats

- The KEEP is a **kernel-level 5-shape harness** result (mean_case_speedup 1.180666x on
  the `moe_gemm_ggml` bench cases), not a real-model measurement. Real-model
  cold-prefill / decode A/B is a separate conductor step; the probe's 350.0 ms / 22.5%
  decode-step share (2,720 calls) may not move by the same 18.1%, and no quality gate
  (KLD/HE/GSM) was run here.
- The candidate is ported **verbatim**. A self-review noted one pre-existing candidate
  corner case left untouched to keep the port literal: at K=3072 (nb=12) the IQ2
  `iq2w_kw` now returns 4 (`tpb=2`, `gx=N/32`) while `iq2w_moe_dx_kernel` still indexes
  `blockIdx.x` as a 16-column tile and folds blocks with stride KW=8. The 1214 model's MoE
  shapes are K=5120 (gate_up, nb=20, walk path) and K=2304 (down, nb=9, dx path), so
  nb=12 is not hit by the target model. Worth a follow-up if a K=3072 MoE shape appears.
- No new kernel ABI: the new symbols are internal to `libr4d/r4d_ggml_wmma.hip` plus the
  two `extern "C"` entry points declared in `libr4d/r4d_ds41_ggml.hip`.

## Files touched

- `libr4d/r4d_ds41_ggml.hip`
- `libr4d/r4d_ggml_wmma.hip`
- `docs/reports/89-moe-gemm-ggml-port.md`
- `MEMORY.md`
