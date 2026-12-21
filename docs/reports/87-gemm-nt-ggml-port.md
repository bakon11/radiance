# 87 — Port the Hyperloom gemm_nt_ggml candidate

**Status:** complete — Hyperloom/KernelForge candidate applied verbatim to the form table,
`radiance-1214-hip` build gate passed (digest `2eff2ffe5a73e2c8`), host `ref_test` /
`deepseek41_test` / `arch_test` 14/14 passed, no GPU opened, daily unchanged on `:8010`
with `serve-watchdog.timer` active.
**Branch:** `night/87-gemm-nt-ggml-port`
**Base:** `night/88-upstream-pr1505-merge` (`ef2c297a`)
**Date:** 2026-12-20.

## Kickoff brief

Task as understood: on base `ef2c297a`, apply the KEEP Hyperloom/KernelForge 1.3.0
candidate `215e1921` (branch `forge-gemm-nt-ggml` in
`/home/don/llms/research/hyperloom-study/radiance-clean`) to
`libr4d/r4d_ds41_gg_mr_forms.h`. The candidate parent's blob is identical to this base's
blob `18c5129e1f53291462a3feaf0b896d5619727312`, so the patch applies verbatim. The patch
is dispatch-table tuning only (no kernel body change, no ABI change): new M1 rows for
`GG_Q5_K 8192x1280` and `GG_Q6_K 5120x768` with the old rows re-scoped to M>=2, a new M1
row for `GG_Q6_K 1280x5120`, and WN bumps on two existing rows. Also fix the stale
header count and `#define R4D_GG_MR_FORMS_N` from 271 to 274 (table now holds 274 rows)
without touching `tools/gg_mr_forms.py`.

Plan: verify base and blobs; apply the candidate diff; hand-fix the count to 274; build
the worktree and run the `radiance-1214-hip` gate; run host ctest for
`ref_test|arch_test|deepseek41_test`; write this report; append one `MEMORY.md` line;
commit and push the branch to `fork`.

Acceptance: campaign outcome recorded with candidate SHA, 1.064921x mean case speedup,
SNR 87.55 dB, allclose True, earlier no-candidate campaigns noted as superseded; diff
against base touches only `libr4d/r4d_ds41_gg_mr_forms.h`,
`docs/reports/87-gemm-nt-ggml-port.md`, and `MEMORY.md`; forms.h has 274 rows and the
comment/define say 274; gate digest quoted, host `ref_test` / `deepseek41_test` pass,
branch pushed to `fork`; daily `:8010` healthy with resident model and
`serve-watchdog.timer` active.

## Campaign outcome

Hyperloom 1.3.0 + KernelForge 1.3.0, campaign `d75be52720cb4cfcbb127a773076f9af`, agent
backend DeepSeek on the M5Studio Mac endpoint (`http://192.168.1.165:8000/v1`, model
`DeepSeek-V4.1-Flash-1214-abliterated-release`), 1 iteration, **KEEP**:

- Baseline raw mean: `0.0242 ms` (pristine baseline and search start both `0.0242 ms`).
- Selected candidate raw mean: `0.0227 ms`.
- `mean_case_speedup`: `1.0649214037863473x` (+6.5%; required `1.018044x`), across 8
  shaped cases (`m1/m12` attn_q_b, shexp_down, m1 attn_kv/q_a, m4 shexp q8_0) with 3
  independent measurements (`measurement_mean_case_speedups`
  `1.0547347 / 1.0639544 / 1.0760750`).
- Correctness: SNR `87.55 dB` (`best_result.json` `snr_db`; validation pipeline text
  `PASS SNR=87.5dB`, `Verdict: ALL PASSED`), `allclose True`.
- Decision: KEEP; `validation_passed: true`, `correctness_passed: true`.
- Earlier campaigns on this target (402 out of credits / Nous hold) made no candidate and
  are superseded by this campaign.

Source artifacts in the study tree:
`forge_experiments/best_result.json`, `forge_experiments/candidates/iter_001/meta.json`,
`forge_experiments/best/iter_001/benchmark.json`,
`forge_experiments/best/iter_001/validation.txt`,
`forge_experiments/best/iter_001/forge.patch` (sha256
`445da630499efe334ebdf145a05326bbb4d2282fe0096cb2e1ffb5cbe83d7417`, identical to
`candidates/iter_001/change.diff`).

## Candidate provenance and blobs

- **Candidate commit:** `215e19215d570b2e9234a913279bde7ed1d0060b`
  (`iter-1: [gate edits=1 pass=True end=candidate_submitted turns=1 mean_case_speedu`),
  parent `dd4a655e78993e05053db253307eaad464363daf`, branch `forge-gemm-nt-ggml`.
- **Candidate parent blob:** `18c5129e1f53291462a3feaf0b896d5619727312` — identical to
  this base's `libr4d/r4d_ds41_gg_mr_forms.h` blob, so the verbatim `git apply` was clean.
- **Applied file blob:** `38d8e474a1087c84c0871088c1cd8b2b88be9cd3` (candidate-only blob
  `be1c2bfe3b230a9391f43e63262336fea88280f2` plus the 271→274 count fix).
- **Patch command:**
  `git -C /home/don/llms/research/hyperloom-study/radiance-clean show --format= 215e1921 -- libr4d/r4d_ds41_gg_mr_forms.h | git apply`

## Applied diff

Diff against base `ef2c297a` (candidate 7+/4- plus count fix 2+/2-):

```text
 libr4d/r4d_ds41_gg_mr_forms.h | 15 +++++++++------
 1 file changed, 9 insertions(+), 6 deletions(-)
```

The candidate part is:

- `GG_Q5_K 8192x1280` (`tp4_attn_q_b`): new M1 `H4R1w8` row `{1,1,4,1,0,8}` and the old
  `H2R1` row re-scoped to M2.
- `GG_Q6_K 1280x5120` (`attn_q_a`): new M1 `H1R1w8` row `{1,1,1,1,0,8}`.
- `GG_Q6_K 5120x768` (`tp4_shexp_down_r0`): new M1 `H4R1w8` row `{1,1,4,1,0,8}` and the
  old `H1R1` row re-scoped to M2; WN 0→4 on M12–16 `H4R2`.
- `GG_Q6_K 8192x1280` (`tp4_attn_q_b`): the M1 row changes from `H1R1` `{1,1,1,1,0,0}`
  to `H4R1w8` `{1,1,4,1,0,8}` (H 1→4, WN 0→8; the slice text calls this form `H1R4w8`,
  but the table columns are `H, R, MT, WN` and the row reads 4,1,0,8 like the other
  `H4R1w8` rows).
- No kernel body change, no new ABI; every row stays shape-keyed and model-agnostic.

## Header-count fix

The table now has **274** rows (`grep -c '^    { GG_'` = 274), so the header comment
(`* 271 entries. */`) and `#define R4D_GG_MR_FORMS_N 271` were updated to 274 in the
same file. This was a **hand edit** because the generator's bench inputs
(`build/mrbench/*.txt`) are not in the repo and cannot be re-run; `tools/gg_mr_forms.py`
was not touched. The macro is unused (`mr_pick` is a range-for over `kMrForms`), but the
count must not lie.

## Gate and tests

Host pre-warm build was done in a 32 GiB scope
(`systemd-run --user --scope -p MemoryMax=32G -- bash -c 'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 && cmake --build build -j8'`),
then the Harbor gate was run from `/home/don/llms/research/harbor`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/87-gemm-nt-ggml-port --json
```

Result (`rc=0`, evidence
`/home/don/llms/research/harbor/.harbor/evidence/2026-12-20T23-53-21-253Z-radiance-1214-hip-2eff2ffe5a73e2c8.json`):

```json
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/87-gemm-nt-ggml-port",
  "startedAt": "2026-12-20T23:53:21.253Z",
  "ms": 836,
  "steps": [
    {
      "id": "configure",
      "cmd": "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 > /tmp/1214-hip-configure.log 2>&1",
      "exit": 0,
      "ms": 430,
      "status": "passed",
      "tail": []
    },
    {
      "id": "build",
      "cmd": "cmake --build build -j8 > /tmp/1214-hip-build.log 2>&1 && test -x build/bin/radiance",
      "exit": 0,
      "ms": 406,
      "status": "passed",
      "tail": []
    }
  ],
  "digest": "2eff2ffe5a73e2c8"
}
```

**Gate digest: `2eff2ffe5a73e2c8` — passed.**

Host tests from the gated build:

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test' --output-on-failure
```

Exact output (`rc=0`):

```text
Test project /home/don/llms/research/radiance-r25m/.worktrees/night/87-gemm-nt-ggml-port/build
      Start 156: arch_test
 1/14 Test #156: arch_test ........................   Passed    2.62 sec
      Start 198: ref_test
 2/14 Test #198: ref_test .........................   Passed    0.56 sec
      Start 158: bailing_hybrid_arch_test
 3/14 Test #158: bailing_hybrid_arch_test .........   Passed    4.31 sec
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
12/14 Test #211: voxcpm2_arch_test ................   Passed    0.03 sec
      Start 213: wan_arch_test
13/14 Test #213: wan_arch_test ....................   Passed    0.00 sec
      Start 217: zimage_arch_test
14/14 Test #217: zimage_arch_test .................   Passed    0.00 sec

100% tests passed, 0 tests failed out of 14

Label Time Summary:
fast    =   8.02 sec*proc (14 tests)
unit    =   8.02 sec*proc (14 tests)

Total Test time (real) =   8.09 sec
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

- The KEEP is a **kernel-level 8-shape harness** result (mean_case_speedup 1.064921x on
  the shaped bench cases), not a real-model measurement. The real-model cold-prefill /
  decode A/B is a separate conductor step; decode's `gemm_nt_ggml` share (~22% of device
  time, first by launch count) may not move by the same 6.5%, and no quality-gate
  (KLD/HE/GSM) run was done here.
- The 271→274 header count was hand-fixed; the generator (`tools/gg_mr_forms.py`) was not
  re-run because its bench inputs (`build/mrbench/*.txt`) are not in the repo.
- No new kernel code: the change is entirely dispatch-table selection in `mr_pick`.

## Files touched

- `libr4d/r4d_ds41_gg_mr_forms.h`
- `docs/reports/87-gemm-nt-ggml-port.md`
- `MEMORY.md`
