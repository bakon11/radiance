# 79 — Port the Hyperloom FP8 sparse-sink attn_sparse_sink candidate

**Status:** complete — single-kernel Hyperloom candidate applied, `radiance-1214-hip` gate
passed, host tests passed. Post-gate e2e on spare `:8011`: quality passes, cold-prefill
gain +1.48% median → **PARK** (below the 5% KEEP bar); daily unchanged.
**Branch:** `night/79-sparse-sink-port`; **Base:** `night/73-moe-iq2-iu8`
(`2bb5fefa`). **Date:** 2026-12-19.

## Kickoff brief

Task: on base `night/73-moe-iq2-iu8`, whose `libr4d/r4d_ds41_sparse.hip` blob is
`8bb160cfe5cb2ffe623cc13e2c912888caf6757d`, apply the exact Hyperloom/KernelForge
1.3.0 candidate diff from commit `6ac1da217fb9d59032577cb9fae429f332c912ed`
(parent `67f0799f`, branch `forge-sparse-sink` of
`/home/don/llms/research/hyperloom-study/radiance-clean`) for
`ds41_attn_sparse_sink_wm_kernel` only. Add no other Hyperloom file (no harness,
driver, or program files).

Plan: confirm base and blobs; apply and inspect the single-file diff; run the
`radiance-1214-hip` build gate in this worktree; run
`ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test' --output-on-failure`;
write this report with SHAs, diffstat, patch source, gate digest, test output, and
measured Hyperloom numbers; append `MEMORY.md` only after the gate passes; commit
and push the branch to `fork`.

Acceptance: diff against base contains only `libr4d/r4d_ds41_sparse.hip`,
`docs/reports/79-sparse-sink-port.md`, and `MEMORY.md`; gate passes and its digest
is quoted; `ref_test`, `arch_test`, and `deepseek41_test` pass; report committed;
branch pushed to `fork`; daily on `:8010` still reports the resident model and
`serve-watchdog.timer` is active.

## Base and candidate

- **Base branch:** `night/73-moe-iq2-iu8`, HEAD `2bb5fefa` (slice base).
- **Base kernel blob:** `8bb160cfe5cb2ffe623cc13e2c912888caf6757d`.
- **Candidate commit:** `6ac1da217fb9d59032577cb9fae429f332c912ed`
  (`iter-3: [gate edits=1 pass=True end=converged turns=1 mean_case_speedup=1.186802`),
  parent `67f0799fa7574c1758e750dd942ca4a0dfc3dc63`, branch `forge-sparse-sink`.
- **Candidate kernel blob:** `e254bb51265c908d70e5e190543b18397dfe5445`.
- **Patch source:**
  `git -C /home/don/llms/research/hyperloom-study/radiance-clean show --format= 6ac1da217fb9d59032577cb9fae429f332c912ed -- libr4d/r4d_ds41_sparse.hip`
  (`forge_experiments/candidates/iter_003/change.diff`, sha256
  `82165c6d7a0beec74db4ca161f0cd6e58c83140f2100e3b944a733c55d90a663`).
- **Applied file blob:** `e254bb51265c908d70e5e190543b18397dfe5445` — exact match to the
  candidate kernel blob.

## Diffstat

```
 libr4d/r4d_ds41_sparse.hip | 80 +++++++++++++++++++++++++++++-----------------
 1 file changed, 51 insertions(+), 29 deletions(-)
```

Only `libr4d/r4d_ds41_sparse.hip` is changed by the port; no Hyperloom harness,
driver, or program file was added.

## Inspection of the change

Confined to `libr4d/r4d_ds41_sparse.hip`; the generic non-LF8 path and the decode
path (`ds41_attn_sparse_sink_kernel` and the decode band) are untouched. The diff
contains only the candidate change:

- Drops the `LO` hi+lo bf16 P split for a single RNE-rounded bf16 P tile
  (`ds_rne_hi` packing), cutting the output pass from 16 to 8 WMMAs per tile.
- Adds `ds_wm_ld_bf16` and `ds_wm_ld_f8` tile-uniform load helpers.
- For LF8 tiles wholly inside the window (`(t+1)*16 <= a.win`), copies the raw bf16
  key rows into `kn` and reads K^T directly with `ds_load_tr` from global memory,
  skipping the fp8 widen and LDS transpose/sync.
- For LF8 tiles wholly compressed (`t*16 >= a.win`), uses the uniform f8 widen with
  compact loads (`ds_wm_ld_f8`: four distinct uint4 mirrored into `r[4..7]` plus
  the four scale bytes).
- Mixed boundary tiles keep the existing per-lane `ds_dual_ld8`/`ds_dual_cvt8`
  widen and LDS transpose path. The same uniform selection is used for the tile
  preload.

## Hyperloom measurement and correctness

From the KernelForge campaign on `ds41_attn_sparse_sink_wm_kernel` (`LF8`,
`<true, true>`, shape `M=4608`, `H=16`, `D=512`, `win=128`, `topk=512`, `ratio=4`,
one TP4 rank):

- **Baseline:** `2.4792 ms` (pristine reference `2.47922 ms`).
- **Candidate:** `2.0895 ms`; three independent measurements medians
  `2.08953` / `2.09253` / `2.08493 ms`.
- **Mean case speedup:** `1.186802×` (+18.7%); `delta_vs_best_pct` `18.68`.
- **Correctness:** SNR `54.09 dB`, `allclose True`; validation `ALL PASSED`
  (`Full suite: PASS SNR=54.1dB`). Driver gate: SNR >= 35 dB, `rel_l2 < 1e-2`,
  peak error < 5% of reference peak. (The baseline SNR was `79.06 dB`; the single
  RNE bf16 P tile changed numerics but stayed well inside the gate.)
- **Decision:** KEEP; `validation_passed: true`.

## Gate and tests

- **Harbor gate** (`radiance-1214-hip`, run from the Harbor checkout):
  ```
  cd /home/don/llms/research/harbor && \
    bun workflow/src/cli.ts gate radiance-1214-hip \
      --repo /home/don/llms/research/radiance-r25m/.worktrees/night/79-sparse-sink-port --json
  ```
  **Result: `verdict: pass`, `status: passed`, digest `aa06cb032fd7f8e9`**
  (evidence `2026-12-19T19-49-05-276Z-radiance-1214-hip-aa06cb032fd7f8e9.json`;
  configure exit 0, 1914 ms; build exit 0, 697571 ms; total 699486 ms).

- **Host tests** from the built worktree:
  ```
  ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test' --output-on-failure
  ```
  Exact output:
  ```
  Test project /home/don/llms/research/radiance-r25m/.worktrees/night/79-sparse-sink-port/build
        Start 147: arch_test
   1/10 Test #147: arch_test ........................   Passed    2.36 sec
        Start 181: ref_test
   2/10 Test #181: ref_test .........................   Passed    0.41 sec
        Start 149: bailing_hybrid_arch_test
   3/10 Test #149: bailing_hybrid_arch_test .........   Passed    4.40 sec
        Start 150: breeze_arch_test
   4/10 Test #150: breeze_arch_test .................   Passed    0.01 sec
        Start 151: deepseek41_test
   5/10 Test #151: deepseek41_test ..................   Passed    0.02 sec
        Start 159: fishomni_arch_test
   6/10 Test #159: fishomni_arch_test ...............   Passed    0.00 sec
        Start 161: flint_arch_test
   7/10 Test #161: flint_arch_test ..................   Passed    0.28 sec
        Start 176: qwen3vl_arch_test
   8/10 Test #176: qwen3vl_arch_test ................   Passed    0.01 sec
        Start 187: spark25_arch_test
   9/10 Test #187: spark25_arch_test ................   Passed    0.01 sec
        Start 191: wan_arch_test
  10/10 Test #191: wan_arch_test ....................   Passed    0.00 sec

  100% tests passed, 0 tests failed out of 10

  Label Time Summary:
  fast    =   7.50 sec*proc (10 tests)
  unit    =   7.50 sec*proc (10 tests)

  Total Test time (real) =   7.57 sec
  ```
  `ctest` exit code 0; `ref_test`, `arch_test`, and `deepseek41_test` all passed.

## GPU and daily

This slice opened no GPU and leaves the daily unchanged: only configure/build and
host tests ran, with no device/harness run. At exit, `:8010` reports
`DeepSeek-V4.1-Flash` `state: resident` (container
`ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`, TP4) and
`serve-watchdog.timer` is `active`.

## E2E measurement on spare `:8011` (post-gate, 12-19 19:14–19:17 CST-6)

Run after the review accepted the branch: candidate worktree `night/79-e2e`
(HEAD `eadcf9a9`, configure/build rc 0) versus base worktree
`night/71-iq2-decode-valu` (same default-path identity as `night/73`).
Base bin `03970297d45e988ab17d3bdfd3317e0625b11289c527ab6efcd72bdde7bcce7b`,
lib `457e759d5f47903c6df07aa90827fd43c99947d5d3b1379740889007e1bf4d68`;
candidate bin `a27c729d3613708ba37ea1b47ef391d74263912d45fbd5b3ae2c889dd17b1b4f`,
lib `7d87aec0291c69766aeccc9de1f5016b851bda6ceb27a11bf9b1f9f7394854ec`.
Request `20f0f159a0d228a9617cbb785bc290407869551ee2033d8a99ead304db0b782e`;
config `f72daed6275b38be366c9b9321a3fc605163ced559b678eff50b923ca8a784a9`
(`arm-unprofiled.yaml`, same both arms). Every arm booted alone on `:8011` via
`window-down.sh` / `restore-daily.sh`; the daily was restored after each arm.

**Quality gate first** (candidate vs stock reference, same config both sides):

- KLD (`kld-record` + `kld-score`, `--vram-kv 260 MiB` side): mean `0.010498`,
  top-1 agreement `96.394%`, PPL ratio `0.99792` (reference PPL `2.9664`). Pass.
  (Slice 73 candidate read mean `0.012722`, top-1 `96.342%`, ratio `0.99785`.)
- HumanEval @164: base `156/164` (95.1%), candidate `158/164` (96.3%).
- GSM8K @200: base `198/200` (99.0%), candidate `196/200` (98.0%).

**Cold prefill A/B** (22,022-token prompt, `cache=0`, 3 alternating boots per arm):

| rep | base `prompt_ms` | candidate `prompt_ms` |
|---|---:|---:|
| 1 | 5873.3 | 5628.5 |
| 2 | 5717.3 | 5702.6 |
| 3 | 5788.5 | 5723.6 |
| **median** | **5788.5** | **5702.6** (+1.48%) |
| **mean** | **5793.0** | **5684.9** (+1.90%) |

Decode probe (48 tokens): base `384.14 ms` → candidate `382.56 ms` (flat).
Greedy top token differed by arm (`The` 3/3 base, `I` 3/3 candidate) — the intended
RNE bf16 P-tile rounding change, covered by the quality gate.

**Verdict: PARK.** Quality passes, decode flat, but cold-prefill median gain of
1.48% is below the slice-73 KEEP bar (≥5% median improvement). The kernel-level
KEEP remains (+18.7% on the 4608-token WM shape). Daily `:8010` restored with
`DeepSeek-V4.1-Flash` resident and `serve-watchdog.timer` active.
