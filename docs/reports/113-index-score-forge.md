# 113 — Hyperloom forge pack for `index_score` (author pack + pilot campaign)

**Status:** complete — pack authored on study branch `forge-index-score` at `bf6ed212`; one daily-down
pilot window on the current 130k daily (`ds41-1214-v2140-ced-chunk12k-pool-20261229`) using the
M5Studio Mac `:8000` endpoint. **Baseline (correctness + timing) passed**: SNR **87.20 dB**,
allclose True, `r1_noblock` **3.84 ms**, `r2_noblock` **1.90 ms**, in-process median **2.87 ms**
(112 production per-call: 3.47 / 1.75 ms). Campaign outcome: **empty diff — no candidate edit
landed** (`mean_case_speedup` **1.000×**, `best_commit=""`, `iteration_count=0`,
`best_ms = baseline_ms = 2.821 ms`); no 114 port slice.

## Pack — `tools/hyperloom/forge_index_score/` (study `radiance-clean`, base `05afb7af`)

The study checkout was moved from the old `forge-ar-oneshot` tree (`0bc83cc4`, pre-99/100) to the
chosen integrated night base `night/112-profile-130k` (`05afb7af`) so the pack compiles and
measures the CURRENT `libr4d/r4d_ds41_sparse.hip` (`ds41_index_score_wm_kernel<HT, KF8, KEEP>`,
`r4d_rad_ds41_index_score`, `index_keeps` block-8 path present). Branch `forge-index-score` holds
commit `bf6ed212` (pack only; `radiance-clean` build object under `build/hyperloom-index-score/`).

Files:

- `driver.py` — stdlib-only argparse driver (`parse_known_args`), compiles `harness.hip` (which
  `#include`s `../../../libr4d/r4d_ds41_sparse.hip`) with a content-digest object cache (`-O3
  -std=c++17 --offload-arch=gfx1201 -ffp-contract=off -pthread -I abi -I libr4d -I kernelcommon`),
  links `build/hyperloom-index-score/harness`, forwards `--bench-mode --warmup N --iters N`,
  `--ref-bench-mode`, `--profile-run`; requires `SNR:` + `median_ms:` in bench output. Compile:
  12 s CPU-only (safe beside the live daily); execution only inside the daily-down window.
- `harness.hip` — defines the `r4d_emit` dispatch-log hooks, builds cache/q/w/bt/pos/cu, runs the
  exact scalar oracle, the WMMA candidate, prints `SNR:`, `allclose:`, `case_ms:` and `median_ms:`.
- `program.md` — objective (index_score prefill WMMA form, production no-block mix 17.16 pp of the
  19.77 % index_score share), protected driver, generic-shape rules (keep block-8 gather path and
  scalar exact body intact), case geometry.
- `run_example.sh` — sources `venv-1.3.0` + `agent-env.sh`, `DSH_HOME=.dsh-index-score`, runs
  `kernelforge forge-loop --workspace radiance-clean --kernel libr4d/r4d_ds41_sparse.hip
  --source-files ...,--target-functions ds41_index_score_wm_kernel,ds41_index_score_kernel,index_score_body
  --kernel-backend hip --gpu-target gfx1201 --agent-backend deepseek --model $DSH_MODEL
  --snr-threshold 35.0 --max-hours 1.0 --git-branch forge-index-score --profile-timeout-sec 120
  --result-json $STUDY/pilot-index-score-result.json`, with an optional absolute
  `DEADLINE_UNIX`.

### Driver cases — production call mix from 112

`index_score` at 130k prefill is 19.77 % of the 4-rank total; 99/100's block-8 gather skip is
2.60 pp, so the no-block calls are **17.16 pp** (`ratio=1` 6.83 pp @ 3.47 ms/call + `ratio=2`
10.33 pp @ 1.75 ms/call). The driver times those two no-block forms; the block-8 case is optional
and omitted (already covered by 99/100; the kernel's KEEP path must still compile and stay
correct for generic shapes).

Geometry from `arch/deepseek41/deepseek41.cpp` (`i_score` lambda, `index_score_body`): op arg
`width = max_ctx / ratio + 1` = **409601** (r1) / **204801** (r2) is the score-plane row stride
`sr`; runtime `s.C = live = min(width, (max_ctx_len + max_q_len)/ratio + 1)` is the column slice
`bcol(m.score, 0, live, R)` (the kernel walks only `C` columns, not `width`). At the 130k-context
average absolute position (~65k; chunk end 73,728) `live = 73729` (r1) / `36865` (r2), so the
driver sets `C = 73729/36865`, `sr = 409601/204801`, `M = 256` (a full `irows` run), rows
`pos0 = 65000..65255`, `H = 32`, `Dm = 128`, `wscale = 1/sqrt(128*32) = 0.015625`, `block = 8`
absent (`keep = nullptr`, `block = 1`), `key_format = e4m3_ue8m0_32`, `cbs = ratio`,
`slot = 144/ratio` (144-byte E4M3 block entry), identity block table with `C` blocks, random E4M3
cache bytes (no NaN code, UE8M0 scale bytes 2^-3..2^5), q/w random bf16 in [-1,1], `cu = {0, M}`.

- `r1_noblock`: ratio 1, `width=409601` (`sr`), `C=73729`, `M=256`, `pos0=65000`, reach ~65k,
  grid `ceil(73729/128)=577 × ceil(256/8)=32`, block 256, LDS 0.
- `r2_noblock`: ratio 2, `width=204801` (`sr`), `C=36865`, `M=256`, `pos0=65000`, reach ~32.5k,
  grid `ceil(36865/128)=289 × 32`, block 256, LDS 0.

Candidate launch mirrors the production WMMA choice (`M > kWmRows=48`, `H=32 > 16`, kf8,
no keep): `ds41_index_score_wm_kernel<2, true, false><<<(C+127)/128, (M+7)/8, 256, 0>>>`.
Oracle is the exact scalar kernel `ds41_index_score_kernel<1, true, R4dUnchained>` (libref's bits;
epb=256, grid `(C+255)/256 × M`), so the only difference is the WMMA dot summation order.
SNR = `-20 log10(sqrt(sum(diff²)/sum(ref²)))`; `allclose = rel < 1e-2 && worst(mx/mr) < 0.05 &&
finite` (NaN fail; matching `-inf` past-reach positions allowed); exit non-zero when not allclose.
`median_ms` is the unweighted mean of the two case medians (equivalent equal-weight case
aggregate). Baseline measured in the pilot window: SNR **87.20 dB**, allclose **True**,
`r1_noblock` **3.840 ms**, `r2_noblock` **1.897 ms**, `median_ms` **2.868 ms** (10-iteration
preflight; campaign baseline anchor **2.821 ms**). 112 production per-call 3.47 / 1.75 ms differs
by ~10 % because the study base compile/clock differs slightly from the daily freeze binary and
the in-process event excludes multi-rank launch skew.

## Pilot campaign (one daily-down window, M5Studio Mac `:8000`)

Window `hl113d` 04:26:04–04:57:33 (deadline-unix 05:10, aborted early for the 90-min hard stop),
tmux inside `with-daily-down.sh`; baseline preflight SNR **87.20 dB**, allclose True,
`r1_noblock 3.840 ms`, `r2_noblock 1.897 ms`, `median_ms 2.868 ms`; forge-loop baseline anchor
**2.821 ms**. Analysis refresh timed out at 120 s twice (M5 long context) and retried/fallback static
bundle. Iteration 1 started 04:30:28 (`remaining 38 min`). The M5 lane spent 28 DSH steps
(~12 min) on ISA/profile investigation — compiled `harness.hip` to gfx1201 ISA in `/tmp/isa1`,
built an occupancy probe `/tmp/mb`, ran `rocprofv3` counter passes in `/tmp/prof1` — and was still
generating at step 28 with **zero edits to `libr4d/r4d_ds41_sparse.hip`** when the window was
aborted with one `tmux send-keys C-c` at 04:57:33 (the same ISA/rocprof approach was its
Analysis lane). Wrapper trap restored the daily: `restore-daily.sh` rc 0, `:8010` health
`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}` at 04:58:17 READY, watchdog
`serve-watchdog.timer` active/enabled. `pilot-index-score-result.json` (mtime 04:23:35, the
corrected-harness zero-iteration run): `iteration_count 0`, `best_iteration 0`, `best_commit ""`,
`mean_case_speedup 1.0`, `baseline_ms 2.821`, `best_ms 2.821`, `case_aggregate arithmetic`,
`remote_publication.state empty_diff`; no candidate commit (study branch `forge-index-score` tip
`bf6ed212`). `pilot-index-score.log` preserves the full window log; the current (aborted) campaign
dir is `radiance-clean/forge_experiments` (archived siblings `-aborted` and `-empty`).

## Verdict and e2e estimate

**Pilot outcome: NO-GO (empty diff) for this window; pack KEEP stands as a validated pack, not a
kernel win.** No code was changed, so no port/gate/130k A/B was possible; 114 (port + gate + A/B)
is deferred until a campaign lands an edit. To clear the ≥5% daily KEEP bar from the 17.16 pp
no-block share, a candidate needs an average no-block kernel time reduction of **≥27.7%**
(≈1.38× speedup, `0.0476/0.1716`; e2e `f = 0.0683·(1-1/g1) + 0.1033·(1-1/g2)`); if the 2.60 pp
block-8 keep path gains equally from a general change, the required average reduction falls to
**≈24%** (≈1.32×). No number can be quoted yet; the pack baseline (SNR 87.20 dB, allclose True,
2.87 ms median) and the production geometry are ready for the retry. The dominant blocker was
M5Studio long-context turn latency at ~60k DSH context (ISA/rocprof investigation, no edit in
12 min), so rerun with `agent-env-refuseless-fast.sh` once credits return, or pre-provide the
analysis bundle / a bigger `--profile-timeout-sec` and a full ≤1 h window. No merge; daily intact.

## Operational notes

- Refuseless-fast endpoint was out of credits (`insufficient_credits_for_hold`), so the pilot used
  the M5Studio Mac endpoint (`agent-env.sh`); the Mac daily stayed up.
- The first launch (03:59–04:12) used `C = width` (409,601) and measured 4.27 / 2.10 ms; the kernel
  actually walks only `C = live`, so ~3/4 of that grid was pure `-inf` tail writes production never
  runs. Aborted with one `tmux C-c`; the double C-c interrupted the wrapper's `restore-daily.sh`, so
  the daily was restored manually (`RESTORE_RC=0`, 30 s). The harness was fixed to `C = live`,
  `sr = width`, recompiled, and committed (`bf6ed212`).
- A second launch (04:22) hit `workspace already contains a Forge campaign` because the aborted
  campaign's `forge_experiments` was still in the workspace → moved to
  `forge_experiments-index-score-20261229-aborted`; an empty launch at 04:23 hit the 30-min
  `budget_reserve_sec=1800` (a `--deadline-unix` under 30 min makes the analysis deadline already
  expired, `Analysis deadline exhausted before session start`) → archived to
  `forge_experiments-index-score-20261229-empty` and relaunched at 04:26 with deadline 05:10.
- Analysis refresh hit the 120 s DSH timeout twice (M5 long-context; static fallback evidence was
  used). `forge-loop` uses `budget_reserve_sec=1800` and `--profile-timeout-sec 120`.
- Daily restore verified in the wrapper: `:8010` health `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`,
  `serve-watchdog.timer` active/enabled. Result JSON: `pilot-index-score-result.json` in the study
  root; candidate commits on study branch `forge-index-score`; pack files are not in the radiance
  repo (no gate, no merge). Push: `night/113-index-score-forge` to `fork` = GitHub.
