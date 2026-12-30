# Slice 130 — 129 `all_reduce` fusion re-run on the true daily-line base (PARK)

**Status:** complete — base `night/115-index-score-port` (`0752e2757c3e5db1f554205b76dfbf09f84c3678`,
daily-line tip); port commit `be6f5b35be3fbf888860067554b905f8203a692c`. 129's engine changes
re-ported verbatim in substance; clean-base gate `a3c6204fd8a342d0`, ported-tree gate
**`62ed8f668d4ff175`** PASS; ctest 4/4 suites passed; full-slice review verdict `merge` (record `2026-12-30T14-50-25-056Z-night-130-amd-ar-fusion-dailybase-1798642214876.json`, 10.5 s, 30 567-byte diff, not truncated).
Matched-base three-arm e2e in one `:8011` window (freeze `eebb369678e1eae9…`, base build,
base+129): 130k spec-OFF cold medians F `26,597.5` ms / B `25,283.0` ms / C `25,273.6` ms
(C vs F +4.98 %, C vs B +0.04 %). **Verdict: PARK** — acceptance ≥5 % at 130k over
**both** freeze and matched base not met; daily untouched.

**Branch:** `night/130-amd-ar-fusion-dailybase` · **Base:** `night/115-index-score-port` (`0752e275`)
· **Date:** 2026-12-30 · **Size:** M.

## Why this slice

129 (PARK) built its A/B on the main-line/Metal chain `13c8cb1a`, 128 commits behind the daily-line
`night/108` (`6e2c0f15`) that built the daily freeze `eebb369678e1eae9…`. Missing daily-line pieces
alone cost ~5 s at 130k (`gemm_nt_ggml` 41.4 s vs 23.1 s; engram row 2.85 vs 0.58 s), so 129's
fused 32.07 s / wide 33.70 s / candidate 31.62 s could not be read against freeze 26.55 s.
This slice re-ports 129 onto the daily-line tip and measures freeze, matched base and base+129
in one window.

## Port (verbatim in substance, commit `be6f5b35`)

- `arch/deepseek41/deepseek41.cpp`: TP4 exact declares/issues the attention pair `ar_pcn_f`
  (`g.world == 4 && g.wire_exact`, same as world 3 / `ar_pcn6`); `tests/deepseek41_test.cpp`
  expected count 2→5 per rank.
- `kernelcommon/rad_ar_entry.h`, `libr4d/r4d_ar_mhc_pcn.hip`, `libr4d/r4d_ds41_elem_shapes.inc`,
  `libr4d/r4d_rows.cpp`: `ar_mhc_post_collapse_rmsnorm` 3/4/6-rank rows extended to `M <= 65535`
  (was 32); rows > 32 use the two-shot tail with a row-striding epilogue over ≤32 blocks; the
  one-shot wide path is kept behind `RADIANCE_AR_PCN_WIDE=1` for measurement; exact wire only.
- `kernelcommon/rad_gpu_ar_twoshot_Nrank_ti8.h`: added the missing `const int* weights` parameter
  on the 4-rank ti8 definition. On the 115 base the *declarations* (`libr4d/r4d.h`,
  `libhalo/halo.h`, `libr3d/r3dh.h`) also carried no `weights` (main-line 129's `r4d.h` did), so
  the same `const int* weights = nullptr` default parameter was added to all three declarations to
  keep the C-linkage symbol consistent. Inert: callers still pass 32 arguments, the body ignores
  `weights` (`(void)weights`).
- `gemm_nt_ggml_gated` + `rad_op_declared` guard: **not applicable on this base** —
  `gemm_nt_ggml_gated` does not exist anywhere in the `0752e275` tree (that main-line HIP row is
  absent), so no `arch/common/rad_block_moe_q.h` edit was made. (129's hunk did not apply here.)
- Prefill fusion default kept **off** (`kArPcnMaxRows = 32`) exactly as 129's final candidate.

Diffstat against `0752e275`: `arch/deepseek41/deepseek41.cpp` 8 +/− (4/4),
`kernelcommon/rad_ar_entry.h` +8/−4, `kernelcommon/rad_gpu_ar_twoshot_Nrank_ti8.h` +2/−1,
`libhalo/halo.h` 1/1, `libr3d/r3dh.h` 1/1, `libr4d/r4d.h` 1/1,
`libr4d/r4d_ar_mhc_pcn.hip` +5/−4, `libr4d/r4d_ds41_elem_shapes.inc` 1/1,
`libr4d/r4d_rows.cpp` +3/−3, `tests/deepseek41_test.cpp` +4/−4 (10 files, +30/−24).

## Gate and tests

- Clean base `0752e275`: Harbor `radiance-1214-hip` PASS digest `a3c6204fd8a342d0`
  (`/home/don/llms/research/harbor/.harbor/evidence/2026-12-30T13-48-02-470Z-radiance-1214-hip-a3c6204fd8a342d0.json`).
- Ported tree (`be6f5b35`): Harbor `radiance-1214-hip` PASS digest **`62ed8f668d4ff175`**
  (`/home/don/llms/research/harbor/.harbor/evidence/2026-12-30T14-03-20-253Z-radiance-1214-hip-62ed8f668d4ff175.json`);
  configure 0.5 s, build 387.0 s (124 targets after the `r4d.h` default-param touch).
- `ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$'`: **4/4 passed**
  (100 %, 3.16 s; `deepseek41_test` 0.11 s, `config_test` 0.12 s, `ref_test` 0.97 s,
  `arch_test` 3.05 s).
- Full-slice review (`review.ts --profile harbor-abl`, text-only `--agent review_direct.py` fallback because `hermes -z` looped): **verdict `merge`**, record
  `/home/don/llms/research/harbor/.harbor/reviews/2026-12-30T14-50-25-056Z-night-130-amd-ar-fusion-dailybase-1798642214876.json`
  (10.5 s, diff 30 567 bytes, not truncated; reasons: scope exact, test count 2→5, M<=65535 consistent across entry/shape/launch/descriptor, `weights` ignored/defaulted, gate+ctest+3-arm e2e backed by artifacts; B-quality gap disclosed).

## e2e window (`:8011`, daily config chunk 12288 + pool 80000 + CED)

One daily-down window `w130` (`08:16:06`–`08:49:14`), daily `:8010` down inside the wrapper and restored
by trap. Shared arm recipe: `a-b-130/arm-{freeze,base,cand}.yaml` (= daily-host copy at `:8011`,
`127.0.0.1`, chunk 12288 + span 2 + pool 80000, spec ON 5 tokens); spec-OFF arms `arm-off.yaml`
(`num-speculative-tokens: 0`, `draft-expert-placement` dropped). All arms booted resident
(`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`).

| arm | binary (sha256) | home / build |
|---|---|---|
| F freeze | `ds41-1214-v2140-ced-chunk12k-pool-20261229/radiance` `eebb369678e1eae9…` (27 467 944 B) | freeze `home/` |
| B base | `a-b-130/base/radiance` `7fa10d49df16a787…` (27 467 944 B) | `a-b-130/base/radiance_home` (build of `0752e275`) |
| C base+129 | `a-b-130/cand/radiance` `7fa10d49df16a787…` (same exe; plugins differ) | `a-b-130/cand/radiance_home` (`libr4d.so` `8a30faa7…`, `deepseek41.so` `f311f68b…`) |
| T fused tail (measurement only) | `a-b-130/fused/radiance` (temp `kArPcnMaxRows=65535`, not committed) | `a-b-130/fused/radiance_home` (`deepseek41.so` `484303c3…`) |
| W fused wide (measurement only) | same fused build, `RADIANCE_AR_PCN_WIDE=1` | same |
| CW C default + `RADIANCE_AR_PCN_WIDE=1` | C binary/home, env set (inert at M≤32) | same |

### Quality first (HE@164 + GSM@200 in parallel, spec-ON daily recipe)

| arm | HE@164 | GSM@200 | HE secs | GSM secs |
|---|---|---|---|---|
| F freeze | **160/164** | **196/200** | 239.0 | 414.7 |
| B base | 159/164* | 196/200* | — | — |
| C base+129 | **159/164** | **196/200** | 231.0 | 406.0 |

\* B quality was **not re-run in-window** to keep the 75-min cap; `0752e275` is the identical
source measured as 115's candidate in `a-b-115` (HE 159/164, GSM 196/200). B's own in-window
decode + smoke are measured (below), and its 130k numbers are matched-base in this window.

### Spec-OFF exactness (fixed prompts, `max_tokens: 16`, temp 0, `cached: 0`)

| arm | 22k prompt (19 213 tok) | 130k prompt (130 013 tok) | `req_sha256` 130k | `text_sha256` 22k/130k |
|---|---:|---:|---|---|
| F freeze | 3,573.3 ms | **26,326.4 ms** | `0abe58c8d915ea25…` | `ff4bad565851cbeb…` / `ff4bad565851cbeb…` |
| B base | 3,526.3 ms | **25,031.2 ms** | `0abe58c8d915ea25…` | `ff4bad565851cbeb…` / `ff4bad565851cbeb…` |
| C base+129 | 3,531.3 ms | **25,029.8 ms** | `0abe58c8d915ea25…` | `ff4bad565851cbeb…` / `ff4bad565851cbeb…` |
| Δ C vs F | +1.18 % | **+4.93 %** | | exact |
| Δ B vs F | +1.32 % | **+4.92 %** | | exact |

### Spec-OFF cold prompt, 3 timestamp-salted reps (`max_tokens: 16`, `cached: 0` each rep)

| arm | 22k reps (ms) | 22k median | 130k reps (ms) | 130k median | cold 130k hash |
|---|---|---:|---|---:|---|
| F freeze | 3522.7 / 3514.3 / 3508.0 | **3,514 ms** | 26525.6 / 26597.5 / 26637.8 | **26,598 ms** | `ff4bad565851cbeb…` |
| B base | 3472.5 / 3475.2 / 3467.9 | **3,472 ms** | 25239.6 / 25283.0 / 25317.6 | **25,283 ms** | `ff4bad565851cbeb…` |
| C base+129 | 3476.2 / 3470.8 / 3460.5 | **3,471 ms** | 25218.8 / 25273.6 / 25300.9 | **25,274 ms** | `ff4bad565851cbeb…` |
| Δ B vs F (median) | | **+1.19 %** | | **+4.94 %** | identical |
| Δ C vs F (median) | | **+1.24 %** | | **+4.98 %** | identical |
| Δ C vs B (median) | | **+0.05 %** | | **+0.04 %** | identical |

All fixed and cold 130k outputs `text_sha256 ff4bad565851cbeb…`, req `0abe58c8d915ea25…` (fixed),
`cached: 0` all reps (F/B/C cached lists: F [0, 0, 0, 0, 0, 0], B [0, 0, 0, 0, 0, 0], C [0, 0, 0, 0, 0, 0]).

### Fusion-on extra arms (130k fixed, spec-OFF, `max_tokens: 16`, temp 0)

| arm | build / env | 130k fixed | Δ vs B | Δ vs C | `cached` | `text_sha256` |
|---|---|---:|---:|---:|---:|---|
| T fused tail | temp `kArPcnMaxRows=65535` (not committed) | **25,840.5 ms** | -3.23 % | -3.24 % | 0 | `ff4bad565851cbeb…` |
| W fused wide | T + `RADIANCE_AR_PCN_WIDE=1` | **27,625.9 ms** | -10.37 % | -10.37 % | 0 | `ff4bad565851cbeb…` |
| CW C default + wide env | committed candidate + `RADIANCE_AR_PCN_WIDE=1` | **25,425.5 ms** | -1.58 % | -1.58 % | 0 | `ff4bad565851cbeb…` |

CW env is inert at the committed `kArPcnMaxRows=32`: `RADIANCE_AR_PCN_WIDE` only changes `mhc_tail_nbt`
for rows > 32, so its single-fixed 25 425.5 ms vs C 25 029.8 ms is one-session noise (C's cold median
25 273.6 ms was stable across three reps).

### Decode (spec-ON daily recipe, 48-token greedy ×3; req `8817ea7fc7a23b2d…`)

| arm | reps (tok/s) | median | `text_sha256` |
|---|---|---:|---|
| F freeze | 55.071 / 60.355 / 60.446 | **60.355 tok/s** | `49e6c383312d238d…` |
| B base | 53.806 / 60.453 / 61.326 | **60.453 tok/s** | `49e6c383312d238d…` |
| C base+129 | 55.652 / 60.621 / 61.279 | **60.621 tok/s** | `49e6c383312d238d…` |

Smoke `answer_check.py`: F/B/C all `q1 OK / q2 391`, `pass: true`. F HE 160/164 (vs 115's 159/164)
and GSM 196/200 are identical-quality within single-run noise.

### Verdict

**PARK.** Acceptance ≥5 % at 130k spec-OFF over **both** freeze and matched base:
C vs F **+4.98 %**, C vs B **+0.04 %** (cold medians; fixed C vs F
+4.93 %, C vs B +0.01 %).
Matched-base delta of the 129 fusion port itself: default C (fusion off) +0.01 %;
fused tail T -3.23 %; fused wide W -10.37 %.
Matched base is faster than freeze by +4.94 % on cold median.
Daily untouched (freeze stays `ds41-1214-v2140-ced-chunk12k-pool-20261229`).

## Daily state after window

:8010 restored by trap (`RESTORE_RC=0`), model resident, `serve-watchdog.timer` active/enabled,
smoke PASS: see `a-b-130/verdict.txt` and `a-b-130/restore.log`. Mac `:8000` untouched (read-only
health 200).

## Artifacts

`/home/don/llms/models/research/radiance/a-b-130/` — `run_all130.sh`, `boot130.sh`, `probe130k.py`,
`probe_off.py`, `decode.py`, `arm-*.yaml`, `window.log`, `base/`, `cand/`, `fused/`,
`{F,B,C}-off.json`, `{F,B,C}-decode.json`, `{F,B,C}/{he,gsm}/summary.json`, `verdict.txt`,
`review.json`, `review_direct.py`.

## Files touched

- `arch/deepseek41/deepseek41.cpp`, `kernelcommon/rad_ar_entry.h`,
  `kernelcommon/rad_gpu_ar_twoshot_Nrank_ti8.h`, `libr4d/r4d_ar_mhc_pcn.hip`,
  `libr4d/r4d_ds41_elem_shapes.inc`, `libr4d/r4d_rows.cpp`, `libr4d/r4d.h`, `libhalo/halo.h`,
  `libr3d/r3dh.h`, `tests/deepseek41_test.cpp`
- `tasks/130-amd-ar-fusion-dailybase.md` (Result appended)
- `docs/reports/130-amd-ar-fusion-dailybase.md`
- `MEMORY.md` (one appended line)
