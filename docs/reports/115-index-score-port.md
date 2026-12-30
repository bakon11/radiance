# 115 — Port the index_score candidate 4ab950b6 + gate + 130k e2e A/B (Phase 3b)

**Status:** complete — candidate `4ab950b6` applied verbatim to `libr4d/r4d_ds41_sparse.hip`
(+9/−3), `radiance-1214-hip` build gate passed (digest `aa028ae6f4195cdc`), host `ref_test` /
`deepseek41_test` / `arch_test` 16/16 passed from the gated build, review verdict `merge` from
`workflow/src/review.ts`. Phase 3b e2e A/B at `:8011` vs the current freeze
`ds41-1214-v2140-ced-chunk12k-pool-20261229` (`eebb369678e1eae9…`): quality identical
(HE 159/164, GSM 196/200), 130k spec-OFF **−4.78 %** (fixed prompt) / **−4.88 %** (3-rep cold
median) — below the ≥5 % bar; 22k −1.1 %; 48-token decode +0.67 % (noise); hashes exact.
**Verdict: PARK** — kernel KEEP stands, daily untouched (no 116 promote). Daily `:8010` restored
(`RESTORE_RC=0`, 31 s), resident model answering, `serve-watchdog.timer` active/enabled.

**Branch:** `night/115-index-score-port` · **Base:** `night/114-index-score-campaign` (`d90f9697`)
· **Date:** 2026-12-29 · **Size:** M.

## Kickoff brief

Task as understood: port the 114 KernelForge KEEP candidate `4ab950b6` verbatim onto
`night/115-index-score-port` from base `night/114-index-score-campaign`; build + gate
`radiance-1214-hip` + host ctest; run `workflow/src/review.ts` on the slice; then Phase 3b e2e A/B
at `:8011` inside the daily-down wrapper against the current daily freeze (A = freeze binary,
C = 115 build): quality HE@164 + GSM@200 first, then 130k spec-OFF cold prompt (expected baseline
26.3 s), 22k spec-OFF, 48-token decode ×3, exactness hashes `ff4bad565851cbeb…` / req hashes.
Acceptance: 130k e2e ≥5 % → candidate for promote (116 gauntlet); else PARK (kernel KEEP stands,
daily untouched, table + PARK verdict in the report).

## Campaign outcome (114, already recorded)

114 KEEP on study `forge-index-score`: `mean_case_speedup` **1.277166×** (raw mean 2.8077 →
**2.2032 ms**; `r1_noblock` 2.931 ms / `r2_noblock` 1.469 ms), SNR **87.20 dB**, allclose True.
e2e estimate was ~3.7 pp (21.7 % no-block reduction × 17.16 pp) — below the 5 % bar; break-even
≥27.7 % ≈ 1.38×. **Kernel KEEP → 115 = port + gate + 130k A/B.**

## Provenance and blobs

- **Candidate commit:** `4ab950b6dfd83bf24f932e29057f7e8e4c5312b6` on study branch
  `forge-index-score` (parent `bf6ed2120037805fc9044561bb944ecbae139aba`), one-file diff.
- **Candidate parent blob:** `0ca6df573dd45621a53f92be10c827708f7e98ea` (`libr4d/r4d_ds41_sparse.hip`)
  — identical to base `night/114-index-score-campaign`'s blob and the worktree HEAD blob, so the
  verbatim `git apply` was clean.
- **Applied file blob:** `3037f196e27fb55109f459e3f0321a0973542912` (candidate-only blob).
- **Patch command:**
  `git -C /home/don/llms/research/hyperloom-study/radiance-clean show --format= 4ab950b6 -- libr4d/r4d_ds41_sparse.hip | git apply`

## Applied diff (exact, port commit `01ad3c5b`)

```diff
diff --git a/libr4d/r4d_ds41_sparse.hip b/libr4d/r4d_ds41_sparse.hip
index 0ca6df57..3037f196 100644
--- a/libr4d/r4d_ds41_sparse.hip
+++ b/libr4d/r4d_ds41_sparse.hip
@@ -52,10 +52,16 @@ constexpr float kDsInf = __builtin_huge_valf();
 /* rad_f32_to_bf16 (abi/rad_plugin.h): NaN quieted, everything else to nearest even. */
 __device__ __forceinline__ uint32_t ds_bf16_bits(float f) {
     const uint32_t u = __float_as_uint(f);
-    if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x0040u) & 0xffffu;
-    return ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu;
+    const uint32_t q = ((u >> 16) | 0x0040u) & 0xffffu;
+    const uint32_t r = ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu;
+    return (u & 0x7fffffffu) > 0x7f800000u ? q : r;
+}
+__device__ __forceinline__ float ds_round_bf16(float f) {
+    const uint32_t u = __float_as_uint(f);
+    const uint32_t q = (u & 0xffff0000u) | 0x00400000u;
+    const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
+    return __uint_as_float((u & 0x7fffffffu) > 0x7f800000u ? q : r);
 }
-__device__ __forceinline__ float ds_round_bf16(float f) { return __uint_as_float(ds_bf16_bits(f) << 16); }
 __device__ __forceinline__ float ds_bf(uint32_t h) { return __uint_as_float((h & 0xffffu) << 16); }
```

Diffstat against base: `libr4d/r4d_ds41_sparse.hip | 12 +++++++++---` (one file, 9 insertions,
3 deletions). The task file (`tasks/115-index-score-port.md`), this report and the `MEMORY.md`
line are deliverable records, not code.

## What changed / static inspection

- `ds_bf16_bits` becomes **branchless**: both arms (NaN-quiet `q`, RNE `r`) are computed and the
  ternary selects — same bits as the old `if`/return pair (NaN quieting `((u >> 16) | 0x0040) &
  0xffff`, RNE `((u + 0x7fff + ((u >> 16) & 1)) >> 16) & 0xffff`).
- `ds_round_bf16` now computes the high half **directly** instead of `ds_bf16_bits(f) << 16`: NaN
  path `(u & 0xffff0000) | 0x00400000`, RNE path `(u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000`.
  Both produce exactly the old `ds_bf16_bits(f) << 16` bits (the old shift discarded the low
  half; the new masks it; the rounding carries at bit 16 identically). `ds_bf` and all callers
  (index_score WMMA + exact, index_candidates, index_topk, attn_sparse_sink) are unchanged —
  every shape benefits, generic fallback and the block-8 keep-skip path are intact, no launch
  guard or ABI touched.

## Gate and tests

Build (worktree `build/`, gfx1201 Release; pre-warm then Harbor gate):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j8
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/models/research/radiance-r25m/.worktrees/night/115-index-score-port --json
```

Gate result (`rc=0`, evidence
`/home/don/llms/research/harbor/.harbor/evidence/2026-12-29T12-51-01-867Z-radiance-1214-hip-aa028ae6f4195cdc.json`):

```json
{ "verdict": "pass", "status": "passed", "recipe": "radiance-1214-hip",
  "digest": "aa028ae6f4195cdc", "ms": 1005, "steps": [
    { "id": "configure", "exit": 0, "status": "passed" },
    { "id": "build", "exit": 0, "status": "passed" } ] }
```

**Gate digest: `aa028ae6f4195cdc` — passed.** Build products present: `build/bin/radiance`,
`build/radiance_home/architectures/deepseek41.so`, `build/radiance_home/kernels/libr4d.so`.

Host ctest from the gated build (`ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test'
--output-on-failure`, `rc=0`, 9.1 s): **16/16 passed** — `ref_test`, `deepseek41_test`,
`arch_test`, `bailing_hybrid_arch_test`, `breeze_arch_test`, `fishomni_arch_test`,
`flashvsr_arch_test`, `flint_arch_test`, `kandinskyimagesr_arch_test`, `laguna_arch_test`,
`mossimage_arch_test`, `qwen3vl_arch_test`, `spark25_arch_test`, `voxcpm2_arch_test`,
`wan_arch_test`, `zimage_arch_test`.

## Review

`bun workflow/src/review.ts --repo <worktree> --head night/115-index-score-port --base
night/114-index-score-campaign --slice tasks/115-index-score-port.md --profile harbor-abl --json`
on the full slice diff → **verdict `merge`**, record
`/home/don/llms/research/harbor/.harbor/reviews/2026-12-29T13-42-01-750Z-night-115-index-score-port-1798551704169.json`
(17.6 s, 21 643-byte diff, not truncated). Reasons: scope is the verbatim one-file port plus the
required report/Result/MEMORY deliverables; gate digest + host tests 16/16 + a real e2e A/B are
present and checked; the two rewritten helpers are bit-for-bit equivalent (RNE/NaN) and the
exactness hashes agree on both arms; no security surface; the report discloses the profile
workaround and states the PARK verdict plainly. A first run on the port-only commit (before the
report/Result/MEMORY existed) returned `reject` for missing deliverables (scope) — kept as
`a-b-115/review.pre-reject.json`; the full-slice re-run above is the recorded verdict.

The `harbor-abl` profile's default endpoint (Refuseless) was out of credits and the `harbor-glm`
profile's Nous plan was unavailable, so for this review the profile's `model:` block was pointed
at the same remote abliterated-router endpoint used by 114 (`192.168.1.215:4000`,
`deepseek-v4.1-flash`; config backup `config.yaml.bak-20261229-115`). The first `hermes -z`
review run on the profile looped in tool-call exploration (20+ turns) instead of answering; the
recorded verdict was obtained via the same `review.ts` with a text-only `--agent` call to that
router (`HARBOR_REVIEW_PROMPT`, no checkout, per the rubric's read-as-text intent).

## Phase 3b e2e A/B (daily-down window, `:8011`)

One daily-down window `w115` (`06:56:44`–`07:20:36`), daily `:8010` down inside the wrapper and
restored by trap. Arms:

| arm | binary (sha256) | home | config (`daily-host.yaml` copy, `:8011`, `127.0.0.1`) |
|---|---|---|---|
| A (freeze) | `ds41-1214-v2140-ced-chunk12k-pool-20261229/radiance` `eebb369678e1eae9…` (27 467 944 B) | freeze `home/` | daily recipe: chunk 12288 + span 2 + pool 80000, spec ON (5 tokens, `draft-expert-placement: host`) |
| C (115) | `a-b-115/cand/radiance` `1bb49029e50166f0…` (27 463 848 B) | `a-b-115/cand/radiance_home` (full 415 MiB copy) | identical |

Spec-OFF arms: same config with `num-speculative-tokens: 0` and `draft-expert-placement` dropped
(boot fails with it when spec is off). Both booted resident (health `{"status":"ok","models":
{"DeepSeek-V4.1-Flash":"resident"}}` before and after every probe); chunk geometry in both spec-OFF
logs: `quantum 16 … checkpoint interval 12288, max_tok 12288 -> prefill chunks of at most 12288`,
`--prefill-span 2 does nothing` at 12288; both quality arms: activation arena 5.80 GiB (5.78 on
ranks 1–3), elastic 20.20 GiB, weights pool 21515→21533 MiB, host pool 80000 (+1722 drafter),
no `E`/`ERROR`/OOM lines.

### Quality first (HE@164 + GSM@200, in parallel, spec-ON daily recipe)

| arm | HE@164 | GSM@200 | HE seconds | GSM seconds |
|---|---|---|---|---|
| A freeze | **159/164** | **196/200** | 232.7 | 408.4 |
| C (115) | **159/164** | **196/200** | 232.8 | 408.2 |

Δ = 0 up / 0 down; quality held identical within single-run noise.

### Spec-OFF exactness (fixed prompts, `max_tokens: 16`, temp 0, `cached: 0`)

| arm | 22k prompt (19 213 tok) | 130k prompt (130 013 tok) | `req_sha256` 22k | `req_sha256` 130k | `text_sha256` 22k/130k |
|---|---:|---:|---|---|---|
| A freeze | 3 574.3 ms | **26 338.0 ms** | `df50bee4064659e3…` | `0abe58c8d915ea25…` | `ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6` |
| C (115) | 3 534.3 ms | **25 078.9 ms** | identical | identical | identical |
| Δ C vs A | **1.12 %** | **4.78 %** | | | exact |

### Spec-OFF cold prompt, 3 timestamp-salted reps (`max_tokens: 16`, `cached: 0` each rep)

| arm | 22k reps (ms) | 22k median | 130k reps (ms) | 130k median | cold output hash |
|---|---|---:|---|---:|---|
| A freeze | 3525.7 / 3513.6 / 3510.8 | **3 513.6 ms** | 26539.3 / 26602.9 / 26634.8 | **26 602.9 ms** | `ff4bad565851cbeb…` (all 6) |
| C (115) | 3475.1 / 3482.9 / 3471.7 | **3 475.1 ms** | 25273.8 / 25305.4 / 25406.4 | **25 305.4 ms** | `ff4bad565851cbeb…` (all 6) |
| Δ C vs A (median) | | **1.10 %** | | **4.88 %** | identical |

Cold prompt token counts 19 220 / 130 021 (the per-rep timestamp salt adds 7–8 tokens); all reps
`cached: 0`. The fixed A baseline 26 338.0 ms matches the task's 26.3 s baseline (and 111 B1
26 312.7 ms).

### Decode (spec-ON daily recipe, 48-token greedy ×3, `decode.py`; req `8817ea7f…`)

| arm | reps (tok/s) | median | `text_sha256` |
|---|---|---:|---|
| A freeze | 54.851 / 60.068 / 60.560 | **60.068 tok/s** | `49e6c383312d238d140f4fec0a48a763b161e595368dd34479cb666b0245ce3f` |
| C (115) | 55.421 / 60.469 / 60.906 | **60.469 tok/s** | `49e6c383312d238d140f4fec0a48a763b161e595368dd34479cb666b0245ce3f` |
| Δ C vs A | | **+0.67 %** (C faster; within noise, no regression) | identical |

Smoke (`answer_check.py`): both arms `q1 OK / q2 391`, `pass: true`. No determinism change:
every fixed and cold output hash is `ff4bad565851cbeb…`, decode hash `49e6c383…` on both arms.

### Verdict

**PARK.** Measured 130k spec-OFF e2e gain is **4.78 %** (single fixed prompt) / **4.88 %** (3-rep
cold median) — 0.12–0.22 pp below the ≥5 % daily KEEP bar; 22k gain 1.1 %; decode neutral (+0.67 %
noise, no regression); quality identical; all hashes exact. The kernel-level KEEP (1.277166×,
SNR 87.20 dB) stands as a kernel result; the ~19.8 % index_score share at 130k does not clear the
5 % wall in production (measured ~4.8 %, a little above the 3.7 pp estimate because the same
`ds_bf16_bits`/`ds_round_bf16` helpers are also used by the neighbouring sparse ops). **Daily
untouched** (freeze stays `ds41-1214-v2140-ced-chunk12k-pool-20261229`), no 116 promote.

## Daily state (after window)

`RESTORE_RC=0`; `:8010` up in 31 s (host freeze `ds41-1214-v2140-ced-chunk12k-pool-20261229`,
`READY`); `/health` `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`; pid `2954415`,
exe `…/ds41-1214-v2140-ced-chunk12k-pool-20261229/radiance`; `serve-watchdog.timer`
active/enabled; smokes PASS.

## Artifacts

`/home/don/llms/models/research/radiance/a-b-115/` — `run_all115.sh`, `probe_off.py`,
`decode.py`, `arm-{A,C}[-exact].yaml`, `window.log`, `arm-{qA,qC,eA,eC}.log`,
`{A,C}-off.json`, `{A,C}-decode.json`, `{A,C}/{he,gsm}/summary.json`,
`{A,C}-{health-quality,health-quality-after,health-off,health-off-after,smoke,arena,off-arena,err,off-err}.txt`,
`verdict.txt`, `cand/{radiance,radiance_home}`, `review.json`.

## Files touched

- `libr4d/r4d_ds41_sparse.hip`
- `tasks/115-index-score-port.md` (Result added)
- `docs/reports/115-index-score-port.md`
- `MEMORY.md` (one appended line)
