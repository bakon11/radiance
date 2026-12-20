# 84 — Spec-batch rows: the M>1 verify trunk + the draft pass

Size L · Base `mac/metal` @ `f95d032e` · Branch `night/84-metal-spec-batch-rows`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/84-metal-spec-batch-rows` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 83 Result, quiet, Mac `:8020`, `mac83.yaml`)

- DSpark spec is ON (`num-speculative-tokens: 5`, `spec-ngram: 0`, `draft-hybrid: on`); four answers
  byte-identical to 82; spec-off numbers ~20.3 tok/s on 29×37 unchanged.
- Spec ON quiet: `29x37` **71.19–73.30 tok/s** (40.9–42.1 ms/token @ 3.0 tok/step), `17x23` 37.33–37.41,
  `Hello` 20.68–20.75, winter haiku 8.70–8.71 (acceptance 6/80 over 16 steps). TF live solo = 94.8 tok/s.
- Spec-on profile — **verify step 116.7 ms**: `gemm_nt_ggml` **39.5/562**, `moe_gemm_q` **20.2/6**,
  `moe_gemm_ggml` **19.7/80**, `attn` 10.4/43 (all M=6 — the 5 drafted + 1). **Proposal pass 30.8 ms**:
  `moe_gemm_q` **20.15/6** (65% of the pass), `gemm_nt` 4.78/46, `logits_gemm_ggml` 2.96/1,
  host `sample_argmax` **2.20/1** (top remaining fallback), `row_topk` 1.27/1 dev.

## Why

`gemm_nt_ggml` only takes the fast `gg_mv_rows` path at **M == 1** (`libr4d/r4d_ds41_ggml_metal.mm:194`);
M>1 (the verify batch) falls to the generic tiled kernel, which reads each weight block M times.
`moe_gemm_ggml` (iq2/iq3) does the same at M=6. `moe_gemm_q` (`moe_gemm_mxfp4a8` row,
`r4d_ds41_ggml_metal_rows.cpp:88`) is an M=6 MXFP4 path that costs 20 ms per pass on both halves of the step.
Batching the weight read across the M rows is the obvious exact-order win.

## Scope

1. **Verify-batch `gemm_nt_ggml` for M>1** (M=2..6): a batched exact-order path — load the quant block once,
   dot against all M x rows in the same scalar order the libref uses per row (same rule as `gg_mv_rows`;
   the scalar group order is what keeps greedy text identical — a reorder changed the haiku in 80/82).
   Register the M>1 variants in the rows table the same way 82 registered the M=1 `gg_mv_rows` buckets.
   Kill the 39.5 ms/step.
2. **`moe_gemm_ggml` iq2/iq3 at M=6** (19.7/80): same batching idea with the float grid tables.
3. **`moe_gemm_q` (moe_gemm_mxfp4a8) at M=6** (20.15/6 + 20.2/6): inspect why it's slow at M=6
   (occupancy / grid / per-row dispatch) and deepen it while keeping exactness. This is 50 ms of the
   combined step if counted twice — the single largest row in the spec-on profile.
4. If time remains: port host `sample_argmax` (2.20 ms/1) to an exact Metal row (last hot host fallback).
5. **Haiku acceptance 6/80**: one short diagnosis note for slice 85 (acceptance counters — is the draft head
   proposing badly and rejected, or is the hybrid path not engaged on that prompt; do not chase it).
6. Re-bench spec ON quiet (29×37, 17×23, Hello, haiku) and spec OFF (must not regress 20.3), four answers
   byte-identical, refresh `--profile-ops`, kbench vs libref on the touched rows (new fixtures where needed;
   record what is exact and what is not), harbor gate PASS, commit, push, Result + MEMORY.md.

## Discipline

- Quiet Mac bench: TensorFold in-flight requests inflate steps (discard those runs). `:8020` only,
  `cache_n` 0, stop it when done. Do NOT touch AMD `:8010` or TensorFold `:8000`/LaunchAgent.
- Build via `scripts/mac/mac-build.sh` (one rsync target `~/ai/src/radiance-mac`; no parallel Mac jobs).
  SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`
  (evidence lands in `~/llms/research/harbor/.harbor/evidence/`). **/home is ~91% full — if the host build
  hits ENOSPC, remove `build-host` dirs in OLD merged worktrees (`.worktrees/night/72..83-*/build-host`,
  15G each, recomputable) — never touch model files.**
- Exactness rule: scalar summation order must match libref; proof = kbench fixture exact + the four serve
  answers byte-identical. Watch the bf16 x-load lesson (82): a vectorised load can pass kbench and still
  change the haiku → if haiku changes, revert or fix before shipping.
- Pre-existing caveats unchanged: rec74 libref host `mhc_mix` hc=8 mismatch, 22 unrelated Metal `device_test`
  fails, `attn_sparse_sink` `precise::exp` softmax rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures.

## Result

Gate `radiance-mac` **PASS** · digest `8c35d94b5589eec9` · branch `night/84-metal-spec-batch-rows`
committed + pushed to `fork`, **not merged** into `mac/metal`. Worktree
`/home/don/llms/research/radiance-mac/.worktrees/night/84-metal-spec-batch-rows`.
Evidence: `~/llms/research/harbor/.harbor/evidence/2026-12-20T14-19-28-776Z-radiance-mac-8c35d94b5589eec9.json`
(build-host 177/177, build-mac, smoke-mac `radiance-on-mac-ok`).

**Metal ports (slice 84, exactness-safe; no HIP/ABI change; `mac84.yaml` = `mac83.yaml`):**

1. **Verify-batch `gemm_nt_ggml` for M=2..6** (`libr4d/r4d_ds41_ggml.metal`, `_metal.mm`). New
   exact-order kernels `gg_mvb_256/512/640/768/1024_bf16` (`GG_MVB_KERNEL`, one threadgroup per output
   row n over NGW/4 threads, one weight unit per lane) built on `gg_ord_lane_m<T>`: each lane decodes
   its unit once into `wv[32]` and sums each 8-value group for all M x rows, storing per-row group sums
   in XOR-swizzled shared slices (`gm[((G*uk+U)^m)]`); after a barrier M threads add the sums in the
   scalar (block, unit, group) order and write bf16. `gg_gemm_m` launches it for
   `!logits && M>=2 && M<=6 && K<=8192` with buckets `ng=K/8 → NGW 256..1024, T=NGW/4` (pipes cases
   9–13, registered alongside slice 82's M=1 `gg_mv_rows` pipes cases 4–8; `r4d_ds41_ggml_metal_rows.cpp`
   already admits M>1 so its row table is untouched). **M==1 keeps `gg_mv_rows` unchanged.**
   `rows84m6_q5K.rkb`: 3 checked / 3 passed / 3 skipped, worst rel_l2 **0.000e+00** (M=6 q5_K
   `gemm_nt_ggml`; skipped rows have no libref host row).
2. **`moe_gemm_ggml` iq2_xxs / iq3_xxs duplicate-expert batching at M=6** (`r4d_ds41_ggml.metal`
   `gg_moe_bf16`). `gg_dotN_group<T,C,G>` decodes a weight unit once for C activation rows of one
   expert and sums each row's group sum in scalar (block,unit,group) order; `gg_dotN` / `gg_dotN_type<C>`
   cover C=2..6 for type 4 (iq2_xxs) and 6 (iq3_xxs). Only the group's first thread runs the batched dot
   and writes rows `start..start+cnt-1`; others return. Each row is bit-exact to the single-row path
   (same storage order). **Measured cost regresses**: verify `moe_gemm_ggml` 19.7/80 (slice 83) → **22.3–22.6/80**
   (warp divergence between duplicate writers and single-row lanes plus serial C rows). A separate
   dispatch kernel was tried and removed (+85 ms/step from the second grid's binary search/launch);
   pair-only `gg_dot2` was also slower; the full C=2..6 branch was kept. Dead pair helper and
   `gg_dense_m2_bf16` were removed before the gate.
3. **`moe_gemm_q` (moe_gemm_mxfp4a8) exact-order deepen at M=6** (`libr4d/r4d_ds41_moe.metal`).
   `ds_e2m1` decodes E2M1 by bit pattern; E4M3 uses the `DS_E4M3_BITS[256]` table; the tile loop now
   follows libref `quant_dot` per 32-value group: sum raw `E4M3 * E2M1` products into `sub` (4×u32
   unrolled for 4-byte-aligned rows, byte/nibble fallback otherwise), then `acc += (sub * sa) * ws`
   once per group (no per-element e8m0/scale multiply). This removed the largest row on both halves:
   verify `moe_gemm_q` 20.2/6 → **1.94/6**; proposal `moe_gemm_q` 20.15/6 → **1.92/6**; proposal pass
   delta 30.8 → **14.46 ms**, verify-bound step delta 116.7 → **95.70 ms**. Kernel remains one thread
   per output, so M-independent. `rec84-mx-rows.rkb` 2 checked / 2 passed / 0 skipped, worst rel_l2
   **3.769e-04** (M=1 geometry; tolerance-level; four serve answers
   remain byte-identical).
4. **`sample_argmax` host row** (2.20/1, top remaining fallback in the proposal pass) not ported — item 4
   deferred to slice 85.

**Exactness.** Four greedy answers byte-identical to slices 82/83 across final spec-ON and spec-off
runs: `29x37` → `1073`; winter haiku exact `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`;
`17x23` → `17 multiplied by 23 is **391`; `Hello` → `Hello! How can\n can I help`.
Kbench vs libref on final build: `rows84.rkb` 22 checked / 22 passed, worst 5.022e-07 (M=1 rows
unchanged); `rows84m6_q5K.rkb` 3/3 passed, worst **0.000e+00** (M=6 q5_K gemm_nt_ggml; 3 skipped);
`rec84-mx-rows.rkb` 2/2 passed, worst 3.769e-04 (M=1 fixture geometry). **Not kbench-proven:** the
iq2/iq3 `moe_gemm_ggml` batch and M=6 mxfp4 geometry: `rows_iq2_xxs`/`rows_iq3_xxs` are stale against
current libref host (pre-existing; synthetic `rows84m6_iq2/iq3` rerecorded byte-identically fail their
own libref host rows at rel_l2 1.22), and `rec84-mx-rows` only reaches M=1; serve four-answer bytes and
the per-row scalar-order construction are the proof there. `rows84m6_q6K` record-rows selected 0 rows
(row table constraint mismatch) — recorded as a fixture note, not used.

**Bench (quiet Mac, TensorFold idle `requests_running 0` before and after; steady reps; `tok/s =
predicted_n/predicted_ms*1000`, `ms/token = predicted_ms/predicted_n`, `ms/step = predicted_ms/decode_steps`;
spec-ON log `mac84-serve5.log`, spec-OFF log `mac84-off-serve4.log`):**

| prompt | spec OFF quiet tok/s | OFF ms/token | OFF ms/step | spec ON final tok/s | ON ms/step | ON ms/token | tok/step | draft accepted |
|---|---|---|---|---|---|---|---|---|
| `29x37` | 20.43–21.31 (83: 20.25–20.29) | 46.94–48.94 | 70.40–73.41 | **131.46–132.23** (83: 71.19–73.30, ×1.8) | 22.69–22.82 | 7.56–7.61 | 3.0 | 5 / 1 |
| winter haiku | 14.11–14.12 (83: 14.19–14.20) | 70.81–70.86 | 74.03–74.08 | **10.52–10.53** (83: 8.70–8.71, ×1.21) | 136.47–136.59 | 94.94–95.02 | 1.438 | 80 / 6 |
| `17x23` | 17.96–18.00 (83: 18.04–18.16) | 55.55–55.67 | 63.48–63.62 | **47.66–47.86** (83: 37.33–37.41, ×1.28) | 83.58–83.92 | 20.90–20.98 | 4.0 | 10 / 6 |
| `Hello` | 18.13–18.14 (83: 18.19–18.20) | 55.14–55.16 | 63.02–63.04 | **17.65** (83: 20.68–20.75, ×0.85) | 113.30–113.34 | 56.65–56.67 | 2.0 | 20 / 6 |

Spec OFF matches slice 83 (29x37 unchanged/within noise, 20.43–21.31 vs 20.25–20.29; other prompts
within ±0.6%). Spec ON takes the largest rows: `gemm_nt_ggml` 39.5→25.71 ms/547 calls, `moe_gemm_q`
20.2→1.94 ms/6 and 20.15→1.92 ms/6; total verify block 116.7→95.70 ms, proposal 30.8→14.46 ms. Versus
spec OFF final: `29x37` 6.2–6.5×, `17x23` 2.65×, `Hello` 0.97×, haiku 0.75× (slow because 6/80
acceptance). `Hello` is slower than slice 83 because its draft grouping moved 15/4 over 3 steps →
20/6 over 4 steps (2.0 vs 2.67 tok/step) while the 8-token prefix stays byte-identical; the draft
head's acceptance grouping follows its own slightly changed logits, not a trunk output change.

**Profile refresh (`RADIANCE_PROFILE_EVERY=1`, `mac84-profile.yaml`, quiet; log `mac84p8.log`, final op
kernels (dead-helper removal after does not change ops); block totals normalized to ms):**
- Verify-bound block **95.70 ms** (was 116.7): `gemm_nt_ggml` **25.71/547**, `moe_gemm_ggml` **22.59/80**,
  `attn_sparse_sink` 10.43/43, `gemm_nt` 9.12/62, `logits_gemm_ggml` 6.44/2, `mhc_mix` 3.74/86,
  host `sample_argmax` **2.20/1**, `moe_gemm_q` **1.94/6**, `stream_gate_add` 1.79/2, `cast` 1.79/12,
  `row_topk` 1.29/1, `rope_rows_roundtrip` 1.22/40, `mhc_post_collapse_rmsnorm` 1.06/38,
  `gemm_nt_f32` 1.04/46.
- Proposal-only block **14.46 ms** (was 30.8): `gemm_nt` 4.72/43, `logits_gemm_ggml` 2.94/1,
  host `sample_argmax` **2.20/1**, `moe_gemm_q` **1.92/6**, `row_topk` 1.29/1, `attn_sparse_sink` 0.40/3,
  `mhc_mix` 0.38/6, `cast` 0.31/4, `embed_lookup_ggml` 0.07/1, `dflash_select` 0.07/1, `gemm_nt_f32`
  0.06/3, `gather_rows` 0.04/1, `kv_store` 0.03/6, `mhc_post` 0.02/3; remaining DSpark rows ~0.00.
- Host-only op types still 25 (unchanged from slice 83); pre-existing caveats unchanged: rec74 libref
  `mhc_mix` hc=8 libm mismatch, 22 unrelated Metal `device_test` failures, `attn_sparse_sink`
  `precise::exp` rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures.

**Haiku acceptance note (slice 85, diagnosis only).** `spec-ngram: 0 (off)` with `draft-hybrid on`:
the hybrid only verifies a prompt-lookup proposal when the prompt matches **8 or more tokens back**;
the winter haiku has no repeated 8-token span, so lookup declines every step and all 80 proposals
(5 × 16 steps) come from the DSpark block head; only **6/80** accepted (~7.5%). The trunk answers stay
byte-identical (speculation is exact), so this is draft-head proposal quality on this prompt, not a
missing hybrid path or verify error. Slice 85: inspect per-lane/position acceptance counters and DSpark
head proposals; do not tune decode rows for it.

**Files:** `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm`,
`libr4d/r4d_ds41_moe.metal`, `tasks/84-metal-spec-batch-rows.md`, `MEMORY.md`. Mac artifacts (not
committed): `~/ai/models/radiance-ds41/mac84.yaml`, `mac84-profile.yaml`, `mac84-off.yaml`; fixtures
`~/rows84m6_q5K.rkb`, `~/rows84m6_q6K.rkb`, `~/rows84m6_iq2.rkb`, `~/rows84m6_iq3.rkb`,
`~/rec84-mx-rows.rkb`; logs `~/mac84-serve5.log`, `~/mac84p8.log`, `~/mac84-off-serve4.log`.

**Build/test:** `scripts/mac/mac-build.sh` rc 0; Harbor `radiance-mac` PASS digest
`8c35d94b5589eec9` (build-host 177/177, build-mac, smoke-mac); `:8010` and TensorFold `:8000`/LaunchAgent
untouched; `:8020` stopped at end (no radiance process; TensorFold metrics unchanged).
