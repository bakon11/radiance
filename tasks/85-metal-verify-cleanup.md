# 85 — Verify-block cleanup: revert the MoE batch, deepen the last big spec-on rows, port sample_argmax

Size L · Base `mac/metal` @ `27479ace` · Branch `night/85-metal-verify-cleanup`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/85-metal-verify-cleanup` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 84 Result, quiet, Mac `:8020`, `mac84.yaml`)

- Spec ON quiet: `29x37` **131.46–132.23 tok/s** (22.7 ms/step, 3.0 tok/step; beats TF 94.8),
  `17x23` 47.66–47.86, haiku 10.52–10.53, `Hello` 17.65. Spec OFF unchanged (29×37 20.43–21.31).
  Four answers byte-identical; `mac/metal` @ `27479ace`, gate `8c35d94b5589eec9` PASS.
- **Verify-bound block 95.70 ms:** `gemm_nt_ggml` 25.71/547, **`moe_gemm_ggml` 22.59/80** (slice 84 batch
  branch — regressed from 19.7 due to warp divergence; separate-dispatch and pair-only variants were worse),
  `attn_sparse_sink` **10.43/43**, `gemm_nt` **9.12/62**, `logits_gemm_ggml` **6.44/2**, `mhc_mix` 3.74/86,
  host **`sample_argmax` 2.20/1**, `moe_gemm_q` 1.94/6, `stream_gate_add` 1.79/2, `cast` 1.79/12,
  `row_topk` 1.29/1, `rope_rows_roundtrip` 1.22/40, `mhc_post_collapse_rmsnorm` 1.06/38, `gemm_nt_f32` 1.04/46.
- **Proposal-only block 14.46 ms:** `gemm_nt` 4.72/43, `logits_gemm_ggml` 2.94/1, host `sample_argmax` 2.20/1,
  `moe_gemm_q` 1.92/6, `row_topk` 1.29/1, rest ≈0.
- `gemm_nt` is the bf16 non-quant GEMM row (`gemm_bf16_nt` ROW_DEV_NOTUNE at
  `libr4d/r4d_ds41_ggml_metal_rows.cpp:106`, dense row port from slice 77; `r4d_rows.cpp:4525+` are the
  GPU-generic rows — the Mac uses the NOTUNE row). `attn_sparse_sink` and `logits_gemm_ggml` rows are in
  `libr4d/r4d_ds41_attn.metal` / `r4d_ds41_ggml.metal` (83/84 touched the latter).

## Scope

1. **`moe_gemm_ggml` M=6 iq2/iq3:** revert slice 84's batch branch unless a cheap fix beats 19.7 ms/80
   (the regression is +2.9 ms on every verify step). Must end ≤ 19.7 ms; exact.
2. **`attn_sparse_sink` 10.43/43 (M=6):** the biggest non-GEMM verify row. Profile/inspect the kernel at M=6
   and cut it; keep the existing `precise::exp` semantics (pre-existing rel 5.34e-05 softmax diff vs libref is
   known — don't "fix" it into a different text).
3. **`gemm_nt` (bf16) 9.12/62 verify + 4.72/43 proposal:** 43–62 calls at 70–150 µs; check whether the Mac
   row is a naive kernel at small M and whether the M-batched `gg_mvb` idea (weights-once) applies to bf16
   too; exact scalar order.
4. **`logits_gemm_ggml` 6.44/2 (M=6, big vocab) + 2.94/1:** 3.2 ms/call at M=6 vs 0.7 ms at M=1 (slice 82).
   Check the M>1 path of this GGML row too — same M-batch opportunity; exact.
5. **Small rows if quick and safe:** `stream_gate_add` 1.79/2, `cast` 1.79/12, `rope_rows_roundtrip` 1.22/40,
   `mhc_post_collapse_rmsnorm` 1.06/38, `gemm_nt_f32` 1.04/46 — only if there is an obvious exact win; else
   leave for 86.
6. **Port host `sample_argmax` (2.20 ms/1) to an exact Metal row** — top remaining host fallback in both blocks.
7. Re-bench spec ON quiet (29×37, 17×23, Hello, haiku) and spec OFF (no regression), four answers
   byte-identical, refresh `--profile-ops`, kbench vs libref for touched rows (record exact/not), gate PASS,
   commit, push, Result + MEMORY.md.

## Discipline

- Quiet Mac bench: discard TensorFold-loaded runs; `:8020` only, `cache_n` 0, stop when done.
  Do NOT touch AMD `:8010` or TensorFold `:8000`/LaunchAgent.
- Build via `scripts/mac/mac-build.sh` (one rsync target `~/ai/src/radiance-mac`; outer `-j8` Mac job ok).
  SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`
  (evidence in `~/llms/research/harbor/.harbor/evidence/`). `/home` ~92% full: if the host build hits ENOSPC,
  remove `build-host` dirs in OLD merged worktrees (`.worktrees/night/72..84-*/build-host`, 15G each,
  recomputable) — never model files. Clean `.worktrees/night/84-metal-spec-batch-rows/build-host` if needed.
- Exactness: scalar summation order = libref; proof = kbench fixture + the four serve answers byte-identical
  (the slice-82 `uint4` bf16 x-load lesson: kbench passed, haiku changed → reverted). If haiku changes, revert.
- Pre-existing caveats unchanged: rec74 libref host `mhc_mix` hc=8 mismatch, 22 unrelated Metal `device_test`
  fails, `attn_sparse_sink` `precise::exp` rel 5.34e-05, stale iq2/iq3 `rows_*` fixtures, M=1-only MXFP4 fixture.
- Haiku acceptance 6/80 diagnosis and the prefill first-touch (`token_map` 2.07 s, `embed_lookup_ggml` 0.60 s)
  are slice 86/87 — do not chase them here.

## Result

Gate `radiance-mac` **PASS** · digest `e823193e4fdd4ce5` · branch `night/85-metal-verify-cleanup`
committed + pushed to `fork`, **not merged** into `mac/metal`. Worktree
`/home/don/llms/research/radiance-mac/.worktrees/night/85-metal-verify-cleanup`.
Evidence: `~/llms/research/harbor/.harbor/evidence/2026-12-20T17-34-12-074Z-radiance-mac-e823193e4fdd4ce5.json`
(build-host 177/177, build-mac 5.1 s — only the two pre-existing `r4d_ds41_moe_metal.mm` unused-function
warnings — smoke-mac `radiance-on-mac-ok`).

**Metal ports (slice 85, exactness-safe; no HIP/ABI change; `mac85.yaml` = `mac84.yaml`):**

1. **`moe_gemm_ggml` iq2/iq3: slice-84 batch branch reverted** (`libr4d/r4d_ds41_ggml.metal`). Removed
   `gg_dotN_group`/`gg_dotN`/`gg_dotN_type` and the `cnt in 2..6` branch of `gg_moe_bf16`; the row is back
   to one thread a `(row, n)` dot. Verify `moe_gemm_ggml` **22.59 → 19.69 ms/80** (19.53 on later blocks,
   recovered to slice 83's 19.7; the ≤ 19.7 bar is met).
2. **`attn_sparse_sink` deepened** (`r4d_ds41_attn.metal`, `r4d_ds41_attn_metal.mm`). Kernel body is
   templated `<NKMAX, NT>`: `ds_attn_sparse_sink_768` (NT=640, `sp`/`koff` 768 → ~8 KiB shared instead of
   24 KiB, so more than one threadgroup fits a core; NT=640 gives one thread a key for the DS41
   window+topk = 128+512 instead of the 640/512 two-wave imbalance) and `ds_attn_sparse_sink` (NKMAX 3072,
   NT=512 for other configs); launch picks the small pipe at `nk <= 768`, tg 640. The max reduction uses a
   warp shuffle tree plus `NT/32` shared floats (one barrier instead of nine); query staging and the
   output write are guarded `tid < 512`; the output accumulation is split into window then compressed
   loops. Per-key score / exp / denominator / output scalar order and `precise::exp` are unchanged.
   Verify `attn_sparse_sink` **10.43 → 9.38 ms/43** (9.47 on later blocks); `rec74.rkb` attn rows exact
   (rel 0).
3. **`gemm_nt` bf16 + `gemm_nt_f32` row-tiled** (`r4d_ds41_dense.metal`, `r4d_ds41_dense_metal.mm`).
   `ds_gemm_nt_body<MT, GUARD, WT>` keeps slice 77's one-warp-a-column / lane-strided-K / wave-tree sum
   (same order) but a threadgroup of four warps covers up to MT activation rows (`DS_GEMM_KERNEL`
   instantiations bf16 and f32-weight × MT 1..6 exact buckets + guarded MT=8 tile), so the weight row is
   read once per tile instead of once per `(m, n)`. Verify `gemm_nt` **9.12 → 2.16–2.22 ms** (61–67
   calls); proposal `gemm_nt` 4.72 → 1.51–1.53; `gemm_nt_f32` regressed slightly 1.04 → 1.66–1.68/46
   (small-N M=1 calls now run 4-column threadgroups → fewer threadgroups; noted, net block still down).
   mhc_post / rmsnorm bodies kept unchanged (rec83-mhc 40/40 exact after the rewrite).
4. **`logits_gemm_ggml` M=1 and M=2..6** (`r4d_ds41_ggml.metal`, `r4d_ds41_ggml_metal.mm`). `gg_mv_rows`
   and `gg_mv_rows_m` are templated on the output store (`GgY<F32>`) and the f32-out variants are
   registered as pipes 14–23 (`gg_mv*_f32`, `gg_mvb*_f32`); the `!logits` guards are gone so the big-vocab
   f32 row uses the exact-order M=1 multi-row kernel and the M=2..6 one-threadgroup-per-row batch kernel.
   Verify `logits_gemm_ggml` **6.44 → 5.14 ms/2**; proposal 2.94 → 2.52/1.
5. **Small rows:** `stream_gate_add` (`r4d_ds41_attn.metal`, `_metal.mm`) is now a 256-thread
   threadgroup per (row, stream) with the gate's serial sums unrolled 8-wide in the same scalar order
   (mask path parallelised, same bytes): 1.79 → **0.30 ms/2**. `cast` bf16→bf16 got a Metal row
   (`ds_cast_bf16` + row table entry + `r4d_rad_cast_bf16`): 1.79 → ~1.05/12. `rope_rows_roundtrip` and
   `mhc_post_collapse_rmsnorm` touched nothing (left for 86).
6. **`sample_argmax` Metal row** (`r4d_ds41_dense.metal`, `_metal.mm`, row in
   `r4d_ds41_ggml_metal_rows.cpp` + `r4d_plugin.h`). `ds_sample_argmax_f32`: one threadgroup a row,
   256 threads; greedy pick, ties to the lowest id, NaN skipped (warp shuffle + shared 8-warp reduce);
   rows/pitch come from the tensor (`r4d_rows_pitch`, because the engine hands the band max in the M
   param). Host `sample_argmax` **2.20/1 → device row** (below the profile display cutoff; host-fallback
   op types 25 → 24).

**Exactness.** Four greedy answers byte-identical to slices 82–84 across the final spec-ON and spec-OFF
builds: `29x37` → `1073`; winter haiku exact `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`;
`17x23` → `17 multiplied by 23 is **391`; `Hello` → `Hello! How can\n can I help`.
Kbench vs libref on the final build: `rec85m6.rkb` (recorded at `ds41.skeleton.rad` with `--op gemm_nt
--op gemm_nt_f32 --op logits_gemm_ggml --op sample_argmax --op cast --max-tok 6`, 872 cases; replay
`--all-rows` sweeps M=1,2,4,6) **1272 checked / 1272 passed / 0 failed / 888 capped**, worst rel_l2
**4.202e-04**; `rows85.rkb` (`--record-rows` of rec85) 19/19 passed, worst 1.843e-05 (M=1 rows incl.
cast, sample_argmax, mask=0 `stream_gate_add`); `rows84.rkb` 22/22 (5.022e-07), `rows_ggml.rkb` 22/22
(1.824e-06), `rows84m6_q5K.rkb` 3/3 (0.000e+00), `rec75.rkb` 28/28 (6.647e-08), `rec77.rkb` 6/6
(1.248e-06), `rec83.rkb` 10/10 exact, `rec83-mhc.rkb` 40/40 exact, `rec84-mx-rows.rkb` 2/2 (3.769e-04);
`rec74.rkb` 30 checked / 29 passed (1 pre-existing libref host `mhc_mix` hc=8 fail; attn rows exact 0,
re-run after the final attn edit). **Not exact/not proven:** `rec85.rkb` replay is 1288 checked / 1280
passed / 8 failed — every failure is a `stream_gate_add n=5120 hc=4` device row with a **nonzero random
mask operand**: libref ignores the mask (pre-existing slice-75 note) while the device kernels (75 and 85)
copy `h` on mask≠0; the mask=0 rows pass exact (rows85, rec75) and serve passes no mask.
`rows84m6_iq2`/`rows84m6_iq3` remain stale against libref host (pre-existing), `rows84m6_q6K` selects 0
rows, and the M=3/M=5 dense buckets are covered by construction (template GUARD=false) but not by a
fixture (sweep = 1,2,4,6).

**Bench (quiet Mac, TensorFold idle `requests_running 0` / `waiting 0` sampled immediately before AND
after every accepted rep; 3 clean reps per prompt; `mac85-on.jsonl` / `mac85-off.jsonl`; spec-ON
`mac85.yaml`, spec-OFF `mac85-off.yaml`; `tok/s = predicted_n/predicted_ms*1000`, `ms/token =
predicted_ms/predicted_n`, `ms/step = predicted_ms/decode_steps`):**

| prompt | spec OFF quiet tok/s | OFF ms/token | OFF ms/step | spec ON quiet tok/s | ON ms/step | ON ms/token | tok/step | draft accepted |
|---|---|---|---|---|---|---|---|---|
| `29x37` | **22.80–22.84** (84: 20.43–21.31) | 43.79–43.87 | 43.79–43.87 | **203.20–205.13** (84: 131.46–132.23, ×1.55) | 14.62–14.76 | 4.87–4.92 | 3.0 | 1 / 5 |
| winter haiku | **15.80–15.81** (84: 14.11–14.12) | 63.24–63.30 | 63.24–63.30 | **12.09** (84: 10.52–10.53, ×1.15) | 118.85–118.89 | 82.68–82.71 | 1.438 | 6 / 80 |
| `17x23` | **20.22** (84: 17.96–18.00) | 49.45–49.46 | 49.45–49.46 | **56.95–57.12** (84: 47.66–47.86, ×1.19) | 70.03–70.24 | 17.51–17.56 | 4.0 | 6 / 10 |
| `Hello` | **20.22–20.30** (84: 18.13–18.14) | 49.27–49.45 | 49.45 | **20.51–20.54** (84: 17.65, ×1.16) | 97.38–97.52 | 48.69–48.76 | 2.0 | 6 / 20 |

Spec OFF **improves** on slice 84 for every prompt (no regression; steady-state reps; the first rep after
a fresh load is ~10–15 % slower, e.g. `29x37` 19.05). Spec ON takes the verify block: `29x37` 22.7 →
14.7 ms/step (decode step, ×1.55 tok/s). `prompt_ms` steady 0.17–0.35 s (unchanged class); four answers
byte-identical in both configs.

**Profile refresh (quiet; `RADIANCE_PROFILE_EVERY=1`, `mac85-profile.yaml`, TF idle before and after; log
`mac85-profile2.log`; 27 tables; delta block 3/25 = verify-bound step, block 11/20/23 = proposal-only):**
- **Verify-bound 14-row set (same rows as slice 84): 90.36 → 75.92–76.48 ms (−16 %).**
  `gemm_nt_ggml` 26.72/550 (84: 25.71/547), `moe_gemm_ggml` **19.69/80** (22.59), `attn_sparse_sink`
  **9.38/43** (10.43), `logits_gemm_ggml` **5.14/2** (6.44), `mhc_mix` 4.06/86 (3.74, untouched),
  `gemm_nt` **2.16–2.22/61** (9.12/62), `moe_gemm_q` 1.97/6 (1.94), `gemm_nt_f32` 1.66–1.68/46 (1.04),
  `rope_rows_roundtrip` 1.51/40 (1.22), `row_topk` 1.28/1 (1.29), `cast` 1.05–1.23 (1.79), `mhc_post_collapse_rmsnorm`
  0.99–1.05/38 (1.06), `stream_gate_add` **0.30/2** (1.79), `sample_argmax` **host 2.20 → device, below the
  displayed-row cutoff** (0 in the table). Raw displayed-row delta total is 129.5 ms because host
  `embed_lookup_planes` now reads 49.4/2 vs 1.0/2 in slice 84: with `sample_argmax` off the host the
  profile-ops syncs no longer drain the GPU queue at sampling and that wait lands on the next host-site
  launch — a profile-ops attribution artifact (unprofiled steps are 35 % faster above), excluding it the
  block total is ~80 ms.
- **Proposal-only block 14.46 → 8.04–8.39 ms (−42 %):** `logits_gemm_ggml` 2.52/1 (2.94), `sample_argmax`
  host 2.20 → device (0), `gemm_nt` 1.51–1.53 (4.72/43), `moe_gemm_q` 1.93/6 (1.92), `row_topk` 1.27/1
  (1.29), `attn_sparse_sink` 0.35–0.42/3 (0.40), `mhc_mix` 0.38/6, `embed_lookup_ggml` 0.07–0.10,
  `dflash_select` 0.08, `gemm_nt_f32` 0.08, rest ~0.00.
- Host-fallback op types 25 → **24** (`sample_argmax` now device; `cast` bf16→bf16 band is device — other
  cast pairs remain libref). Pre-existing caveats unchanged: rec74 libref `mhc_mix` hc=8, 22 Metal
  `device_test` fails (host gate is 177/177), `attn_sparse_sink` `precise::exp` rel 5.34e-05, stale
  iq2/iq3 `rows_*` fixtures, M=1-only MXFP4 fixture.

**Files:** `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `libr4d/r4d_ds41_dense.metal`,
`libr4d/r4d_ds41_dense_metal.mm`, `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm`,
`libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `tasks/85-metal-verify-cleanup.md`,
`MEMORY.md`. Mac artifacts (not committed): `~/ai/models/radiance-ds41/mac85.yaml`, `mac85-off.yaml`,
`mac85-profile.yaml`; fixtures `~/rec85.rkb`, `~/rec85m6.rkb`, `~/rows85.rkb`; logs
`~/mac85-serve.log`, `~/mac85-profile2.log`; `~/ai/models/radiance-ds41/quiet_bench85.py`,
`mac85-on.jsonl`, `mac85-off.jsonl`.

**Build/test:** `scripts/mac/mac-build.sh` rc 0; Harbor `radiance-mac` PASS digest `e823193e4fdd4ce5`
(build-host 177/177, build-mac, smoke-mac); `:8010` and TensorFold `:8000`/LaunchAgent untouched; `:8020`
stopped at end (`pgrep -x radiance` empty).

