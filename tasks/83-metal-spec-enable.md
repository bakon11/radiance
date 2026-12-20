# 83 — Turn on DSpark speculative decode on the Mac (the daily's own spec settings)

Size M–L · Base `mac/metal` @ `5918408a` · Branch `night/83-metal-spec-enable`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/83-metal-spec-enable` to `fork`, fill Result + MEMORY.md.

## Why

After slice 82 the Mac serves the daily `.rad` at ~20.3 tok/s (29×37, 49.3 ms) with **no speculative decode**
(`num-speculative-tokens: 0`, `draft-hybrid: off`). TensorFold's 94.8 tok/s solo is spec-on. Spec is the parity step.

## Facts (recon 2026-12-20, verified on the box)

- AMD daily (`~/llms/research/radiance/ds41-daily/ds41-1214-marker-literal-20261218/daily-host.yaml`):
  `num-speculative-tokens: 5`, `spec-ngram: 0`, `draft-hybrid: on`, `draft-expert-placement: host`.
  Comment there: "spec-ngram 12 forced draft_head_off; 0 loads the container's native 5-token DSpark
  block head and draft-hybrid lets prompt lookup fill in on long matches."
- The DSpark head lives **inside the same `.rad`** the Mac already serves (`mtp.*` DSpark stages,
  `dspark.*` meta; the daily names no drafter model file). `ds41-drafter-q8.rad` (~15.7 GB, on the AMD box)
  is NOT what the daily uses — do not copy it unless the code proves it is needed.
- Mac `~/ai/models/radiance-ds41/mac82.yaml`: `kernels: libr4d,libref`,
  `debug-accept-reference-kernels: true`, `num-speculative-tokens: 0`, `spec-ngram: 0`, `draft-hybrid: off`,
  `host-pool-mib: 4096`, `placement: expert_tiered`, `kv-cache-dtype: fp8`, `debug-placement: true`.
  Mac has ~614 GiB free disk.
- DSpark on Metal today: only `dspark_walk_step_f32` is ported to Metal (slice 74;
  `r4d_ds41_attn.metal` ~813, `r4d_ds41_attn_metal.mm` ~846/958, `r4d_rad_dspark_walk_step`).
  The rest of the DSpark propose/verify rows (spechub etc.) are **not** ported (slice-75 note) → they
  fall back to libref CPU. That is fine for a first measurement; then port the hot ones.
- `draft-expert-placement: host` is AMD host-pool specific — check in the Mac source what it does on a
  single-device Mac config; do not copy it blindly. Set only `num-speculative-tokens: 5`, `spec-ngram: 0`,
  `draft-hybrid: on` first; add more only if the code needs it.

## Scope

1. **Config + boot.** On the Mac copy `mac82.yaml` → `mac83.yaml` (keep `kernels: libr4d,libref` and the rest
   as in 82 — do not change debug flags unless required), set the three spec fields above, serve fresh on `:8020`
   (`cache_n` 0). Does it boot with spec on? Record any errors.
2. **Exactness gate on the four prompts.** 29×37, the winter haiku, 17×23, Hello. Spec decode does not
   have to be bit-identical to no-spec (accept/verify is exact by construction if implemented right) — but
   report whether the four answers are the same as slice 82's (`1073`, the 3-line haiku, `**391`, the Hello
   continuation). If they differ, that is a finding: record the diff and diagnose accept path vs draft head.
3. **Bench spec off vs on** (quiet Mac: TensorFold in-flight requests inflate steps to 75–85 ms; discard those
   runs, as slice 82 did). Report tok/s, ms/step, and accepted tokens/step if logs print it. Same prompts,
   `predicted_ms / predicted_n` metric.
4. **Profile with spec on** (`--profile-ops`, `RADIANCE_PROFILE_EVERY=1`): list DSpark rows/host fallbacks
   and their cost (spechub propose/verify, `dspark_walk_step_f32`, draft head, etc.). Name the top 1–2.
5. **Port the hottest 1–2 DSpark rows to Metal** if the change is small and stays exact (same scalar
   sum-order rule; greedy-text proof via the four answers + kbench where a fixture exists). Else record
   them for slice 84 with the profile numbers.
6. Harbor gate PASS (record digest), commit, push branch (not merged), Result + MEMORY.md.

## Serve/bench discipline

- Build via `scripts/mac/mac-build.sh` (sync target `~/ai/src/radiance-mac` — only one rsync target, no
  parallel Mac jobs). SSH: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`.
- Do NOT touch AMD `:8010` or TensorFold `:8000`/LaunchAgent. `:8020` only; stop it when done.
- Add `-DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF -DRAD_WITH_METAL=ON`; `make -j8`.
- Harbor: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` for the gate.

## Result

Gate `radiance-mac` **PASS** · digest `9b7e102b566f6f95` · branch `night/83-metal-spec-enable` committed + pushed to
`fork`, **not merged** into `mac/metal`. Worktree `/home/don/llms/research/radiance-mac/.worktrees/night/83-metal-spec-enable`.

**Config + boot.** Mac `mac83.yaml` = `mac82.yaml` with only `num-speculative-tokens: 5`, `spec-ngram: 0`,
`draft-hybrid: on` (no `draft-expert-placement`, no extra drafter file — DSpark is inside the served `.rad`).
Served `:8020` cache 0: boots clean, health ok, 5-token DSpark block proposals and prompt-lookup hybrid active.
Device ports removed `row_topk` then `mhc_post` from the host-only list: 27 → 26 → 25 op types (`cast, fill,
rope_table, kv_store, ngram_ids, qsa_work, qsa_tail_store, mhc_contract, gather_rows, iota, add, dflash_select`,
samplers still host).

**Exactness.** All four serve answers identical to slice 82 across spec-on pre-port, post-`rowtopk`, post-`mhc_post`
and spec-off final runs: `29*37` → `1073`; winter haiku exact
`Snow-capped peaks stand tall, / Winter's breath upon the ridge, / Silent, white, and still.`;
`17*23` → `17 multiplied by 23 is **391`; `Hello` → `Hello! How can\n can I help` (identical prefix).
Kbench exactness against libref: `rec83.rkb` (`row_topk`) 10 checked / 10 passed, worst rel_l2 **0.000e+00**;
`rec83-mhc.rkb` (`mhc_post`, 40 recorded M=1,2,4,8,16 hc=4 cases) 80 checked / 80 passed, worst **0.000e+00**
(only hc=4 is exercised by DS41; kernel loops hc 2..8 dynamically).

**Bench (quiet Mac, TensorFold idle `0/0`; steady reps 1–2; `tok/s = predicted_n/predicted_ms*1000`,
`ms/token = predicted_ms/predicted_n`, `ms/step = predicted_ms/decode_steps`; slice-82 convention was ms/token).**

| prompt | spec OFF tok/s | OFF ms/token | OFF ms/step | spec ON final tok/s | ON ms/step | ON ms/token | tok/step | draft accepted |
|---|---|---|---|---|---|---|---|---|
| `29x37` | 20.25–20.29 | 49.29–49.38 | 73.94–74.07 | **71.19–73.30** | 40.93–42.14 | 13.64–14.05 | 3.0 | 5 / 1 |
| winter haiku | 14.19–14.20 | 70.41–70.60 | 73.61–73.81 | 8.70–8.71 (0.61×) | 165.15–165.19 | 114.89–114.92 | 1.438 | 80 / 6 |
| `17x23` | 18.04–18.16 | 55.06–55.44 | 62.93–63.36 | **37.33–37.41** | 106.91–107.16 | 26.73–26.79 | 4.0 | 10 / 6 |
| `Hello` | 18.19–18.20 | 54.95–54.97 | 62.81–62.82 | **20.68–20.75** | 128.49–128.96 | 48.18–48.36 | 2.667 | 15 / 4 |

Spec ON before the Metal ports (steady): `29x37` 39.33–39.45 tok/s / 76.05–76.28 ms/step; haiku 7.08–7.11 /
202.1–203.1 ms; `17x23` 27.96–27.99 / 142.9–143.1 ms; `Hello` 16.15–16.16 / 165.0–165.1 ms.
After `rowtopk` only: `29x37` 63.03–64.65 / 46.4–47.6 ms; haiku 8.35–8.36 / 172.0 ms; `17x23` 35.17–35.19 /
113.7 ms; `Hello` 19.67–19.73 / 135.2–135.6 ms. Final port adds: `29x37` 39.4→71.2–73.3 (1.82×),
haiku 7.1→8.7 (1.17×), `17x23` 28.0→37.4 (1.34×), `Hello` 16.2→20.7 (1.28×). Versus spec OFF: `29x37`
3.52×, `17x23` 2.06×, `Hello` 1.14×; haiku is **slower** with spec on (0.61×) because DSpark accepts only
6 of 80 draft tokens over 16 steps (low acceptance), while spec-off haiku was slice 82's 14.1 tok/s —
finding recorded for slice 84 (draft acceptance, not a speed bug). Rep 0 is cold on spec-off but steady-tight
on spec-on final. TensorFold-inflated 75–85 ms runs absent (49 ms spec-off matches slice 82 quiet baseline).

**Profile with spec on** (`RADIANCE_PROFILE_EVERY=1`, `mac83-profile.yaml` = `mac83.yaml` + `profile-ops: true`,
26 blocks, quiet; log `mac83c-profile.log`):
- Verify-bound step (116.7 ms delta): `gemm_nt_ggml` 39.5/562 dev, `moe_gemm_q` 20.2/6 dev, `moe_gemm_ggml`
  19.7/80 dev, `attn_sparse_sink` 10.4/43 dev, `gemm_nt` 9.1/67 dev, `logits_gemm_ggml` 6.45/2 dev,
  `mhc_mix` 4.0/86 dev (not tuning), `sample_argmax` 2.20/1 **host**.
- Proposal-only step (30.8 ms delta, the DSpark pass): `moe_gemm_q` **20.15/6 dev** (65% of it; DSpark expert
  Metal row, already ported — optimisation candidate), `gemm_nt` 4.78/46 dev, `logits_gemm_ggml` 2.96/1 dev,
  `sample_argmax` **2.20/1 host** (top remaining host), `row_topk` 1.27/1 **dev**, `mhc_mix` 0.40/6,
  `attn_sparse_sink` 0.39/3, `cast` 0.32/4 host, `embed_lookup_ggml` 0.08/1, `gemm_nt_f32` 0.08/3,
  `dflash_select` 0.07/1 host, `gather_rows` 0.04/1 host, `kv_store` 0.03/6 host, `rope_table` 0.01/2 host,
  `fill` 0.01/5 host, `iota`/`add` 0.00 host; `mhc_post` 6/6 now dev (~<0.1 ms, page-cache/event noise).
  DSpark-specific rows not yet ported are all sub-0.1 ms (`dflash_select`, `gather_rows`, `kv_store`,
  `rope_table`, `fill`, `iota`, `add`); host `sample_argmax` 2.20 is the largest single fallback in the
  proposal step; `moe_gemm_q` 20.15 is the largest row cost.

**Metal ports (slice 83, exactness-safe; no HIP/ABI change):**
1. **`rowtopk_f32`** — `ds_rowtopk_f32` appended to `libr4d/r4d_ds41_moe.metal` (one 256-thread threadgroup a
   row, R≤32, exact libref selection order: NaN skipped, descending value, lower column wins ties; pairs written
   as `as_type<float>(id)` when present) and launcher `r4d_rad_rowtopk_f32` in `libr4d/r4d_ds41_moe_metal.mm`
   (moe `mrun` uses `dispatchThreads`, grid `M*256` threads — first launch with `M` threads was 5/5 wrong,
   fixed; optional `pairs` contiguity → `RAD_E_STRIDE`); registered as `rowtopk_f32` in
   `libr4d/r4d_ds41_ggml_metal_rows.cpp` (`C_GE N,M`, `M≤65535`, `R≤32`, `dtype f32`, shape `r4d_shape_row_topk`).
   Profile cost 29.3 ms/call host → **1.27 ms/call device** (rec83 10/10 exact).
2. **`mhc_post_bf16`** — `ds_mhc_post_bf16` appended to `libr4d/r4d_ds41_dense.metal` + launcher
   `r4d_rad_mhc_post_bf16` in `libr4d/r4d_ds41_dense_metal.mm` + row-table entry in
   `libr4d/r4d_ds41_ggml_metal_rows.cpp` (`M≤65535`, `n≤16384`, `hc 2..8`, bf16 x/h/out, f32 post/comb; one
   thread an output, pitched rows honoured, `out == h` alias rejected; `f32` accumulation in ref order
   `sum_j comb[j,k]*h[r,j]` then `post[k]*x[r]`, final bf16 round-to-nearest-even). It was the DSpark proposal's
   remaining hot host row (~4.9–5.0 ms/6 in the pre-port profile; now ~0.1 ms/6) and also trims spec-off
   (haiku 14.01–14.06 → 14.19–14.20; Hello 17.98–18.03 → 18.19–18.20). `rec83-mhc.rkb` 80/80 exact 0.000.
3. No separate drafter model copied; `draft-expert-placement` not set on Mac; `kernels: libr4d,libref`,
   debug flags unchanged.

**Files:** `libr4d/r4d_ds41_moe.metal`, `libr4d/r4d_ds41_moe_metal.mm`, `libr4d/r4d_ds41_dense.metal`,
`libr4d/r4d_ds41_dense_metal.mm`, `libr4d/r4d_plugin.h`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`,
`tasks/83-metal-spec-enable.md`, `MEMORY.md`. Mac configs `~/ai/models/radiance-ds41/mac83.yaml` and
`mac83-profile.yaml` (not committed; model artifacts). Fixtures `~/rec83.rkb`, `~/rec83-mhc.rkb` on Mac.

**Build/test:** `scripts/mac/mac-build.sh` rc 0; Harbor `radiance-mac` PASS (build-host, build-mac, smoke-mac).
`rad-kbench` exact checks above; no fixture deferred. No `:8010` or `:8000` touched; `:8020` stopped (no radiance
process, TensorFold 0 running / 0 waiting).

**For slice 84:** top DSpark proposal row is `moe_gemm_q` 20.15 ms/6 (Metal, M=6 MXFP4 path — deepen like slice 82
matvec or batch); host `sample_argmax` 2.20 ms/1 is the hottest remaining fallback (generic sampler, small exact
port candidate); `dflash_select` 0.07, `gather_rows` 0.04, `kv_store` 0.03, `rope_table`/`fill`/`iota`/`add` ~0.01
ms each. Haiku acceptance 6/80 is the reason spec-on loses there; `29x37` already 71–73 tok/s (TensorFold solo
94.8 spec-on is still ahead). Also the verify step's `gemm_nt_ggml` 39.5/562 + `moe_gemm_ggml` 19.7/80 at M=6 is
the trunk half of every speculative step: tuning M>1 rows is the next big lever (`moe_gemm_q` 20.2/6 is the
proposal half).
