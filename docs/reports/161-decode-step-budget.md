# 161 — single-stream decode step budget at M=4: unperturbed marginal-cost map + 512-thread mhc fold

**Branch:** `night/161-decode-step-budget` · **Base:** `mac/metal` @ `f5a03ba7` (merge 160).
**Rollback:** `RADIANCE_MHC_FOLD_WIDE=0` restores the 256-thread `ds_pcn_mix_qf` fold (default on
= new `ds_pcn_mix_qfw`).

**Result (bar met — +5.4 % paired, stretch +10 % / 65+ not reached):** the 51 ms verify step is
NOT host-encode bound. An unperturbed `RADIANCE_STEP_TIMING=1` trace puts ~5 ms in all host
phases and ~47 ms in the `draft` phase (the GPU wait + drafter issue); a profiled M=4 step
(941 device launches) splits into **15.8 ms kernel time + 35.5 ms GPU inter-launch wait**
(≈ 37.7 µs per launch, sum 51.3 ms ≈ unprofiled 50.8 ms). Kernel time is near the memory bound
for MoE (9.9 ms of 15.8 at ~875–910 GB/s) and dense q6 GEMV reads (~650–690 GB/s), except the
**`mhc_post_collapse_rmsnorm_fold` kernel: 4.78 ms/step** (77 calls, 62 µs/call) — a latency-bound
80-column serial scan over a 12 MB atomic/fn read. Rebuilt that one fold kernel at 512 threads a
threadgroup with two q's a threadgroup and a 4-column unroll (`ds_pcn_mix_qfw`, non-bit-exact by
design): **family 4.74 → 1.97 ms/step (−58 %)**, quiet `:8020` paired same-binary A/B doc probe
**step 50.7 → 48.1 ms (−5.1 %), tok/s 53.76 → 56.68 (+5.43 % block median, paired per-rep
+7.85 / +5.49 / +5.43 %, median +5.49 %), tok/step 2.73 → 2.73**, greedy outputs coherent,
kbench rec161 + all fixtures pass.

## 1. Marginal-cost map (unperturbed, quiet `:8020`, paired arms)

- Build: worktree `f5a03ba7` + this slice's binary, `scripts/mac/mac-build.sh` (`RAD_WITH_FFMPEG=AUTO`).
- Arms: one fresh `:8020` boot per arm from a copy of `deploy/mac/mac-daily.yaml` (`port: 8020`,
  `radiance-home: /Users/hlabs1/ai/src/radiance-mac/build/radiance_home`; daily `:8000` down,
  `:8010` untouched), same binary, only the arm's env/config differs. One engine at a time.
- Probe: `~/m161/doc_prompt.txt` (the 157 doc prompt, 2346 tokens) + a fixed per-rep salt
  `[probe 161 a repN]` (identical across arms), greedy (`temperature: 0`,
  `enable_thinking: false`), `max_tokens 120`, **3 reps**, fresh prefix (`cache_n = 0` every
  rep). `tok/s = predicted_n / predicted_ms × 1000`; `step_ms = predicted_ms / decode_steps`;
  `tok/step = predicted_n / decode_steps` (`/metrics` `engine_steps_decode_total` delta).
- Δstep = arm median − base median (base 50.8 ms). Δtok/s is the arm block median vs base; arms
  that change acceptance (draft off) also show tok/step. Direction caveat: a disabled family may
  take a *slower* path; the sign says what the flag cost, not the family's absolute share.

| family | arm (flag) | step ms (med) | Δstep ms | tok/s (med) | Δ tok/s | tok/step | caveat |
|---|---|---:|---:|---:|---:|---:|---|
| base | none | 50.8 | — | 53.73 | — | 2.73 | md5 53010bc8 / 21ec09a9 / 53010bc8 |
| MoE slot | `RADIANCE_MOE_SLOTS=0` | 51.1 | +0.3 | 53.30 | −0.8 % | 2.73 | slotlist vs grid.y slot ≈ equal at T=24; md5 identical |
| dense+MHC+MoE prefill gates | `DENSE_F32_NAX=0 DENSE_BF16_NAX=0 MHC_WIDE_R2=0 MOE_SLOTS_WIDE=0` | 50.7 | −0.1 | 53.15 | −1.1 % | 2.73 | **no-op at M=4** (code gates M≥64 / rows>8 / T≤6·top_k); md5 identical |
| attn part I/O | `RADIANCE_ATTN_DEC_VEC=0` | 51.0 | +0.2 | 53.53 | −0.4 % | 2.73 | no-op within noise; md5 identical |
| attn split policy | `RADIANCE_ATTN_DEC_SPLIT=0` | 52.7 | +1.9 | 52.99 | −1.4 % | 2.73 | old 4-split policy is +1.9 ms slower; slice-140 16-split is worth 1.9 ms |
| decode fusions (all) | `RADIANCE_DEC_FUSE=0` | 52.0 | +1.2 | 52.12 | −3.0 % | 2.73 | attn merge + mhc fold/collapse fusions worth 1.2 ms; md5 drifts r2/r3 |
| attn merge fuse | `RADIANCE_DEC_FUSE2=0` | 50.5 | −0.3 | 53.79 | +0.1 % | 2.73 | within noise |
| dense M=4 MMA | `RADIANCE_GG_NARROW=1` | 55.0 | +4.2 | 49.53 | −7.8 % | 2.73 | opt-in narrow tensor GEMM is +4.2 ms (slice 150 closed gate confirmed) |
| draft share | cfg `num-speculative-tokens: 0`, `draft-hybrid: off`, `draft-depth: fixed`, `draft-coupling: off` | 38.7 | −12.1 | 26.06 | −51.5 % | **1.01** | M=1 plain step; drafting costs +12.1 ms/step (+31 %) and buys 2.73× tok/step (26.1 → 53.7 tok/s, 2.06× rate); md5 same as base r1/r3 |

Flags verified as prefill-only gates in code (M≥64 / T≥16·ne / rows>8) so not booted:
`RADIANCE_DENSE_K128`, `RADIANCE_DENSE_I8`, `RADIANCE_GG_BATCH`, `RADIANCE_GG_MMA_Q8`
(M=6 only), `RADIANCE_MOE_QXQ/M2/HOT/Q128/Q128W` (T≥6144), `RADIANCE_ATTN_KC/KW/WS`
(prefill), `RADIANCE_INDEX_SCORE_*`/`INDEX_TOPK_SPLIT` (prefill indexer).

## 2. Where the 51 ms goes (profile at the M=4 band, unperturbed phase trace)

`RADIANCE_STEP_TIMING=1` (`~/m161/out/arm_timing.log`, base build, no profile-ops): steady decode
steps are `plan 0.00 / ranks 0.06 (ahead) or 2.5–8 (non-ahead) / draft 47–48 / ahead 2.3–2.7 /
commit 0.02 / finish 0.15` ms — i.e. **host encode is ~5 ms/step** (`issue_ahead` encodes the
40-layer verify pass in 2.4 ms, ~2.5 µs/launch); the `draft` phase holds the GPU wait and the
drafter's passes.

`profile-ops: true` + `RADIANCE_PROFILE_EVERY=1` at the deploy depth (`draft-depth-lawless: 3`):
profile-ops **breaks coupled acceptance** (`draft_n` 3/step, `accepted` 0 → 1 tok/step, the
reported "disables drafting"), but the verify band is still **M=4**: 3 drafts proposed and all 4
rows run every step. 941 device launches/step; event sum per step (median of 13 transitions of
`~/m161/out/arm_prof.log`, same 50-tok probe):

| family (op, kernel ms/step) | launches/step | kernel ms | per-call µs | note |
|---|---:|---:|---:|---|
| `moe_gemm_ggml_gated` (gate_up iq2/iq3) | 40 | **6.69** | 167 | 24 experts × 4608×5120 iq2 ≈ 146 MB/call → ~875 GB/s |
| `mhc_post_collapse_rmsnorm_fold` (`ds_pcn_mix_qf`) | 77 | **4.78** | 62 | 25×20480 f32 fn + out atomic reads ≈ 12 MB/call → only ~200 GB/s: **latency-bound serial 80-col scan** |
| `moe_gemm_ggml` (down iq2) | 40 | 3.22 | 80 | ~73 MB/call → ~910 GB/s |
| `gemm_nt_ggml_rope` (q_b q6+rope) | 40 | 2.03 | 51 | 34 MB/call → ~690 GB/s |
| `attn_sparse_sink_fold` | 43 | 1.81 | 42 | 16-split SGMM, slice 140/141/157 |
| `logits_gemm_ggml` (target + drafter) | 2 | 1.69 | 845 | 129280×5120 q6 = 538 MB/call → ~640 GB/s |
| `moe_gemm_q` (drafter 3 layers) | 6 | 1.55 | 258 | DSpark MoE mxfp4 |
| `gemm_nt_ggml` (dense q6/q5/q8) | 95 | 1.13 | 12 | mostly tiny eng/compressor rows |
| `embed_lookup_planes` (host, 768M-vocab disk table) | 2 | 0.82 | 410 | host-side gather |
| `gemm_nt_ggml_gated` | 27 | 0.65 | 24 | dense gated |
| `index_topk` / `moe_scatter_inv` / `stream_gate_add` / `row_topk` / `mhc_mix` | 8/40/2/1/9 | 0.50/0.42/0.31/0.31/0.22 | | |
| **kernel total** | **941 launches** | **15.8 ms** | | **+ 35.5 ms inter-launch wait = 51.3 ms ≈ unprofiled 50.8 ms** | |

Per-step **waited** (GPU lane idle between an op's end event and the next op's start, `wait us` ×
calls; sums to 35.4 ms) tracks launch count at **≈ 37.7 µs/launch**: `gemm_nt_ggml` 95 launches
4.71 ms, `rmsnorm` 48 2.84, `gemm_nt` 67 2.32, `gemm_nt_ggml_rope` 40 1.95, `mhc fold` 77 1.60,
`attn` 43 1.52, `gemm_nt_f32` 46 1.51, `gemm_nt_ggml8` 40 1.44, `moe down` 40 1.39,
`gemm_nt_ggml2` 40 1.39, `rmsnorm_rope_roundtrip_store` 40 1.38, `moe_gather_inv` 40 1.30,
`moe gated` 40 1.29, `router_scored_topk` 43 1.10, `moe_scatter_inv` 40 1.09,
`gemm_nt_ggml_gated` 27 1.00, `rope_rows_roundtrip` 12 0.76, `entry_store` 8 0.76,
`swiglu_clamped` 19 0.64, `cast` 12 0.57, `index_score` 8 0.55, `fill` 8 0.55, rest ≤ 0.5.
**So the task's "20 ms non-family remainder (encode/commit/sync)" is neither encode nor commit:
it is ~35 ms of GPU dispatch gap**, and the only single real kernel lever outside the
bandwidth-bound MoE/dense reads is the fold. (Per-launch wait is hardware/driver dispatch cost;
cutting launches, not host glue, is the 70 tok/s avenue: fusing any 2 per-layer ops cuts ~40
launches ≈ 1.5 ms.)

## 3. Lever — `ds_pcn_mix_qfw` (512 threads, 2 q's a TG, 4-column unroll)

`libr4d/r4d_ds41_attn.metal` + `r4d_ds41_attn_metal.mm` (`mhc_post_collapse_norm_m`,
`RADIANCE_MHC_FOLD_WIDE` default on, `=0` keeps the 256-thread `ds_pcn_mix_qf`).
`mhc_post_collapse_rmsnorm_fold` runs `ds_pcn_mix_qf`: one TG per row does the pcn part into
`out`/`x`/`y` and raises a flag; Q=25 TGs per row each compute one of the 25 mix output sums
(`out` read by 32-bit device atomics, `fn` row f32). At the decode band the 100 q TGs each ran a
**serial 80-column chain** (`c = c0; c < width; c += 256`, atomic out load + fn load per column)
with 8 warps — latency-bound (~200 GB/s effective on a 1 TB/s-class GPU).

- **New kernel `ds_pcn_mix_qfw`**: 512 threads/threadgroup (16 warps), **2 q's per TG**
  (`QPT=2`, grid `rows × (1 + ceil(25/2)) = 56` TGs), per-thread chain halved to 40 columns, and a
  **4-column unroll** issuing 4 out atomic loads + fn loads together before the adds. Per-q
  column order unchanged; warp partials are 16 per q summed 0..15 in order, pcn chains 512 long,
  so outputs are a few ulp from the 256-thread arm (not bit-exact; greedy outputs coherent,
  md5 differs only on near-ties — see §4).
- **Rejected arms (same probe/build):** 256-thread QPT=5 grouping (fold 5.43 ms — too few TGs);
  256-thread 4-way unroll (fold 3.01 ms, step 50.8 → 49.2 ms, bit-exact md5s — the unroll is kept
  inside qfw); 512-thread QPT=1 4-way (fold 2.38 ms, step 48.6); 1024-thread QPT=1 4-way
  (fold 2.72 ms — two occupancy waves).
- Profile fold family at M=4: `ds_pcn_mix_qf` **4.74 → 1.97 ms/step** (`ds_pcn_mix_qfw`, −58 %;
  `~/m161/out/arm_prof_qfw_qpt2.log`).

### Quiet `:8020` paired same-binary A/B (rollback `=0` vs default)

Probe a (doc, 2346 tok, greedy, 120 tok × 3 reps, fresh prefix, cache 0; one boot/arm):

| rep | arm off (ms / tok/s / tok/step) | arm default (ms / tok/s / tok/step) | paired tok/s | md5 off / new |
|---:|---|---|---:|---|
| 1 | 50.0 / 54.53 / 2.73 (44 st) | 47.5 / 58.81 / 2.79 (43 st) | **+7.85 %** | 53010bc8 / 53010bc8 |
| 2 | 50.8 / 53.71 / 2.73 (44 st) | 48.1 / 56.66 / 2.73 (44 st) | **+5.49 %** | 21ec09a9 / 53010bc8 |
| 3 | 50.7 / 53.76 / 2.73 (44 st) | 48.1 / 56.68 / 2.73 (44 st) | **+5.43 %** | 53010bc8 / 98cd8ee3 |
| median | **50.7 / 53.76 / 2.73** | **48.1 / 56.68 / 2.73** | **+5.43 % block, +5.49 % paired median** | |

- **Bar: ≥ +5 % tok/s — met (+5.43–5.49 %). Step ms down −5.1 %; tok/step unchanged on medians
  (2.73 → 2.73, 0 %; rep 1's 2.79 is one fewer step from draft acceptance drift, +2.2 %).**
  Stretch +10 % / 65+ not reached (+5.5 % → 56.7 on this probe; 70 not this slice's bar).
- Probe b (code prompt 2660 tok, 2 reps): step **49.7 / 50.3 → 47.3 / 47.8 ms (−4.8 / −5.0 %)**;
  tok/s noisy from draft acceptance on a 2-rep sample (off r2 34.54 with tok/step 1.74); outputs
  coherent both arms (`~/m161/out/ab_qfw_code.log`).

## 4. Quality / exactness

- **Greedy outputs coherent**, finish=`length` at 120 tokens on every doc/code rep both arms.
- **Not bit-exact by design** (16-vs-8 warp partial sum order, 512-thread pcn chains): doc md5
  new `53010bc8 / 53010bc8 / 98cd8ee3` vs rollback `53010bc8 / 21ec09a9 / 53010bc8` (rep 1
  identical; reps 2/3 differ on bf16 near-ties in the doc text, same content family), code probe
  md5s all differ between arms. Rollback `=0` restores exact old md5s.
- Kbench (Mac build): `rec138_pcn_hc3` **4/4** worst rel_l2 **8.075e-08** (rollback 7.796e-08);
  `rec138_fuse` **14/14** worst **5.965e-05** (was 6.758e-05); **new `rec161_mhc_fold.rkb`**
  (+ `.md`, coverage ratchets) **6/6** worst rel_l2 **1.051e-07**, trace
  `ds_pcn_mix_qfw grid=56 x 1 tg=512`. Floors all pass: rec78 40/40 4.418e-5, rec113 8/8 1.652e-5,
  rec116 8/8 7.785e-5, rec121 8/8 5.307e-5, rec122 64/64 6.821e-4, rec140 12/12 5.307e-5,
  rec141 14/14 1.952e-4, rec145 80/80 0.0, rec148 92/92 2.640e-4, rec155 act_mul/add/embed_attn/
  gemm_nt_bias 48+55+48+156 all pass (0.0 / 0.0 / 1.702e-4 / 2.440e-4), rec158 14/14 3.491e-5,
  rec93b 16/16 1.886e-2, rec97 4/4 1.886e-2, `data/kernels.rkb` 901/904 same 3 pre-existing
  (`rope_table_f32` + `sample_penalties` ×2).

## 5. Gate

`radiance-mac` **PASS `70b3d5461baff5f7`** on `3a6d058d` (build-host 22.5 s all tests pass,
163 dflash_couple_row_test skipped as before, after the known ccache `__FILE__` trap objects
`text_test`/`quant_test`/`recipe_test` were rebuilt with `CCACHE_DISABLE=1`; build-mac 5.1 s;
smoke-mac `radiance-on-mac-ok`). This report/Result/MEMORY gate-id commit is docs-only and is
re-gated on the final tip.

## 6. Artifacts (Mac `~/m161/`, host `~/.hermes/cache/scratch/m161/`)

`run161.py` (one-boot-per-arm runner, fixed-salt fresh prefix, /metrics deltas), `setup161.sh`
(:8020 configs `cfg_base/cfg_nodraft/cfg_prof.yaml` + `arms.json`), `arms_ab3.json`,
`out/ab_qfw_qpt2.log` (final paired A/B), `out/ab_qfw_code.log`, `out/map2_run.log` (map arms),
`out/arm_timing.log` (phase trace), `out/arm_prof*.log` (profile dumps), per-rep `*.json`.
`~/.hermes/cache/scratch/m161/` is a copy of the same tree. `:8020` killed, daily `:8000` left
down, `:8010` untouched. No merge.
