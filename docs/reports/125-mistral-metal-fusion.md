# 125 — Mistral on Metal: fusion / big-kernel slice

**Status:** done — bar missed: AMD-parity goal not met (prefill **542.90 / 847.47 tok/s** vs AMD 121
11,413 / 15,330; decode **23.80 / 29.98 tok/s** vs 190.9). Mac improves **1.78× / 2.08× prefill**
and **1.50× / 1.63× decode** over 124; quality 4/4; gate before edits `8b2c20ef10cabbda`, after
edits `323d66c069c35799`.

## Result

The 21.7 % `had_quant_act_i8g` host launcher moved to a bit-exact Metal simdgroup kernel, and
three host rows moved to Metal (bf16 `row_topk` bit-exact; `mul_weight` bit-exact incl. f32
weights; `router_sigmoid_topk` tol-pass 6.3e-8). The MXFP4 `moe_gemm_q` kernels replaced a
per-output linear scan of the expert offsets with the reference's binary search. Mac `:8020` vs
124: prefill **1.78× @769** (2.53 s → 1.42 s) and **2.08× @2046** (5.03 s → 2.41 s); decode 16 tok
**1.50× / 1.63×**; draft counts unchanged (19/10 and 17/9), quality 4/4. `moe_gemm_q` kernel
rewrites (8-row expert-major, 4-column) were both slower and removed; `gemm_nt_q` w2a8 was not
touched.

## Files changed

| file | +lines | what |
|---|---:|---|
| `libr4d/r4d_ds41_moe.metal` | +140/−8 | `ds_had_quant_act_i8g` (one simdgroup an op group; FWHT stages 1,2 in lane, 4..64 `simd_shuffle_xor`, group amax, `precise::divide`, RNTE int8); `ds_rowtopk_bf16`; `ds_mx_expert` binary search used by the two `moe_gemm_mxfp4` kernels |
| `libr4d/r4d_ds41_moe_metal.mm` | +35/−4 | `P_HADQ` / `P_TOPK_BF` pipes, `DsHadA`, `r4d_rad_had_quant_act_i8g_metal`, `row_topk` bf16 arm |
| `libr4d/r4d_ds41_dense.metal` | +17 | `ds_mul_weight_bf16` (fp32 multiply, one bf16 round; scalar or row gain; offsets in args) |
| `libr4d/r4d_ds41_dense_metal.mm` | +37/−2 | `P_MULW`, `DsMulWA`, `r4d_rad_mul_weight_bf16` (bf16 or f32 weight) |
| `libr4d/r4d_ds41_ggml_metal_rows.cpp` | +32/−72 | `had_quant_act_i8g` + `_iq8r` rows point at the Metal launcher (host FWHT/quant removed), `cMetalRowTopkF32` dtype `f32 bf16`, `router_sigmoid_topk_f32` and `mul_weight_bf16_metal` rows |
| `libr4d/r4d_ds41_attn.metal` | +6/−3 | `ds_router_scored` adds `score == 3` (SigmoidLogit) and `precise::divide` sigmoid for score 0/3 |
| `libr4d/r4d_ds41_attn_metal.mm` | +19/−8 | `router_topk_core` refactor, `router_sigmoid_m75` (`logit_bias` ? score 3 : 0), `r4d_rad_router_sigmoid_topk` export |

No HIP/ref/AVX changes; Metal-only files. MSL compiles at runtime (Mac).

## 1. What moved and why

- **`had_quant_act_i8g` (21.7 % leader, 8,118 calls)**: it was a `dev` row whose body ran the
  FWHT-128 + group int8 quant on the CPU over unified memory after a stream sync. New
  `ds_had_quant_act_i8g` does one 32-lane simdgroup per (row, 128/256-column group); lane `l` holds
  four columns of each 128-wide block, stages 1–2 run intra-lane and stages 4–64 through
  `simd_shuffle_xor`; amax over the group, `scl = amax * (1/127)`, RNTE int8, scale stored once.
  Using `precise::divide(1, scl)` matters: plain `/` is Metal fast-math (rel_l2 1.74e-5); precise
  division gives **rel_l2 0.000e+00** vs libref.
- **`row_topk` bf16 (2.9 % host)**: profile geometry is `dtype=bf16` while `cMetalRowTopkF32`
  constrained `dtype=f32`. Added `ds_rowtopk_bf16` (same descending selection, ties to the lower
  column, NaN skipped, i32 column ids) and widened the constraint to `f32 bf16`.
- **`router_sigmoid_topk` (3.8 % host)**: `dtype=f32`, `n_expert=512`, `top_k=10`. Registered a new
  row reusing the existing `ds_router_scored` kernel (one threadgroup a row) via a `score`-less
  wrapper; added the score-3 (SigmoidLogit) branch for `logit_bias=1` and `precise::divide` in the
  sigmoid (worst 6.258e-8 vs libref, tol-pass).
- **`mul_weight` (2.6 % host, 32 `gdp_norm.weight` sites × prefill calls)**: new Metal row (dense
  library) for `y = bf16(x * w)` with a scalar or one-row gain; the model passes an **f32** weight
  even though the geometry says `dtype=bf16`, so the kernel has a `wf32` arm (the first build
  refused f32 with a 500 before this arm was added). Offsets ride in the args (bound at 0).
- **`moe_gemm_q` (23.4 %, 2,394 calls)**: the Metal contract requires bit-exact per-32 ordering
  (`sub32` in ascending k, then `(sub * sa) * ws`). The old scalar and `_v` kernels found an
  output row's expert by scanning `off[q+1]` linearly per output thread (up to 512 steps); replaced
  with `ds_mx_expert` (binary search, same result as libref's search). Two bigger kernel rewrites
  were tried and removed because they were slower on the M5U: an 8-row expert-major kernel (register
  spills) and a 4-column `_v4` kernel (one E4M3 lookup feeding four columns; ~7 % slower prompt).
- **`wres_read` / `rmsnorm`**: a 4-column + threadgroup-coefficient `wres_read` variant was
  bit-exact in kbench but gave no wall-time gain, so it was reverted. Profile rows `wres_read #434`
  (466 ms / 7 calls) and `rmsnorm #1757` (280.6 ms / 23 calls) are dominated by prefill-scale calls
  that repeat per request; other sites of the same kernels cost ~0.1 ms (many show negative
  event-pair deltas). That cost is not a per-MAC compute bound this slice could move.
- `gemm_nt_q` w2a8 draft-head: untouched (no regression; draft 19/10 and 17/9 identical to 124).

## 2. kbench vs libref (`rad-kbench --home build/radiance_home -m mistral-5-nano-….rad --op <op> --max-cases 1`)

| op | checked | passed | failed | worst rel_l2 |
|---|---:|---:|---:|---|
| `had_quant_act_i8g` | 60 | 60 | 0 | **0.000e+00** (bit-exact) |
| `row_topk` | 6 | 6 | 0 | **0.000e+00** (bit-exact) |
| `router_sigmoid_topk` | 10 | 10 | 0 | 6.258e-08 (tol-pass) |
| `mul_weight` | 20 | 20 | 0 | **0.000e+00** (bit-exact) |
| `wres_read` | 10 | 10 | 0 | 0.000e+00 (unchanged kernel) |

`moe_gemm_q` model-mode kbench reports 20 checked / 0 passed with `rel_l2=1.0`, `max_abs≈1e-36`:
the recorded references are at bf16-denormal scale and the device outputs round to zero (the same
for `a_order=token M=1`, whose path changed only in the expert-offset search). It is not a bit-exact
gate for this slice; end-to-end quality below is the correctness check. Logs: `~/m125/125_kb_*.log`.

## 3. Mac `:8020` measurement vs 124 (same 769 / 2046-token prompts, unprofiled, AMD `:8010` UP)

| prompt | metric | 124 | 125 | ratio |
|---|---|---|---|---|
| 769 tok | prefill | 2.53 s / 304.35 tok/s | **1.42 s / 542.90 tok/s** | 1.78× |
| 769 tok | decode 16 tok | 0.95 s / 15.86 tok/s (draft 19/10) | **0.63 s / 23.80 tok/s (draft 19/10)** | 1.50× |
| 2046 tok | prefill | 5.03 s / 407.14 tok/s | **2.41 s / 847.47 tok/s** | 2.08× |
| 2046 tok | decode 16 tok | 0.82 s / 18.37 tok/s (draft 17/9) | **0.50 s / 29.98 tok/s (draft 17/9)** | 1.63× |

Raw JSON on the final build (`~/m125/125_probe.py`, fresh serve, first requests): `p821` `{wall_s
2.05, prompt_ms 1416.48, prompt_n 769, prompt_per_second 542.90, predicted_ms 630.13, predicted_n
16, predicted_per_second 23.80, draft_n 19, accepted 10}`; `p2138` `{wall_s 2.92, prompt_ms
2414.25, prompt_n 2046, prompt_per_second 847.47, predicted_ms 500.35, predicted_n 16,
predicted_per_second 29.98, draft_n 17, accepted 9}`. A later request in the same warm serve
(several small requests already served) read `p821` `{prompt_ms 952.03, prompt_per_second 807.75,
predicted_per_second 61.12, draft_n 13, accepted 10}` — the cold one-time cost is gone and the
adaptive draft depth has changed; the table quotes the fresh-serve row to match 124. A mid-run
build before `mul_weight` measured 510.30 / 766.17 tok/s prefill and 22.85 / 28.28 decode.

Profile before the `mul_weight` row (769 prompt, `RADIANCE_PROFILE_EVERY=1`,
`/tmp/cfg125_prof.yaml`, last table, 1,848 ms profiled total): `moe_gemm_q` 631.3 ms / 438 calls,
`wres_read` 451.1 / 707, `rmsnorm` 262.8 / 588, `gemm_nt_q` 138.4 / 1,584, `gdp_chunk` 114.2 / 32,
host `mul_weight` 87.8 / 224 (removed by the row above), `mqa_attn_sparse` 61.6 / 79,
`logits_gemm` 46.3 / 7, host `hc_enter` 21.1 / 7, `embed_lookup` 15.4 / 30, `ple_conv` 15.3 / 32,
`kv_store_fp8ds` 10.3 / 56, `gemm_nt` 10.2 / 111; `row_topk` now **dev 8.0 ms / 23** and
`router_sigmoid_topk` gone from the host table. Profiled `had_quant` dev rows have negative
event-pair deltas (profiler artifact; aggregate is noisy). Remaining host rows for a later slice:
`hc_enter` 21.1 ms, `embed_lookup` 15.4 ms, `kv_store_fp8ds` 10.3 ms. `mul_weight`'s row is
verified by kbench (20/20 bit-exact) and by the 769/2046 prefill drop (`1.51→1.42 s`,
`2.67→2.41 s`).

## 4. Quality sanity (`:8020`, greedy, `max_tokens` 200)

**4/4 correct** — Paris → `Paris`; RGB → `Red, Green, Blue.`; 17×23 → `391`;
steel-vs-feathers → `Neither—they both weigh one kilogram, so they weigh the same.`
(`~/m125/125_quality.log`; content wording vs the 124 report is prompt-wording, not a regression —
the same draft counts 19/10 and 17/9 reproduce.)

## 5. Gate / state

- Harbor gate `radiance-1214-hip` **PASS before edits** at base `b864e5aa` (digest
  `8b2c20ef10cabbda`; recipe retargeted to the 125 worktree). **PASS after edits** (incremental
  configure/build, digest `323d66c069c35799` on the final working tree).
- Mac build `cmake --build build --target libr4d -j8` exit 0 (warnings only: unused functions in
  `moe_metal.mm`, existing).
- Mac daily restored: `:8000` HTTP 200; `:8020` stopped (000); AMD `:8010` UP 200 throughout.
- Artifacts: `~/m125/125_serve*.log`, `125_prof.log`, `125_trace.log`, `125_kb_*.log`,
  `125_quality.log`, `125_probe.py`, `one125.py`, `q125.py`, `cfg125_prof.yaml`.
- Not landed: AMD-parity goal (structural: scalar Metal rows, no tensor-core MXFP4 traffic);
  `gemm_nt_q` w2a8 tuning; remaining host rows above; `wres_read #434` / `rmsnorm #1757` prefill
  anomalies.
- Branch `night/125-mistral-metal-fusion` pushed to fork; `ls-remote == rev-parse` verified.