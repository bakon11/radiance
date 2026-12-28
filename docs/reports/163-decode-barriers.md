# 163 — decode: dependency-aware concurrent encoder (cut the serial-encoder dispatch drain)

**Branch:** `night/163-decode-barriers` · **Base:** `main` @ `70433cb2` (rc3 + 162).
**Rollback:** `RADIANCE_DEC_CONC=0` restores the serial compute encoder (old path; off arm outputs
identical). `RADIANCE_DEC_CONC=2` = attribution arm (barrier before every dispatch).

**Result (bar met — paired +5.14 % median, +5.07…+5.15 % per rep):** the initial `MTLDispatchTypeConcurrent`
+ barrier-per-dispatch arm reproduces at **−0.8 %** here, not −2.8 %: explicit barriers cost more
than serial dispatch type. Giving the concurrent encoder the op's **operand read/write byte
ranges** (same schema roles the tape hazard walk uses) and inserting `memoryBarrierWithScope`
only when a dispatch clashes with an op still in flight cuts the M=4 verify pass from **844 to
664 barriers** (the every-dispatch arm's 844 = 808 launches counted by the probe plus the
indirect slot-GEMV dispatches issued through `rad_metal_encoder` and not counted there, less
the barrier-free first dispatch of each of the 44 encoder opens), GPU `draft` 45.43 → 43.15
ms (−2.28 ms), host `ahead` 2.36 → 2.47 ms (+0.11 ms), net **step 48.16 → 45.81 ms (−4.9 %),
tok/s 56.62 → 59.54 (+5.15 % block median; paired +5.07/+5.14/+5.15 %)**, tok/step unchanged
(2.791/2.667/2.727 both arms), greedy outputs coherent and md5-identical on the probe. The
ceiling is the op graph itself: 121 of 806 ops/pass are hidden-state rows (opaque), every other
barrier is a real operand clash (`RADIANCE_HAZ_DUMP=1`); un-opaquing the 3 stateful rows after
noting their per-stream scratch removed only 3 barriers (664 → 661), so ~180 dispatches are
independent (q_b/rope ∥ kv_f, routed ∥ shared gate_up and down, post/cast/gemv triples).

## 1. Attribution — barrier count and ceiling (M=4 verify pass, quiet `:8020`, same build)

`RADIANCE_LAUNCH_PROBE=1` now prints `barriers` (slice 163 counter in `RadMetalStats`); the
concurrent encoder counts every `memoryBarrierWithScope:MTLBarrierScopeBuffers`.

| arm (`RADIANCE_DEC_CONC`) | launches p0 | barriers p0 | barriers p1 (122) | barriers p−1 (11) | step ms (med) | tok/s | Δ tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| off (`=0`, serial encoder) | 808 | 0 | 0 | 0 | 48.16 | 56.62 | — |
| every (`=2`, concurrent + barrier/dispatch) | 808 | **844** (probe launches + indirect GEMVs − 44 encoder-first dispatches) | 117 | 10 | 48.56 | 56.17 | −0.80 % |
| dep (default, range-aware barriers) | 808 | **664** | 98 | 8 | **45.81** | **59.54** | **+5.15 %** |

- The every-dispatch arm is **slower** than the serial encoder (+0.40 ms): a concurrent-encoder
  `memoryBarrierWithScope` is not cheaper than the serial dispatch type, so the 162 test-only
  arm's −2.8 % did not reproduce on this build. The win comes only from the dispatches that
  need **no** barrier: 844 − 664 = 180 avoided barriers ≈ 2.3 ms ≈ **~13 µs/barrier**.
- `RADIANCE_HAZ_DUMP=1` (per-op line: `op`, `opaque`, `pend`, `clash`, `ncur`) on a steady
  verify pass: **806 ops**, **614** scheduled a barrier at op_hazard (plus 50 intra-op / scratch
  barriers), **121 opaque** (`mhc_post_collapse_rmsnorm_fold_bf16` 77, `ds41_attn_sparse_sink_fold_d512_bf16` 40,
  `mhc_mix_bf16` 3, `mhc_post_collapse_rmsnorm_bf16` 1). Clash pairs are all true data flow:
  `rmsnorm ← gemm_nt_ggml2`, `gemm_nt_ggml_rope ← rmsnorm`, `gemm_nt_ggml8 ← attn_fold`,
  `gemm_nt_f32 ← fold`, `router ← gemm_nt_f32`, `moe_scatter_inv ← router`,
  `moe_gemm_ggml_gated ← moe_scatter_inv`, `moe_gemm_ggml_dec256 ← gated`,
  `moe_gather_inv ← down`; no false overlaps found.
- Unbarred dispatches per layer are the real parallel branches: `rmsnorm_rope_roundtrip_store`
  (kv_f) beside `gemm_nt_ggml_rope` (q_b+rope), `gemm_nt_ggml_gated` (shared gate_up) beside
  `moe_gemm_ggml_gated` (routed gate_up), the shared-down GEMV beside routed down, and the
  post/cast/GEMV triple. Un-opaquing the three stateful rows (noting `mix_cnt_buf` via
  `rad_metal_op_range`) cut barriers only 664 → 661: their barriers were operand clashes anyway.
  **Ceiling: ~5 % step at this op graph / issue order; no barrier tuning is left** (fusion or
  wider issue reordering would be the next lever).

Step timing (`RADIANCE_STEP_TIMING=1`, 60-tok probe, final build, medians of 15 steady M=4
steps): off = draft 45.43 + ahead 2.36 + ranks 0.06 = 48.24 ms; dep = draft 43.15 + ahead 2.47 +
ranks 0.06 = 45.91 ms. The GPU gain is in `draft` (−2.28 ms); the +0.11 ms `ahead` is the cost of
664 barrier commands + range bookkeeping (honest host overhead; ranges are computed in core,
`haz_live`).

## 2. Lever — live dependency-aware `MTLDispatchTypeConcurrent`

- **Core (`core/runtime/issue.cpp`, `ctx.h`, `core/device/device.h`, `dispatch.cpp`):**
  factored the tape hazard range walk into `haz_ranges()` (operand extents from schema roles,
  weights excluded, scratch included, `row->concurrent` / collective / schema / degenerate
  operand ⇒ opaque; rank-2 fast path). `haz_note()` (recorded passes) and new `haz_live()` share
  it; `issue_body` calls `haz_live` before every device launch and hands the ranges to the
  backend's nullable `DeviceBackend::op_hazard`. Null on AQL/host (no change to HIP path).
- **Metal (`core/device/metal.cpp`):** `MStream` opens `computeCommandEncoderWithDispatchType:
  MTLDispatchTypeConcurrent` when `RADIANCE_DEC_CONC != 0` (default on; `=0` serial). It keeps
  in-flight read/write `{lo,hi}` ranges host-address based (shared storage) plus the current
  op's ranges; `metal_op_hazard` barriers **only** when the op clashes with in-flight ranges
  (read↔write, write↔read, write↔write; opaque ops barrier both sides); later dispatches of one
  op (`rad_metal_dispatch` called N times in one op, e.g. MoE slotlist → indirect GEMV) get an
  intra-op barrier; the hazard state resets at blit/event/sync encoder boundaries (the 41
  per-layer route blits are the natural per-layer group boundary). Plugin per-stream scratch is
  noted with `rad_metal_op_range` (moe slot-list/indirect args in `r4d_ds41_ggml_metal.mm`,
  dense W4A8 i8 scratch, dense NAX f32 scratch) so it is tracked exactly, not opaquely.
- **Metal rows (`libr4d/r4d_ds41_ggml_metal_rows.cpp`):** exports `rad_kernel_concurrent`
  (absent before, so every row was opaque): all stateless rows concurrent; hidden-state rows
  (`mhc_mix`, `mhc_post_collapse`, `ds41_attn_sparse_sink`, `attn_sparse_sink` — split/mix
  counters and widen scratch) stay opaque.
- **Rulers:** `RadMetalStats.barriers` + launch-probe `barriers %llu`; `RADIANCE_HAZ_DUMP=1`
  per-op hazard decisions.

## 3. Paired quiet `:8020` same-build A/B (final build `6333f849`)

One fresh `:8020` boot per arm (config copy of `deploy/mac/mac-daily.yaml`: `port: 8020`,
`radiance-home: .../build/radiance_home`), same binary, only `RADIANCE_DEC_CONC` differs; doc
probe (`~/m161/doc_prompt.txt`, 2346-token prompt, greedy `temperature: 0`,
`enable_thinking: false`, max_tokens 120) × 3 fresh reps (cache_n = 0), salts identical across
arms. `tok/s = predicted_n / predicted_ms × 1000`, `step_ms = predicted_ms / decode_steps`.

| rep | arm off (`RADIANCE_DEC_CONC=0`) ms / tok/s / tok/step | arm dep (default) ms / tok/s / tok/step | paired tok/s | md5 off / dep |
|---:|---|---|---:|---|
| 1 | 47.46 / 58.80 / 2.791 (43 st) | 45.17 / 61.78 / 2.791 (43 st) | **+5.07 %** | 97e1e109 / 97e1e109 |
| 2 | 48.16 / 55.37 / 2.667 (45 st) | 45.81 / 58.21 / 2.667 (45 st) | **+5.14 %** | 53010bc8 / 53010bc8 |
| 3 | 48.17 / 56.62 / 2.727 (44 st) | 45.81 / 59.54 / 2.727 (44 st) | **+5.15 %** | 53010bc8 / 53010bc8 |
| median | **48.16 / 56.62 / 2.727** | **45.81 / 59.54 / 2.727** | **+5.14 % paired, +5.15 % block** | |

- Paired step: −4.82 / −4.89 / −4.90 % (median −4.89 %); **tok/step Δ 0.00 %** on every rep
  (same draft counts and acceptance: 133/79, 139/74, 136/76 across arms; md5 identical).
- every-dispatch arm (same boot set): tok/s 58.34 / 54.92 / 56.17 (median 56.17, −0.80 %).
- Earlier 3-rep A/B runs of the same lever on intermediate builds gave +5.30 / +5.02 / +4.98 %
  paired — the lever sits at the +5 % bar; the final build cleared it on all three reps.
- Outputs are bit-identical on the probe, not by construction: per-kernel math is untouched and
  the schedule is deterministic only because every clashing pair is barred; a different schedule
  is not assumed bit-identical in general (non-seeded acceptance elsewhere drifts as before).

## 4. Quality / exactness

- Greedy doc probe: coherent, finish=`length` at 120 tokens every rep, md5 as above.
- Quick quality smoke on final build: 4 doc prompts (KV cache, quantization, prefix caching, MoE
  router) coherent + 1 image (1×1 red PNG → `Red`).
- **No kernel/MSL/math change** (scheduling + row metadata export + scratch-range notes only):
  rec163 kbench and fixtures not needed; gate build-host + build-mac + smoke-mac pass.

## 5. Gate

`radiance-mac` **PASS `41f3bc45412c20f7`** on `6333f849` (build-host test suite passes after the
known ccache `__FILE__` trap objects `text_test`/`quant_test`/`recipe_test`/`trigger_test` were
rebuilt with `CCACHE_DISABLE=1`; `tokenizer_perf_test` under its CPU-time fallback is load-flaky
in this shared host (`whitespace` ratio 8.99 vs bound 9.0) and passed on re-run; build-mac 10 s,
smoke-mac `radiance-on-mac-ok`). This report/Result/MEMORY commit is docs-only and is re-gated
on the final tip.

## 6. Artifacts (Mac `~/m163/`)

`cfg_base.yaml`, `run163.py` (one boot/arm, fresh prefix, `/metrics` deltas), `smoke163.py`,
`arms_ab.json` / `arms_probe.json` / `arms_dump2.json` / `arms_timing.json`, `out/` (first map +
1-rep arms), `out2/` and `out3/` (intermediate A/B + dump), `out4/` (final build: 3-rep A/B
off/dep/every, `arm_pfinal.log` probe with `barriers 664`, `arm_off_t.log`/`arm_dep_t.log` step
timing), `smoke163.log` / `smoke_out.json`. `:8020` killed, daily `:8000` left down, `:8010`
untouched. No merge.
