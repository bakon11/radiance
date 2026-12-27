# 76 — Metal serve: single-rank world, weights, smoke, bench vs TensorFold

**Status:** done (2026-12-19)
**Size:** M
**Base:** mac/metal

## Why

DeepSeek-41 on the AMD box runs TP4 with collectives; the Mac is one unified-memory GPU. Serving
needs world_size 1 to collapse collectives to no-ops, the weights loaded from the Flash HF tree
(.rad / safetensors as the Mac loader supports), and a measured comparison before TensorFold on
:8000 is touched.

## What

1. world_size 1 collective collapse (no device-side cross-rank traffic) — confirm `arch_test` /
   `ref_test` still pass on host.
2. Mac weight path for the `ds41-1214-uncensored` daily tree; load check without TensorFold in
   the loop (TensorFold still serves :8000 throughout).
3. One-request serve smoke on a spare port (e.g. :8020) against the Mac's OpenAI-compatible
   endpoint; quote tokens, then bench vs TensorFold on the same prompts.
4. Report the comparison; a cutover plan for :8000 is proposed, not executed in this slice.

## Acceptance

- Gate `radiance-mac` passes.
- Mac serve smoke answer + bench numbers (Radiance Metal vs TensorFold) quoted.
- TensorFold :8000 and AMD :8010 untouched.

## Result (2026-12-19)

Gate `radiance-mac` PASS, digest `963b483437c9ef96` (build-host passed: 177/177 fast
tests; build-mac passed; smoke-mac passed `radiance-on-mac-ok`). Direct host `arch_test`
(passed, 2.31 s) and `ref_test` (passed, 0.35 s) on the same tree.

**World_size 1 collapse.** DeepSeek41 declares its four `all_reduce`s (attn, embed,
embed_ar, encoder embed_ar) only under `if (g.world > 1)`, so the single-rank program has no
collectives and no device cross-rank traffic; the guards were already present and verified by
the passing `arch_test` and by the world=1 serve graph. No HIP-path change.

**Weight path.** Rsynced the daily IQ2-XXS/IQ3-XXS-last-layers `.rad` (`265 GiB` on disk,
`285 GB`) and the `xstats/expert-stats.json` profile to the Mac
(`~/ai/models/radiance-ds41/`). No separate template or drafter file is loaded by this
container's serve path: its embedded chat template (17134 bytes) loaded, and
`ds41-drafter-q8.rad` was not copied. Mac build `scripts/mac/mac-build.sh`
(`RAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF -DRAD_WITH_METAL=ON`) loads and serves the container
at `tp: 1` (daily-host mirrors: `max-model-len 409600`, `kv-cache-dtype fp8`,
`chat-template-kwargs enable_thinking:false`, `placement: expert_tiered`, `weights-disk-tier:true`,
`expert-pin-top:0.20`, `prefill-staging: off`, `busy-prefill-chunk: 3072`; on the 512 GiB Mac beside
TensorFold the smoke used `gpu-headroom-mib: 8192`, `host-pool-mib: 4096` — all 136.88 GiB routed
experts land in VRAM and the file stager reads nothing for expert rows). Load took 18.1 s. The
drafter (`ds41-drafter-q8.rad`) was not copied, so `num-speculative-tokens: 0` and
`draft-hybrid: off` for this smoke; DSpark parity is not claimed here.

Fixes the serve needed on Metal: `device_unified()` threaded through planner/ctx hole and host-site
decisions, `wtab_patch`/`step_advance`/`step_compact` host execution on unified memory, Metal VMem
granularity 0 so allocations remain MTLBuffers, interior-pointer host lookups, MoE pointer-table
stride-0 loads, and the critical weight-table fix: **`MTLBuffer.gpuAddress` differs from
`MTLBuffer.contents` on Apple Silicon**, so device weight tables had been read through host pointers
(`moe_gemm_ggml` wrote all zeros). Added `DeviceBackend::stored_ptr` / `dev_stored_ptr` (Metal maps
contents to GPU address), separate host vs device pointer arrays in `WeightTable`/`WtabBatch`
(`t.host` for libref, `t.dev` for device, `cur` host pointer, cputail path updated), and GPU-address
translation in `span_of`/`m_memcpy_async`. Host tests pinned the table paths again (`runtime_test`).

**Smoke (port 8020, fp8 KV, no TensorFold in the loop).**
- `What is 29 multiplied by 37? Reply with only the number.` → `1073`, 19 prompt tokens / 3
  completion tokens, finish `stop`.
- `Write a haiku about winter mountains.` → `"Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still."`, 12 prompt / 23 completion tokens, fill stop.
- Earlier in the same server `What is 17 multiplied by 23?` → `391`; `Hello` → `Hello`.
`kv-cache-dtype: fp8` now works end-to-end (the earlier logprobs wrong-phase error disappeared once
the MoE device output stopped being zero).

**Bench vs TensorFold (:8000, TensorFold model `DeepSeek-V4.1-Flash-1214-abliterated-release`,
`enable_thinking:false`, temperature 0, fresh prompts so neither side has prefix-cache hits;
Radiance timings from `timings`, TensorFold from `tensorfold`):**

| prompt | engine | prompt tok | completion tok | prefill | TTFT | decode | total |
|---|---|---:|---:|---:|---:|---:|---:|
| 29×37 | Radiance Metal :8020 | 19 | 3 (`1073`) | 8.300 s (2.29 tok/s) | 8.301 s | 2.238 s (0.894 tok/s) | 10.54 s |
| 29×37 | TensorFold :8000 (spec on) | 19 | 3 (`1073`) | 0.139 s | 0.139 s | 0.741 s (2.70 tok/s) | ~0.88 s |
| winter haiku | Radiance Metal :8020 | 12 | 23 | 3.779 s (3.18 tok/s) | 3.780 s | 24.677 s (0.892 tok/s) | 28.46 s |
| winter haiku | TensorFold :8000 (spec on) | 12 | 21 | 0.129 s | 0.129 s | 0.347 s (57.60 tok/s) | ~0.48 s |

TensorFold's warm cached-prompt runs were 0.15 s / 0.005 s prefill and 0.04 s / 0.34 s decode; the
fresh-prompt rows above are the fair same-prompt comparison. Radiance is ~17× slower prefill and
~1-60× slower decode (TensorFold's first 29×37 row was anomalous at 0.741 s; its other decode
measurements were 50-58 tok/s). This is expected for the current row coverage: **26 host-only op
types (387 declared ops) still run libref** under `--debug-accept-reference-kernels: true`, notably
`gemm_nt` (bf16 dense attention q_b/wo_b), `gemm_nt_f32` (compressor), `rmsnorm`, `kv_store`,
`mhc_post`, `swiglu_clamped`, `qsa_work`, `qsa_tail_store`, `gather_rows`, `ngram_ids`, plus all
sampler ops; decode is dominated by host `gemm_nt`, prefill also includes host `gemm_nt_f32`.
Missing rows/formats named by slice 75 remain: `moe_gemm_bf16`, w4a8/i8a8/iqr/w4a8i8 MoE rows, i8g
quant rows, tfq6 decoders, DSpark propose/verify rows; this smoke's IQ2/IQ3 `.rad` and fp8 KV hit
the ported rows, and no row was added in this slice.

**Cutover plan for :8000 (proposed only — NOT executed; TensorFold :8000 and AMD :8010 untouched):**
1. Port the remaining hot host-only rows to Metal (first `gemm_nt` bf16, `gemm_nt_f32`, `rmsnorm`,
   `kv_store`, `mhc_post`, `swiglu_clamped`, `qsa_*`, `gather_rows`), drop
   `debug-accept-reference-kernels`, and re-run the same fresh-prompt bench; target at least
   TensorFold parity on answer correctness and within the agreed tok/s tolerance.
2. Copy `ds41-drafter-q8.rad`, enable `num-speculative-tokens: 5`, `draft-hybrid: on`,
   `draft-expert-placement: host`, and port the DSpark propose/verify rows if needed; only then
   claim daily-config parity (spec-off is the current smoke config).
3. Bake the Mac daily config (`tp:1`, `kv-cache-dtype fp8`, `max-model-len: 409600`,
   `enable_thinking:false`, `expert-profile` + `expert-pin-top: 0.20`, `weights-disk-tier: true`);
   with TensorFold stopped, re-read the 512 GiB ledger and set headroom/host-pool for the freed
   memory rather than the 8192/4096 smoke values.
4. Maintenance window cutover: stop TensorFold on :8000, start Radiance Metal bound to :8000 with
   the same model name and Bearer-key env; check `/health`, repeat the smoke prompts + a
   logprob/hash parity check against captured TensorFold answers, watch errors/latency. Keep
   TensorFold's binary/config and a one-command rollback ready; leave AMD :8010 untouched throughout.

## Files

- `core/engine*.cpp` / `core/server/*` (single-rank collapse, weight path)
- `MEMORY.md`
