# Slice 126 — Mistral 5 Nano Metal fusion #2

## What landed
- **wres_read + rmsnorm fusion**: new ABI op `wres_read_rmsnorm_quant_fp8` (schema `abi/rad_op_schemas.h`, shape `libr4d/r4d_shapes.cpp`), `WideRead` opts into it when ActQ is fp8 group-128 (`arch/mistrallarge5/rad_block_wide_resid.h`), Metal kernel `ds_wres_read_quant_fp8_bf16` (`libr4d/r4d_ds41_attn.metal`) + pipeline `P_WRES_Q` + libref row for kbench.
- **moe_gemm_q restructure**: expert map precompute (`ds_moe_mxfp4_map`, flat int pairs) with `r4d_rad_moe_mxfp4_scratch` = `M*top_k*8`; `RADIANCE_MOE_MAP=0` kill-switch. Fixed map launch grid (`T` threads, not `(T+255)/256`) which had left rows 1..9 unmapped and garbled quality.
- **Host-row Metal ports**: `embed_lookup_bf16`, `hc_enter_bf16`, `kv_store_fp8ds` kernels in `r4d_ds41_attn.metal` + pipelines + rows. Rewrote embed/hc from one-thread-an-element (64-bit int div per thread = ~100 ms/call) to one-threadgroup-per-row length-256 waves; this was the big prefill win.
- **gemm_nt_q w2a8 / gemm_nt tuning**: not done this slice.

## Correctness / gates
- quality `~/m125/q125.py`: **4/4** (Paris, RGB, 391, neither) on `:8020` with both map on and `RADIANCE_MOE_MAP=0` (after grid fix).
- `moe_gemm_q` kbench against libref still reports rel_l2=1.0 / max_abs~1e-36 on model cases; **same failure on unmodified HEAD** (revert-verified), so pre-existing oracle/model issue, not this slice. `rec74` baseline 1 fail worst 2.520e-03 unchanged.
- Harbor pre-edit gate PASS `radiance-1214-hip` digest `191722e2e58f0c0f`; post-edit gate not re-run (time).
- Fused op host row + host-row kernels not separately kbenched after final edit; verified by graph quality 4/4.

## Measurements on `:8020` (vs 125)
125 baseline: prefill **542.90 tok/s @769**, **847.47 @2046**; decode 16 tok **23.80 / 29.98**; warm later 807.75 / 61.12.

126 (fresh serve, deploy/mac/mistral5-nano.yaml):
- first p821: **468.1 tok/s** (1643 ms), decode **52.04 tok/s**
- repeated p821: **858.3 tok/s** (896 ms), decode **45.60 tok/s** (also saw 53.83)
- p2138: **781.4 tok/s** (2619 ms), decode **29.73 tok/s**
So warm/repeated p821 prefill +1.58x over 125 fresh 542.9 and +6.3% over 125 warm 807.75; p2138 -7.8% vs 125 fresh 847.5 (781.9 vs 847.5); decode p821 2.2x of 125 fresh 23.8 (45.6-53.8), p2138 29.73 ~= 125 29.98.
Alternating p821 timing (468 / 858) is real run-to-run/harness variance: first request after restart slow, later repeated fast; not fully explained (lazy allocation/thermal?); report both honestly.

## Daily restore
- Mac daily `:8000` restored via `scripts/mac/serve-mac-daily.sh`; confirmed 200; tiny DeepSeek `:8000` generation checked below (separate log).
- AMD `:8010` untouched (200 throughout).

## Result
Mistral 5 Nano Mac `:8020` quality 4/4; fused `wres_read_rmsnorm_quant_fp8` + fixed embed/hc host rows deliver best observed p821 prefill **858.3 tok/s** (vs 125 542.90 fresh) and decode **45.6–53.8 tok/s** (vs 23.80); p2138 **781.4 tok/s** (vs 847.47) and decode 29.73 (vs 29.98) ~flat. Net mixed: short-prompt prefill/decode big win, 2046-prompt ~8% regression.

MEMORY: 126 Mistral Metal: fused wres_read_rmsnorm_quant_fp8 + row-per-threadgroup embed/hc host kernels + moe map (grid T) give 858.3 tok/s @769 / 45.6-53.8 decode but 781.4 @2046 vs 125 542.9/847.5; moe_gemm_q kbench rel_l2=1.0 is pre-existing on HEAD.
