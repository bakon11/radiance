# 95 — Decode ≥ 40 (spec-ON verify step: MoE GEMV, dense GEMV, host embed, glue)

Slice 95 on `mac/metal` @ `1f585310` (94 merged `1a6b79bc`), branch `night/95-decode-40`.
No merge into `mac/metal`. Quiet box, TF `:8000` live never restarted, `:8020` killed after
every serve.

## Outcome

Kept, all exact (six battery contents byte-identical to `m90_battery.json`):

- **MoE decode uses the existing `gg_moe_bf16` path on the bf16 activation directly**
  (`libr4d/r4d_ds41_ggml.metal`, `_metal.mm`): removed the slice-92b f32 scratch pass
  (`gg_xf_convert`, per-stream `GgXfBuf`, `gg_dot_group_f`/`gg_dot_f`/`gg_dot_type_f`,
  `gg_moe_f_bf16`) and dispatch to that path. Net −90 lines; `rows_ggml` 22/22 and the
  battery stay identical. **No new kernel name or dispatch row was added.**
- **`row_topk` (f32, draft-head top-R)**: 1024 threads with a 32-lane `simd_shuffle_xor`
  tree and a 32-warp final reduce instead of 256 threads with a 256-entry serial reduce
  (`libr4d/r4d_ds41_moe.metal`, `_metal.mm`). 1.28 → 0.31 ms per verify step in the
  profile; a standalone old-vs-new kernel check on 5 rows of 129280 columns with forced
  ties, ±inf and NaN gave **0 differing (value, id)** pairs.
- **`attn_sparse_sink` mh4 output pass** (`libr4d/r4d_ds41_attn.metal`): the reference
  all-zero-key skip and per-head `pk != 0` guard fold into the plain sum (KV bytes are
  finite: `ds_to_e4m3` caps at 0x7e), and the 4-head score vector is read as one aligned
  `float4` from a `float4`-backed `sp` (mh8 keeps the scalar path). 6.85 → 5.72 ms per
  verify step in the profile; `rec91c_attn_m3` 56/56 (worst rel_l2 unchanged 3.261e-9)
  and `rec91c_attn` 144/144 (4.507e-5) pass.
- **`embed_lookup_planes` host fast loop** (`libr4d/r4d_ds41_ggml_metal_rows.cpp`): the
  flat U4 form drops per-element `i / G` and hoists the group scale; same
  `(v * scale) * mult` and bf16 rounding.

Tried and reverted (exact-only budget):

- MoE iq2 hoisted-scale kernel (`gg_dot_iq2_fast`): 0.343 vs 0.365 ms in the synthetic
  row bench, but 33/165888 bf16 outputs differed by ≤6 ulps from `gg_dot<4>` (fast-math
  reassociation), which changed draft acceptance and the doc text → reverted.
- MoE iq3 typed (`gg_dot<6>` in the same kernel body): same class of reassociation drift
  (doc text changed) → reverted.
- Attention `mh2` kernel (2 heads/TG, 512 threads): slower (doc decode 3495 vs 3322 ms);
  its serial softmax denominator doubles per token → reverted.
- Paired-row dense GEMV (`gg_warr_pair`): 1.17× on `attn_q_b`, 1.11× on logits in the
  bench, but again 3–18 bf16 outputs per 55k–393k differed from `gg_warr_m6` → not kept.
- `num-speculative-tokens: 7`: rejected at startup — the DSpark drafter is trained at
  `block_size 5` and refuses any other length.

## Profile before / after

Method as 91c: `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc prompt 2337,
`max_tokens 4`, spec ON, `:8020` only. Adjacent-dump verify-step deltas, signed ms per op
(positive-row totals: before **53.85 ms** / 1012 calls, after **53.22 ms** / 1199 calls,
quiet-state profile **54.61 ms** / 1048 calls). Per-op totals carry ±1–2 ms of profile-sync
and disk-page noise (92c/94 precedent); the quiet battery row is the authoritative number.

| op | before calls | before ms | after calls | after ms |
|---|---:|---:|---:|---:|
| `moe_gemm_ggml` | 80 | +18.77 | 80 | +20.02 |
| `gemm_nt_ggml` | 475 | +9.45 | 562 | +8.05 |
| `attn_sparse_sink` | 40 | +6.85 | 40 | +5.75 |
| `embed_lookup_planes` (host) | 2 | +3.59 | 2 | +3.81 |
| `logits_gemm_ggml` | 2 | +2.87 | 2 | +2.88 |
| `moe_gemm_q` (dspark, mxfp4) | 6 | +1.99 | 6 | +1.90 |
| `row_topk` | 1 | +1.28 | 1 | +0.31 |
| `gemm_nt` | 35 | +0.98 | 63 | +0.40 |
| `mhc_post_collapse_rmsnorm` | 78 | +0.46 | 78 | +0.50 |
| `moe_scatter` | 40 | +0.50 | 40 | +0.50 |
| `index_candidates` | 1 | +0.48 | 1 | +0.47 |
| `index_topk` | 8 | +0.41 | 8 | +0.42 |
| `gemm_nt_f32` | 43 | +0.40 | 43 | +0.28 |
| `stream_gate_add` | 2 | +0.30 | 2 | +0.29 |
| `rope_rows_roundtrip` | 40 | +0.16 | 44 | −0.10 |
| `dflash_select` (host) | 1 | +0.07 | 1 | +0.05 |
| `embed_lookup_ggml` | 2 | +0.06 | 2 | +0.04 |
| `mhc_collapse_rmsnorm` | 3 | +0.05 | 3 | +0.05 |
| `mhc_post` | 5 | +0.04 | 5 | +0.04 |
| `mhc_mix` | 86 | −1.30 | 86 | −1.08 |
| `swiglu_clamped` | 22 | −1.02 | 40 | −1.02 |
| `moe_gather` | 40 | −0.85 | 40 | −0.55 |
| `ds41_rope_rows` | −10 | −0.00 | 27 | −1.00 |

Logs: before = Mac `~/m95/prof_before.log` (host scratch `m95/prof_before.log`, held
324.72 GiB, 20:04Z); after = `~/m95/prof_final2.log` (host `m95/prof_final2.log`, held
320.22 GiB, 20:58Z). A quiet-state profile on the same tree (`~/m95/prof_final.log`, held
179.77 GiB, 20:45Z) shows the same top families: moe 19.47, gemm_nt_ggml 7.70, attn 5.72,
embed 6.02, logits 2.87, moe_gemm_q 1.90, row_topk 0.31.

## Quiet battery (acceptance row)

Quiet row `bat95` (Mac `~/m95/b9.json`, host `m95/b9.json`): TF
`tensorfold:requests_running` 0 at start/mid/end and sampled max 0, UTC
`2026-12-22T20:49:38Z→20:49:50Z`, `:8020` killed right after, no warmup. Serve log
(`~/m95/serve95_b9.log`): `already held 179.56 GiB` / `elastic 305.26 GiB` (≤ ~200 GiB;
the earlier 300+ GiB rows were TF's pinned-memory residency, which unwound by 20:46Z;
a 220/320 GiB anonymous touch tried at the high state could not move it — `vm_stat`
wired 20.15M pages, TF `pinned_memory_bytes 322631465800`, `device_memory_bytes
331292000256`).

- Six contents **byte-identical** to `m90_battery.json`.
- doc 2337: prefill `2337 / 3966.5676 ms = 589.18 tok/s`; decode (spec ON, column A
  `predicted_n/predicted_ms` primary): `128 / 3285.3603 ms = 38.96 n/ms` (field 38.96).
- code 128: `128 / 2445.6329 ms = 52.34 n/ms` (field 52.34).
- draft counts returned to the 94 baseline (doc 205/88, code 160/96), so the comparison
  is not a step-count artifact.
- Floors: prefill ≥ 563.5 ✅ (589.18), decode ≥ 38.2 ✅ (38.96), code ≥ 52.0 ✅ (52.34).
- Targets: doc decode ≥ 40.0 ❌ (38.96, +0.69 vs 94's 38.27), code ≥ 54.0 ❌ (52.34,
  +0.27 vs 52.07).

## Kernel rows

No new kernel name is introduced (dispatch stays on `gg_moe_bf16`, `ds_rowtopk_f32`,
`ds_attn_sparse_sink_mh4_768`), so no new fixture entry was needed. Replay on the final
Mac build (`~/ai/src/radiance-mac`, logs `~/m95/kbench_fast.log`, `kbench_full.log`,
`kbench_attn.log`):

- `rows_ggml.rkb` 22/22 (worst 1.824e-6), `rec78.rkb` 40/40 (4.418e-5), `rec91c_attn_m3`
  56/56 (3.261e-9), `rec91c_attn` 144/144 (4.507e-5), `rec74` 29/30 (2.520e-3,
  pre-existing `mhc_mix` hc=8 host exact), `rec74 --op index` 10/10 (exact),
  `rec93b_prefill` 16/16 (1.008e-3).
- TF reference shapes consulted (Apache-2.0, read-only): `tfq6_dec_merged.metal`,
  `tfq6_dec_1sg.metal`, `tfq6_dec_split.metal` (per-count `cnt==1` lite path) and
  `fused.metal` — the `gg_moe_iq2_bf16` candidate followed that shape and is documented
  above as reverted for exactness.

## Files

- `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm` — MoE decode on bf16 x,
  delete f32 scratch path
- `libr4d/r4d_ds41_ggml_metal_rows.cpp` — host embed fast loop
- `libr4d/r4d_ds41_moe.metal`, `libr4d/r4d_ds41_moe_metal.mm` — row_topk 1024-thread
- `libr4d/r4d_ds41_attn.metal` — mh4 output pass fold + `float4` sp
- `docs/reports/95-decode-profile.md`, `tasks/95-decode-40.md`, `MEMORY.md`
