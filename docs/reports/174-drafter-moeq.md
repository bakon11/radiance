# 174 — drafter `moe_gemm_q` (DSpark MXFP4) instruction-bound: two-column + E2M1 level-table kernel

**Branch:** `night/174-drafter-moeq` · **Base:** `main` @ `6a482760` (rc4 + 167..173)
**Rollback:** `RADIANCE_DRAFTER_MOEQ=0` restores the scalar `ds_moe_gemm_mxfp4` (default = new
`ds_moe_gemm_mxfp4_v`, gated to `N % 128 == 0`; other shapes keep the scalar kernel).

## Result (bar met)

The drafter MoE is **instruction-bound, not bandwidth-bound** (map below). New kernel
`ds_moe_gemm_mxfp4_v` (`libr4d/r4d_ds41_moe.metal`, launcher `r4d_ds41_moe_metal.mm`):
- **two adjacent output columns a thread** (grid `T * N/2`), sharing the activation byte load,
  extraction and E4M3 table lookup across both columns;
- the **16 E2M1 levels in a 64-byte threadgroup table** (`e2[16]`, filled by 16 threads once a
  threadgroup, small enough not to touch occupancy) instead of the per-nibble `ds_e2m1` arithmetic;
- **bit-identical** output: same values, same k-ascending `sub += av * wv` order, same group fold.
  Engine md5 and draft accept counts are identical to the off arm every rep (below).

Family, quiet `:8020` profile-ops same-build pair (`~/m174/prof_final_off.log` / `_on.log`,
20 steps): gate_up **376.8 → 201.6 µs/call (−46.5 %)**, down **158.8 → 80.8 µs/call (−49.1 %)**,
**family 1.607 → 0.847 ms/step (−47.3 %)**, 6 calls/step unchanged.

Quiet `:8020` same-build paired A/B (doc probe 2346 tok greedy 120 × 3 fresh reps, cache 0,
`~/m174/out_ab`): step **45.0 → 44.3 ms** median (per rep −0.8 / −0.7 / −0.7 ms), decode
**59.92 → 60.97 tok/s** median (**+1.75 %** block, paired per rep +1.75 / +1.66 / +1.62 %),
tok/step equal (2.67/2.73/2.67 both), **md5 identical per rep**
(`92257d74` / `53010bc8` / `93ae9b85`), draft accepted/total identical every rep
(139/74, 136/75, 137/74). Bar: family ≥ 40 % faster, step ≤ −0.5 ms (target −0.7), decode ≥ +1.1 %
— all met.

## Map (≤25 min) — where the kernel is and what actually costs

- **Call site**: `arch/deepseek41/deepseek41.cpp` DSpark drafter (`dsp_config`/`dsp_stage_ops`/
  `declare_experts`, via `MoeQ` in `arch/common/rad_block_moe_q.h`): 3 stages, each issues
  `moe_gemm_q` gate_up + down = **6 calls/step**. Query pass = 1 sequence × block 5 rows × top_k 3
  → **T = 15 slot rows**.
- **Metal row**: `r4d_ds41_ggml_metal_rows.cpp` `moe_gemm_mxfp4a8` (op `moe_gemm_q`) →
  `r4d_rad_moe_mxfp4` (`r4d_ds41_moe_metal.mm`) → **`ds_moe_gemm_mxfp4`** in
  `r4d_ds41_moe.metal` (scalar, one thread per output `(r, n0)`, grid `T*N`, tg 64). The HIP twin
  `r4d_moe.hip:715+` (`moe_gemm_q_body`, WMMA + mod-4 classes) is not compiled on the Metal line.
- **Real geometry** (instrumented launcher print, `~/m174`): gate_up `N=4608 K=5120 parts=2`
  `n_expert=128 top_k=3 a_order=token a_group=32`; down `N=5120 K=2304 parts=1 a_order=sorted`;
  weight operands are **pointer tables** (`wstep=0`, `wrow=2560/1152`, `srow=160/72`), activation
  row pitch `5120/2304` bytes, `arows=5/15`. One step = 3×(15×12.53 MB + 15×6.27 MB) nominal
  ≈ 846 MB → the report's ~340 GB/s is nominal slot bytes, not the real limiter.
- **Live experts are 4–8 of 128 per call** (routing concentrates: printed `live_experts` sequence
  7,7,8,8,4,4), so the 15 slot rows re-read 4–8 expert planes.
- **Engine ablations (same build, profile-ops µs/call gate_up / down)**:
  | ablation | gate_up | down | reading |
  |---|---:|---:|---|
  | base scalar (off arm) | 376.8 | 158.8 | — |
  | all rows read expert 0 (`wr` from pointer[0]) | 360 | 153 | **−4 % → weight DRAM traffic is not the limiter** (it is re-read from cache/DRAM but hidden) |
  | E4M3 table lookup + `ds_e2m1` → plain casts | **196** | **80** | **~half the kernel is per-MAC decode**, not loads/FMA |
  | 32-bit vectorised activation loads (table lookup kept) | 271 | 116 | no change vs 272/112 → not the byte loads |
  | arithmetic E4M3 decode (`ds_e4m3f`, no table) | 443 | 198 | worse; the 256-entry table lookup is cheap |
  | 16-entry E2M1 threadgroup table only | 272 | 112 | −27 %: the `ds_e2m1` arithmetic is the expensive half |
  | + two columns/thread (shared activation lookup) | **201.6** | **80.8** | **−47 % family** (landed) |
  | rejected: 10 KB smem activation decode + table | 335 | 134 | smem/occupancy cost > saved lookups |
  | rejected: `simd_shuffle` E2M1 levels | 499 | 229 | data-dependent shuffle is slow |
- An isolated standalone Metal bench (`~/m174/bench174.mm` + `k174.metal`, tree kernel verbatim)
  reproduced bit-exact variants but not the engine's absolute times (shared 1.5 GB buffer, 2–7×
  slower and very noisy run to run: gate 1.9–5.7 ms), so the decisions above are from in-engine
  `--profile-ops` ablations, and the same-build A/B is the performance gate.

## Why the scalar kernel was slow

The scalar kernel decodes every product with `DS_E4M3_BITS[byte]` + `ds_e2m1(nibble)` arithmetic
(≈ 8–10 ops/MAC) and, per output column, re-reads the activation byte and repeats the lookup —
at 15 rows × 4608–5120 columns that is 354 M MAC/step worth of decode for 846 MB nominal weight
traffic. The engine sits near 1.9 TFLOPS on this kernel, not at a bandwidth wall. Removing weight
traffic (`expert 0` ablation) changed almost nothing; removing the decode cut time in half.

## Verification

- Quiet `:8020` same-build paired A/B (`~/m174/out_ab`, `run167.py`, arms off/on, 3 fresh reps,
  cache 0, prompt 2346 tok, greedy): table above; off arm reproduces base row-for-row (45.0 ms
  med, 59.92 tok/s, md5 `92257d74`/`53010bc8`/`93ae9b85`), on arm same md5 and draft counts.
- Profile same-build pair (`~/m174/prof_final_off.log` / `prof_final_on.log`, cfg_prof): 6 calls/step, gate
  376.8 → 201.6 µs, down 158.8 → 80.8 µs, family 1.607 → 0.847 ms (−47.3 %). The 0.76 ms family
  drop matches the −0.7 ms step drop.
- Smoke (`~/m174/smoke174.py`, final build): 4 docs coherent (KV cache, quantization, prefix
  caching, MoE router) + image `Red`; caps chat/tools/reasoning/grammar/image/logprobs.
- No MSL math change: new kernel is bit-identical (md5 and draft accepted/total identical every
  rep); old scalar kernel untouched behind `RADIANCE_DRAFTER_MOEQ=0`. No `rec174` fixture is
  needed; `rad-kbench` replay of `data/kernels_moe.rkb` (no case reaches this Metal row):
  816/818 pass, the two failures are the pre-existing `rope_table_f32` and `sample_penalties`
  rows (`data/kernels.rkb` floors not re-run: no kernel math changed; no fixture case reaches
  `moe_gemm_mxfp4a8` — `grep -c mxfp4a8 kernels_moe.rkb` = 0).
- Gate: `1eafe0752b34097a` PASS on `9b1b64a7`.
- `:8020` killed by PID, daily `:8000` stopped and left DOWN, `:8010` untouched. Artifacts `~/m174/`
  (`cfg_base.yaml`, `cfg_prof.yaml`, `arms_ab.json`, `out_ab`, `prof_final_{off,on}.log`,
  `prof_*.log` ablations, `smoke174.py`, `smoke_out.json`, `bench174.mm`, `k174.metal`).

## Files changed

- `libr4d/r4d_ds41_moe.metal`: new `ds_moe_gemm_mxfp4_v` (two columns a thread, 64-byte E2M1
  threadgroup level table, bit-identical).
- `libr4d/r4d_ds41_moe_metal.mm`: `P_MX_TG` pipeline, launcher selects the two-column kernel for
  `N % 128 == 0`, grid `T * N/2`; `RADIANCE_DRAFTER_MOEQ=0` restores the scalar form.
